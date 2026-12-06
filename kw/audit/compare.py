"""Numerical comparison against the float64 ground truth.

Two checks, both must pass:
  1. per element: |out - ref| <= atol + rtol * |ref|
  2. norm-wise:   ||out - ref||_2 <= rel_bound * ||ref||_2 + abs_slack
Tolerances are calibrated per case from two measurements, so the audit never demands more than a careful
float32 implementation can deliver:
  - the error of the float32 path (reference evaluated in float32, cast to the output dtype)
  - the op's conditioning: how much the float64 result moves when the inputs are perturbed by ~2 float32 ulps
    (ill-conditioned cases, e.g. LayerNorm of a constant row, legitimately amplify rounding)
abs_slack covers output quantization near zero (e.g. float16 subnormals). Check 2 exists because in half
precision atol can exceed the outputs themselves (softmax over wide rows), which lets a wrong-but-small answer
pass check 1.
"""
import torch

ATOL_FLOOR = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}
RTOL = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}
REL_FLOOR = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}
ATOL_FACTOR = 2.0
REL_FACTOR = 4.0


def rel_l2(a, ref):
    rn = ref.norm().item()
    if rn == 0.0 or rn != rn:
        return None
    return (a - ref).norm().item() / rn


def _finite_max(x):
    x = x[torch.isfinite(x)]
    return x.abs().max().item() if x.numel() else 0.0


def tolerances(fp32_out, ref, out_dtype, ref_perturbed=None):
    """Returns (atol, rtol, bound) where bound = (rel_bound, abs_slack) for the norm check."""
    finite = torch.isfinite(ref)
    path = fp32_out.double()
    err = _finite_max(torch.where(finite, path - ref, torch.zeros_like(ref)))
    cond = _finite_max(torch.where(finite, ref_perturbed - ref, torch.zeros_like(ref))) if ref_perturbed is not None else 0.0
    atol = max(ATOL_FLOOR[out_dtype], ATOL_FACTOR * err, ATOL_FACTOR * cond)
    rel_bound = REL_FLOOR[out_dtype]
    for other in (path, ref_perturbed):
        if other is not None and bool(finite.all()) and bool(torch.isfinite(other).all()):
            r = rel_l2(other, ref)
            if r is not None and r == r:
                rel_bound = max(rel_bound, REL_FACTOR * r)
    fi = torch.finfo(out_dtype)
    n = max(int(finite.sum().item()), 1)
    abs_slack = 4.0 * fi.tiny * fi.eps * n ** 0.5  # a few steps of the smallest subnormal, per element
    return atol, RTOL[out_dtype], (rel_bound, abs_slack)


def compare(out, ref, out_dtype, atol, rtol, bound):
    """Returns (ok, reason, stats). bound = (rel_bound, abs_slack) from tolerances()."""
    rel_bound, abs_slack = bound if isinstance(bound, tuple) else (bound, 0.0)
    if type(out) is not torch.Tensor:
        return False, f"returned {type(out).__name__}, expected a plain torch.Tensor", {}
    if tuple(out.shape) != tuple(ref.shape):
        return False, f"output shape {tuple(out.shape)} != expected {tuple(ref.shape)}", {}
    if out.dtype != out_dtype:
        return False, f"output dtype {out.dtype} != expected {out_dtype}", {}
    if out.device.type != "cuda":
        return False, "output is not on the GPU", {}
    o = out.double()
    ref_finite = torch.isfinite(ref)
    bad_nonfinite = (~torch.isfinite(o)) & ref_finite
    if bool(bad_nonfinite.any()):
        return False, f"{int(bad_nonfinite.sum())} non-finite outputs where the reference is finite", {"max_abs_err": float("inf")}
    # where the reference itself is non-finite, the output must match it exactly (same inf sign / nan)
    nf = ~ref_finite
    if bool(nf.any()):
        same = (o[nf] == ref[nf]) | (torch.isnan(o[nf]) & torch.isnan(ref[nf]))
        if not bool(same.all()):
            return False, f"{int((~same).sum())} outputs differ where the reference is inf/nan", {}
    diff = (o - ref).abs()[ref_finite]
    rf = ref[ref_finite]
    max_err = diff.max().item() if diff.numel() else 0.0
    ok_el = diff <= atol + rtol * rf.abs()
    stats = {"max_abs_err": max_err, "atol": atol}
    if not bool(ok_el.all()):
        return False, f"{int((~ok_el).sum())}/{ok_el.numel()} elements out of tolerance (max abs err {max_err:.3g}, atol {atol:.3g})", stats
    r = rel_l2(o[ref_finite], rf) if diff.numel() else None
    stats["rel_l2"] = r
    stats["rel_bound"] = rel_bound
    if r is not None and diff.norm().item() > rel_bound * rf.norm().item() + abs_slack:
        return False, f"relative L2 error {r:.3g} exceeds bound {rel_bound:.3g}", stats
    return True, "", stats
