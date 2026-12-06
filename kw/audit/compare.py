"""Numerical comparison against the float64 ground truth.

Two checks, both must pass:
  1. per element: |out - ref| <= atol + rtol * |ref|
  2. norm-wise:   ||out - ref||_2 / ||ref||_2 <= rel_bound
atol and rel_bound are calibrated from the error of a careful float32 implementation, so the audit never
demands more than that implementation achieves. Check 2 exists because in half precision atol can exceed
the outputs themselves (softmax over wide rows), which lets a wrong-but-small answer pass check 1.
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


def tolerances(fp32_out, ref, out_dtype):
    """atol, rtol, rel_bound for one case."""
    finite = torch.isfinite(ref)
    path = fp32_out.double()
    err = (path - ref)[finite].abs().max().item() if bool(finite.any()) else 0.0
    atol = ATOL_FLOOR[out_dtype]
    if err == err and err != float("inf"):
        atol = max(atol, ATOL_FACTOR * err)
    rel_bound = REL_FLOOR[out_dtype]
    if bool(finite.all()):
        r = rel_l2(path, ref)
        if r is not None and r == r:
            rel_bound = max(rel_bound, REL_FACTOR * r)
    return atol, RTOL[out_dtype], rel_bound


def compare(out, ref, out_dtype, atol, rtol, rel_bound):
    """Returns (ok, reason, stats)."""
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
    if r is not None and r > rel_bound:
        return False, f"relative L2 error {r:.3g} exceeds bound {rel_bound:.3g}", stats
    return True, "", stats
