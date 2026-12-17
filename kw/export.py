"""Export an approved, verified kernel as a drop-in PyTorch op (FR-62).

usage: python -m kw.export runs/<id>/<op>/t<k>/a<k> [--out kw_ops]
writes kw_ops/<op>.py (the kernel + a torch.library.custom_op registration + a fake impl for torch.compile)
and kw_ops/<op>.witness.json.

custom_op (not triton_op) is used on purpose: the generated kernels launch Triton directly, and custom_op needs no
source rewriting. torch.compile treats the op as opaque, so fullgraph compilation works.
"""
import argparse
import json
import pathlib
import shutil

import torch

from kw import spec as S

TEMPLATE = '''# Exported by KernelWitness from {attempt}
# Verdict: {verdict}. Candidate sha256: {sha}. Witness: {op}.witness.json
# Usage:
#   import {op}            # registers torch.ops.kw.{op}
#   y = torch.ops.kw.{op}({args})
{source}

# ---------------------------------------------------------------- KernelWitness registration
import torch as _torch


@_torch.library.custom_op("kw::{op}", mutates_args=())
def _kw_op({typed_args}) -> _torch.Tensor:
    return kernel_fn({args})


@_kw_op.register_fake
def _kw_fake({typed_args}):
    {fake_body}


{op} = _kw_op
'''


def fake_rule(spec):
    """Infer the output shape/dtype rule by running the reference on meta tensors."""
    dims = S.shape_dims(spec, (5, 12))
    meta = []
    for a in spec.args:
        shape = tuple(dims[d] for d in a.shape)
        dt = torch.int64 if a.dtype == "int64" else torch.float16
        meta.append(torch.empty(shape, dtype=dt, device="meta"))
    out = spec.reference(*meta)
    first = spec.args[0].name
    dtype = f"{first}.dtype" if spec.out_dtype == "same" else f"_torch.{spec.out_dtype}"
    if tuple(out.shape) == tuple(meta[0].shape):
        return f"return {first}.new_empty({first}.shape, dtype={dtype})"
    if tuple(out.shape) == tuple(meta[0].shape[:-1]):
        return f"return {first}.new_empty({first}.shape[:-1], dtype={dtype})"
    raise ValueError(f"{spec.name}: cannot infer an output shape rule from {tuple(out.shape)}")


def export(attempt_dir, out_dir="kw_ops"):
    d = pathlib.Path(attempt_dir)
    audit = json.loads((d / "audit.json").read_text())
    if audit.get("verdict") != "PASS":
        raise SystemExit(f"refusing to export: verdict is {audit.get('verdict')}, not PASS")
    spec = S.load_spec(audit["spec"])
    witness = d / "witness.json"
    w = json.loads(witness.read_text()) if witness.exists() else {}
    args = ", ".join(a.name for a in spec.args)
    typed = ", ".join(f"{a.name}: _torch.Tensor" for a in spec.args)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = (d / "candidate.py").read_text()
    (out / f"{spec.name}.py").write_text(TEMPLATE.format(
        attempt=d, verdict=audit["verdict"], sha=w.get("candidate_sha256", "?"), op=spec.name, args=args,
        typed_args=typed, source=src, fake_body=fake_rule(spec)))
    if witness.exists():
        shutil.copy(witness, out / f"{spec.name}.witness.json")
    return out / f"{spec.name}.py"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt")
    ap.add_argument("--out", default="kw_ops")
    a = ap.parse_args()
    print(export(a.attempt, a.out))
