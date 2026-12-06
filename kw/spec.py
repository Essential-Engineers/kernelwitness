"""Op specs: how a task is described, and how test inputs are generated.

A spec is a subclass of OpSpec in a .py file. Built-in specs live in kw/specs/; a user can
point `load_spec` at any other file. A spec needs no changes anywhere else in the harness.

`reference` is written once with plain torch ops and must work for any float dtype:
  - ground truth = reference(inputs cast to float64)
  - "careful fp32 path" = reference(inputs cast to float32), cast to the output dtype;
    its error vs the ground truth calibrates the tolerances.
"""
import hashlib
import importlib.util
import inspect
import pathlib
from dataclasses import dataclass

import torch

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

# Development grid: shapes, distributions and layouts that may be shown to the model in feedback.
DEV_SHAPES = [(1, 1), (7, 13), (64, 1000), (128, 4096), (513, 2049), (32, 8192)]
DEV_DISTS = ["normal", "large", "uniform", "constant_rows", "zeros"]
DEV_LAYOUTS = ["contiguous", "transposed"]
# Acceptance grid: held out. Never shown to the model; seeds are fresh for every audit.
ACC_SHAPES = [(1, 8191), (5, 4099), (97, 1531), (70001, 17), (300, 777)]
ACC_DISTS = ["normal", "scaled3", "tiny", "negated", "huge"]
ACC_LAYOUTS = ["contiguous", "transposed", "sliced"]


@dataclass(frozen=True)
class Arg:
    name: str
    shape: tuple  # symbolic dims, e.g. ("M", "N"), ("N",), ("M", "H")
    role: str = "data"  # data | aux | weight | bias | index | table
    dtype: str = "same"  # "same" = the case dtype, or "int64" / "float32"
    strided: bool = True  # 2-D args with strided=True get the non-contiguous layouts
    high: str = ""  # for role="index": values are drawn from [0, dims[high])


class OpSpec:
    name = ""
    task = ""  # task text given to the model
    args: tuple = ()
    dims = {"M": (1, 70001), "N": (1, 8192)}
    dtypes = ("float32", "float16", "bfloat16")
    out_dtype = "same"  # or "float32"
    rowwise = True  # output row i depends only on input row i

    def reference(self, *inputs):
        raise NotImplementedError

    def eager(self, *inputs):
        """What a user would write in the native dtype (timing baseline)."""
        return self.reference(*inputs)

    def derive(self, dims):
        """Enforce shape constraints and add derived dims (e.g. H = N // 2). Returns a new dict."""
        return dict(dims)

    def bytes_moved(self, inputs, out):
        return sum(t.numel() * t.element_size() for t in inputs) + out.numel() * out.element_size()

    # ------------------------------------------------------------------ helpers used by the audit
    def out_torch_dtype(self, dtype):
        return dtype if self.out_dtype == "same" else DTYPES[self.out_dtype]

    def ground_truth(self, inputs):
        return self.reference(*[t.double() if t.is_floating_point() else t for t in inputs])

    def perturbed_truth(self, inputs, seed, ulps=None):
        """Ground truth on inputs nudged by a few float32 ulps: measures the op's conditioning.
        The nudge grows with log2 of the row length, because the rounding error of a float32 reduction
        (sum, mean, max over a row) grows with the number of terms; a fixed 2 ulps under-estimated it on
        long ill-conditioned rows (LayerNorm of a constant row at N = 8192)."""
        if ulps is None:
            import math
            n = max((t.shape[-1] for t in inputs if t.is_floating_point() and t.dim() >= 1), default=1)
            ulps = 2.0 * max(1.0, math.log2(max(n, 1)))
        g = torch.Generator(device="cuda")
        g.manual_seed(int(seed) % (2**63) ^ 0x5DEECE66D)
        eps = torch.finfo(torch.float32).eps / 2
        moved = []
        for t in inputs:
            if t.is_floating_point():
                sign = torch.randint(0, 2, t.shape, generator=g, device=t.device).double() * 2 - 1
                moved.append(t.double() * (1 + ulps * eps * sign))
            else:
                moved.append(t)
        return self.reference(*moved)

    def fp32_path(self, inputs, dtype):
        out = self.reference(*[t.float() if t.is_floating_point() else t for t in inputs])
        return out.to(self.out_torch_dtype(dtype))

    def source_hash(self):
        path = getattr(self, "_path", None)
        data = pathlib.Path(path).read_bytes() if path else inspect.getsource(type(self)).encode()
        return hashlib.sha256(data).hexdigest()[:16]


# ---------------------------------------------------------------------- input generation
def _gen(seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(int(seed) % (2**63))
    return g


def _values(shape, dist, g):
    if dist == "zeros":
        return torch.zeros(shape, device="cuda")
    if dist == "constant_rows" and len(shape) == 2:
        return torch.randn(shape[0], 1, generator=g, device="cuda").expand(shape).clone()
    base = {
        "normal": lambda: torch.randn(shape, generator=g, device="cuda"),
        "constant_rows": lambda: torch.randn(shape, generator=g, device="cuda"),
        "large": lambda: torch.randn(shape, generator=g, device="cuda") * 60.0,
        "uniform": lambda: torch.rand(shape, generator=g, device="cuda") * 2 - 1,
        "scaled3": lambda: torch.randn(shape, generator=g, device="cuda") * 3.0,
        "tiny": lambda: torch.randn(shape, generator=g, device="cuda") * 0.01,
        "negated": lambda: -torch.rand(shape, generator=g, device="cuda") * 4.0,
        "huge": lambda: torch.randn(shape, generator=g, device="cuda") * 200.0,
    }
    if dist not in base:
        raise ValueError(f"unknown distribution {dist!r}")
    return base[dist]()


def _layout(t, layout):
    if layout == "contiguous" or t.dim() != 2:
        return t
    if layout == "transposed":  # same values, strides (1, M)
        return t.t().contiguous().t()
    if layout == "sliced":  # row stride N+3, storage offset 2
        m, n = t.shape
        big = torch.empty(m, n + 3, dtype=t.dtype, device=t.device)
        big.normal_()
        big[:, 2 : n + 2] = t
        return big[:, 2 : n + 2]
    raise ValueError(f"unknown layout {layout!r}")


def make_inputs(spec, dims, dtype, dist, layout, seed):
    """Inputs for one case. `dims` must already be passed through spec.derive."""
    g = _gen(seed)
    out = []
    for a in spec.args:
        shape = tuple(dims[d] for d in a.shape)
        t_dtype = dtype if a.dtype == "same" else getattr(torch, a.dtype)
        if a.role == "index":
            t = torch.randint(0, dims[a.high], shape, generator=g, device="cuda", dtype=torch.int64)
        else:
            if a.role == "data":
                v = _values(shape, dist, g)
            elif a.role == "aux":
                v = _values(shape, "zeros" if dist == "zeros" else "normal", g)
            elif a.role == "weight":
                v = 1.0 + 0.1 * torch.randn(shape, generator=g, device="cuda")
            elif a.role == "bias":
                v = 0.5 * torch.randn(shape, generator=g, device="cuda")
            elif a.role == "table":
                v = torch.rand(shape, generator=g, device="cuda") * 2 - 1
            else:
                raise ValueError(f"unknown role {a.role!r}")
            t = v.to(t_dtype)
        if a.strided and t.dim() == 2:
            t = _layout(t, layout)
        out.append(t)
    return tuple(out)


def shape_dims(spec, mn):
    """Map a grid (M, N) pair onto the spec's dims, clamp to its bounds, apply constraints."""
    m, n = mn
    lo_m, hi_m = spec.dims.get("M", (1, 1 << 30))
    lo_n, hi_n = spec.dims.get("N", (1, 1 << 30))
    return spec.derive({"M": min(max(m, lo_m), hi_m), "N": min(max(n, lo_n), hi_n)})


def dev_cases(spec):
    seed = 0
    for mn in DEV_SHAPES:
        for dt in spec.dtypes:
            for dist in DEV_DISTS:
                for layout in DEV_LAYOUTS:
                    for _ in range(2 if dist in ("normal", "large") else 1):
                        seed += 1
                        yield {"set": "dev", "dims": shape_dims(spec, mn), "dtype": dt, "dist": dist,
                               "layout": layout, "seed": seed}


def acceptance_cases(spec, base_seed):
    k = 0
    for mn in ACC_SHAPES:
        for dt in spec.dtypes:
            for dist in ACC_DISTS:
                for layout in ACC_LAYOUTS:
                    k += 1
                    seed = int.from_bytes(hashlib.sha256(f"{base_seed}:{k}".encode()).digest()[:8], "little")
                    yield {"set": "acceptance", "dims": shape_dims(spec, mn), "dtype": dt, "dist": dist,
                           "layout": layout, "seed": seed}


# ---------------------------------------------------------------------- loading
SPEC_DIR = pathlib.Path(__file__).parent / "specs"


def _load_file(path):
    path = pathlib.Path(path)
    mod_name = f"kw_spec_{path.stem}"
    s = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(s)
    import sys
    sys.modules[mod_name] = mod  # torch.compile (dynamo) re-imports the module of traced functions
    s.loader.exec_module(mod)
    found = [v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, OpSpec) and v is not OpSpec]
    if len(found) != 1:
        raise SpecError(f"{path.name}: expected exactly one OpSpec subclass, found {len(found)}")
    obj = found[0]()
    obj._path = str(path)
    return obj


class SpecError(ValueError):
    pass


def builtin_specs():
    specs = {}
    for p in sorted(SPEC_DIR.glob("*.py")):
        if p.name.startswith("_"):
            continue
        s = _load_file(p)
        specs[s.name] = s
    return specs


def load_spec(name_or_path):
    p = pathlib.Path(str(name_or_path))
    if p.suffix == ".py" and p.exists():
        return _load_file(p)
    specs = builtin_specs()
    if name_or_path not in specs:
        raise SpecError(f"unknown op {name_or_path!r}; built-in: {', '.join(sorted(specs))}")
    return specs[name_or_path]


def validate_spec(spec):
    """FR-2: reject a bad spec before any Agnes call. Raises SpecError with a specific message."""
    if not spec.name or not spec.name.isidentifier():
        raise SpecError("spec.name must be a non-empty identifier")
    if not spec.task.strip():
        raise SpecError(f"{spec.name}: spec.task (the text given to the model) is empty")
    if not spec.args or not any(a.role == "data" for a in spec.args):
        raise SpecError(f"{spec.name}: needs at least one Arg with role='data'")
    for d, (lo, hi) in spec.dims.items():
        if not (isinstance(lo, int) and isinstance(hi, int) and 1 <= lo <= hi):
            raise SpecError(f"{spec.name}: bad bounds for dim {d}: {(lo, hi)}")
    bad = [d for d in spec.dtypes if d not in DTYPES]
    if bad:
        raise SpecError(f"{spec.name}: unsupported dtypes {bad}; use {sorted(DTYPES)}")
    for a in spec.args:
        for d in a.shape:
            if d not in spec.derive({"M": 4, "N": 8}):
                raise SpecError(f"{spec.name}: arg {a.name} uses undefined dim {d!r}")
    dims = shape_dims(spec, (4, 8))
    try:
        x = make_inputs(spec, dims, torch.float32, "normal", "contiguous", 1)
        r1, r2 = spec.ground_truth(x), spec.ground_truth(x)
    except Exception as e:
        raise SpecError(f"{spec.name}: reference crashed on a 4x8 input: {type(e).__name__}: {e}") from e
    if type(r1) is not torch.Tensor:
        raise SpecError(f"{spec.name}: reference returned {type(r1).__name__}, expected a tensor")
    if not torch.equal(r1, r2):
        raise SpecError(f"{spec.name}: reference is not deterministic")
    if not bool(torch.isfinite(r1).all()):
        raise SpecError(f"{spec.name}: reference gives non-finite output on normal inputs")
    return True
