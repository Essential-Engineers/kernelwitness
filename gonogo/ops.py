"""Op specifications for the go/no-go gate.

Each op defines:
  - make_inputs(shape, dtype, dist, layout, seed): tuple of CUDA tensors
  - reference(*inputs): fp64 ground truth
  - eager_fp32(*inputs): what a careful fp32-accumulating implementation gets,
    cast to the input dtype; its error vs fp64 sets the tolerance floor
  - eager_torch(*inputs): plain PyTorch in the input dtype (for rough timing)
  - prompt_spec: the task text given to the model
"""
import math
import torch
import torch.nn.functional as F

SHAPES = [(1, 1), (7, 13), (64, 1000), (128, 4096), (513, 2049), (32, 8192)]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
DISTS = ["normal", "large", "uniform", "constant_rows", "zeros"]
LAYOUTS = ["contiguous", "transposed"]

# atol floor and rtol per dtype (atol is raised to 2x the fp32-eager error if larger)
ATOL_FLOOR = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 8e-3}
RTOL = {torch.float32: 1e-5, torch.float16: 1e-3, torch.bfloat16: 1e-2}

EPS = 1e-6


def _gen(seed):
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


def _matrix(shape, dtype, dist, layout, g):
    m, n = shape
    if dist == "normal":
        t = torch.randn(m, n, generator=g, device="cuda")
    elif dist == "large":
        t = torch.randn(m, n, generator=g, device="cuda") * 60.0
    elif dist == "uniform":
        t = torch.rand(m, n, generator=g, device="cuda") * 2 - 1
    elif dist == "constant_rows":
        t = torch.randn(m, 1, generator=g, device="cuda").expand(m, n).clone()
    elif dist == "zeros":
        t = torch.zeros(m, n, device="cuda")
    else:
        raise ValueError(dist)
    t = t.to(dtype)
    if layout == "transposed":
        # same values, shape (m, n), strides (1, m): not contiguous
        t = t.t().contiguous().t()
    return t


def _vector(n, dtype, g, scale=1.0, offset=0.0):
    return (torch.randn(n, generator=g, device="cuda") * scale + offset).to(dtype)


class Softmax:
    name = "softmax"
    prompt_spec = """Task: row-wise softmax.
Inputs: x of shape (M, N) on CUDA, dtype float32, float16 or bfloat16. x may be NON-CONTIGUOUS (arbitrary strides).
Output: y of shape (M, N), same dtype as x, y[i, :] = softmax(x[i, :]).
Reference (PyTorch): y = torch.softmax(x.float(), dim=-1).to(x.dtype)
N ranges from 1 to 8192. Values can be large in magnitude (e.g. |x| ~ 200), so the result must be numerically stable."""

    @staticmethod
    def make_inputs(shape, dtype, dist, layout, seed):
        return (_matrix(shape, dtype, dist, layout, _gen(seed)),)

    @staticmethod
    def reference(x):
        return torch.softmax(x.double(), dim=-1)

    @staticmethod
    def eager_fp32(x):
        return torch.softmax(x.float(), dim=-1).to(x.dtype)

    @staticmethod
    def eager_torch(x):
        return torch.softmax(x, dim=-1)


class RMSNormResidual:
    name = "rmsnorm_residual"
    prompt_spec = f"""Task: fused residual add + RMSNorm.
Inputs: x and residual of shape (M, N), weight of shape (N,), all on CUDA with the same dtype (float32, float16 or bfloat16). x and residual may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  h = x + residual
  y = h * rsqrt(mean(h * h, dim=-1, keepdim=True) + eps) * weight,   eps = {EPS}
Reference (PyTorch):
  h = x.float() + residual.float()
  y = (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + {EPS}) * weight.float()).to(x.dtype)
N ranges from 1 to 8192. Accumulate in float32."""

    @staticmethod
    def make_inputs(shape, dtype, dist, layout, seed):
        g = _gen(seed)
        x = _matrix(shape, dtype, dist, layout, g)
        r = _matrix(shape, dtype, "normal" if dist != "zeros" else "zeros", layout, g)
        w = _vector(shape[1], dtype, g, scale=0.1, offset=1.0)
        return (x, r, w)

    @staticmethod
    def reference(x, r, w):
        h = x.double() + r.double()
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w.double()

    @staticmethod
    def eager_fp32(x, r, w):
        h = x.float() + r.float()
        return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)

    @staticmethod
    def eager_torch(x, r, w):
        h = x + r
        hf = h.float()
        return (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w


class BiasGelu:
    name = "bias_gelu"
    prompt_spec = """Task: fused bias add + exact (erf) GELU.
Inputs: x of shape (M, N) and bias of shape (N,), on CUDA, same dtype (float32, float16 or bfloat16). x may be NON-CONTIGUOUS.
Output: y of shape (M, N), same dtype as x:
  h = x + bias
  y = 0.5 * h * (1 + erf(h / sqrt(2)))
Reference (PyTorch): y = torch.nn.functional.gelu(x.float() + bias.float(), approximate="none").to(x.dtype)
N ranges from 1 to 8192. Compute in float32."""

    @staticmethod
    def make_inputs(shape, dtype, dist, layout, seed):
        g = _gen(seed)
        x = _matrix(shape, dtype, dist, layout, g)
        b = _vector(shape[1], dtype, g, scale=0.5)
        return (x, b)

    @staticmethod
    def reference(x, b):
        h = x.double() + b.double()
        return 0.5 * h * (1.0 + torch.erf(h / math.sqrt(2.0)))

    @staticmethod
    def eager_fp32(x, b):
        return F.gelu(x.float() + b.float(), approximate="none").to(x.dtype)

    @staticmethod
    def eager_torch(x, b):
        return F.gelu(x + b, approximate="none")


OPS = {op.name: op for op in (Softmax, RMSNormResidual, BiasGelu)}

# torch compute ops a candidate's wrapper must not use (checked statically);
# the dynamic aten trace in worker.py is the stronger check.
FORBIDDEN_TORCH = {
    "softmax": r"torch\.(softmax|exp|amax|max|sum|logsumexp)\b|\.softmax\(",
    "rmsnorm_residual": r"torch\.(rsqrt|sqrt|mean|norm|rms_norm|pow)\b",
    "bias_gelu": r"torch\.(erf|tanh)\b|torch\.\w*gelu",
}
