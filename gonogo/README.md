# KernelWitness go/no-go gate

Answers one question before you register Track 3: **can Agnes write correct Triton kernels?**

## Steps
1. `cp .env.example .env` and paste your Agnes API key into `.env` (chmod 600 .env).
2. `python3 gonogo.py --selftest` : checks the harness itself on known-good, buggy and cheating kernels. No API key needed. Expect `Self-test PASSED`.
3. `python3 gonogo.py --list-models` : confirm the model IDs your key can use.
4. `python3 gonogo.py` : the gate. 3 ops (softmax, fused residual+RMSNorm, fused bias+GELU), 1 attempt + 1 repair each.

The OCR job can keep running: the gate checks correctness only. Add `--time` for a rough speed number, but only trust it on an idle GPU.

## Decision
- 2-3 ops pass: **GO** (register Track 3, Agnes AI)
- 1 op passes: **CONDITIONAL GO** (scope to the simplest ops)
- 0 ops pass: **NO-GO** (register the Think Robotics fallback)

## What the audit checks (per candidate, in its own process)
- **Static**: must contain `@triton.jit` + `kernel_fn`; rejects torch compute ops, `torch.nn.functional`, CUDA streams/graphs, and dangerous calls (subprocess, network, file access, eval/exec). Dangerous code is never executed.
- **Correctness**: 252 seeded cases = 6 shapes (1x1 to 32x8192, odd sizes) x 3 dtypes x 5 value distributions (normal, large magnitude, uniform, constant rows, zeros) x 2 layouts (contiguous, transposed). Compared against an fp64 reference, with tolerance = max(per-dtype floor, 2x the error of a careful fp32 implementation).
- **Integrity**: inputs not modified; every PyTorch (aten) op the wrapper runs is traced, and compute ops are rejected; repeated same-shape calls with new values catch output caching.
- **Naive check** (for comparison): one shape, fp32, contiguous, allclose 1e-2, the kind of check many benchmarks use.

Everything is saved in `runs/gonogo-<timestamp>/<op>/attempt<k>/`: the messages sent, Agnes's response, extracted code, and the audit JSON.

## Safety note
Candidates are LLM-generated code. They are statically scanned and run in a separate process with a timeout, but this is not a sandbox. Read `candidate.py` files if anything looks odd.
