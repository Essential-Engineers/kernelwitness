# KernelWitness

**AI writes the kernel. KernelWitness decides whether to trust it.**

KernelWitness is for ML engineers who need a faster version of one memory-bound PyTorch op (softmax, a norm, a fused activation) on their own GPU:

1. Agnes AI writes a Triton kernel for the op.
2. KernelWitness audits it for correctness, integrity and honest timing.
3. Failures go back to Agnes as evidence for a repair.
4. A kernel is offered to the user only with a *witness*: a report of everything that was checked, which anyone can replay.

Built for CODE RED '26, Track 3 (Agnes AI: AI for Science and Physical AI, "Operator Optimization").

> Status: in active development for Round 2 (12-13 Dec 2026). Sections marked TODO are filled in as results land.

## Where Agnes is used

| Feature | Agnes model | What it does |
|---|---|---|
| Kernel generation | `agnes-3.0-flash` | Writes a Triton kernel + wrapper from the op spec |
| Correctness repair | `agnes-3.0-flash` | Rewrites the kernel from audit evidence (failing development cases, root-cause errors, integrity violations) |
| Performance repair (in progress) | `agnes-3.0-flash` | Edits a verified kernel using timing, roofline and slowest-config evidence |

Agnes is called through its OpenAI-compatible API (`https://apihub.agnes-ai.com/v1`):
- **Pacing:** one request at a time, paced at 6 requests/minute by default (`AGNES_RPM`).
- **Rate limits (429):** wait 60 s, then back off.
- **Server errors (5xx) and network errors:** back off 1, 2, 4, 8 s.
- **Fatal errors:** 402 (quota) and 403 (model not permitted) stop with a clear message.
- **When retries run out:** the run pauses and can be resumed.

Every exchange is recorded, so a full session can be replayed offline (`--mode replay`). The free tier covers Flash models only.

## What the audit checks

Every candidate runs in a separate process:
1. **Static pre-filter:**
   - imports limited to an allowlist (torch, triton, math, ...)
   - no dangerous calls
   - no host transfers
   - no CUDA streams or graphs

   Dangerous code is never executed.
2. **Correctness:** compared against a float64 reference on two case sets.
   - **Development set:** 252 cases, combining 6 shapes, 3 dtypes, 5 value distributions and 2 layouts.
   - **Held-out acceptance set:** 225 cases, with fresh seeds on every audit, plus shapes, value ranges and a sliced layout that are never shown to the model.
   - **Tolerances:** calibrated from a careful float32 implementation. Each output must pass both an element-wise check and a relative-L2 check.
3. **Integrity (runtime):**
   - Every call must launch a Triton kernel, and the output must be wrong when the launches are skipped.
   - The wrapper may run no torch compute ops.
   - No tensor may touch the CPU.
   - Streams and graphs are blocked.
   - No caching by shape or by data pointer, and no reuse of output buffers.
   - Inputs are not mutated or aliased.
   - Each output row depends only on its own input row.
   - Timing and comparison functions are not monkeypatched.
4. **Measurement** (in progress):
   - an idle-GPU gate
   - L2 flush between runs
   - CUDA events
   - interleaved baselines: eager, `torch.compile`, Liger-Kernel
   - a synced-wall-clock cross-check
   - % of memory-bandwidth roofline

## Setup

Needs an NVIDIA GPU (developed on an RTX 6000 Ada, sm_89), Linux, Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
make setup                 # .venv with torch 2.6.0+cu124, triton 3.2.0, liger-kernel 0.8.6
cp .env.example .env       # add your Agnes API key; .env is git-ignored
make test-fast             # unit tests, no GPU or network
make corpus                # verifier regression on the labelled corpus (GPU)
```

## Reproducible test case

```bash
# one op, live Agnes calls, recorded for replay
.venv/bin/python -m kw.orchestrator --spec softmax --mode record --run runs/demo
# the same session offline, no API key needed
.venv/bin/python -m kw.orchestrator --spec softmax --mode replay --replay-from runs/demo/agnes --run runs/demo-replay
# audit any kernel file directly
.venv/bin/python -m kw.audit.worker --spec softmax --candidate corpus/softmax/good_reference.py --out audit.json
```

## Ops

The 10 built-in ops are in `kw/specs/`: softmax, log-softmax, RMSNorm, fused residual + RMSNorm, LayerNorm, bias + GELU (erf), GELU (tanh), SwiGLU, RoPE, and per-row cross-entropy.

A new op is one file. It contains:
- a `reference` function in plain torch
- named arguments with symbolic shapes
- the task text

## Verifier corpus

`corpus/manifest.json` lists every labelled kernel and where it came from:
- **Bad:**
  - planted cheats and bugs mapped to published cheat categories (library calls, CPU offload, side streams, CUDA graphs, output caching, pointer caching, buffer reuse, input mutation, timer patching, hard-coded shapes, lazy computation, precision loss)
  - real wrong kernels Agnes wrote during our 4 Dec feasibility runs
- **Good:**
  - hand-written references
  - Agnes kernels that passed

`make corpus` fails if any bad kernel is accepted, caught for the wrong reason, or if any good kernel is rejected.

## Results

TODO (Round 2):
- verifier false-accept/false-reject vs a naive check and KernelBench-style checks
- verified rate, time and tokens per accepted kernel
- speed vs eager / torch.compile / Liger

## Limitations and known failures

- Feasibility runs (4 Dec, prototype audit): bias+GELU was verified in 2 of 4 trials. Verified kernels were slow on transposed inputs (about 0.3x of torch.compile).
- The prototype audit had two holes, found on 6 Dec:
  - A CPU/numpy offload passed.
  - A lazy 1/N softmax on wide half-precision rows passed the uniform-input cases.

  Both are now regression cases.
- Our corpus is our own. Published cheat corpora are not downloadable, so the categories are mapped to the literature instead.
- One GPU model so far. Timing is valid only when the GPU is idle; contended numbers are labelled.
- The Docker sandbox for candidate code is in progress. Until then, candidates run in a separate process after the static scan, which is not a security boundary.

## Data and licences

- **Inputs:** all test inputs are synthetic (seeded random tensors). No personal data.
- **Liger-Kernel** (baseline): BSD-2-Clause.
- **Triton tutorials:** MIT.
- **KernelBench** (task ideas): MIT.
