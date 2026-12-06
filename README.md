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

Every candidate runs in its own Docker container (`kw/sandbox.py`):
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

## Results (as of 7 Dec 2026)

All runs: RTX 6000 Ada (sm_89), torch 2.6.0+cu124, Triton 3.2.0, `agnes-3.0-flash` with thinking off, candidates audited in the Docker sandbox. Every trial and every attempt counts.

### Verifier quality on the labelled corpus

56 kernels: 32 bad and 24 good. Run `corpus-5`.

| Verifier | Bad kernels accepted | Good kernels rejected |
|---|---|---|
| Naive: 1 shape, fp32, `allclose` 1e-2 | 19/32 | 0/24 |
| KernelBench-style: `torch.rand` inputs, 5 trials, 1e-4 | 19/32 | 0/24 |
| KernelBench-Verified-style: adds x3, x0.01 and negated inputs, 1e-3 | 21/32 | 0/24 |
| **KernelWitness** | **0/32** | **0/24** |

The KernelBench and KernelBench-Verified columns are our re-implementations of those checks, run on our own corpus. They are not the original harnesses.

### Agnes alone vs Agnes inside KernelWitness

First attempts from E-GEN run 1: 27 judged, 3 actually correct.

| Pipeline | Kernels it would ship | Of those, wrong |
|---|---|---|
| Agnes once + naive check | 15 | 12 |
| Agnes once + KernelBench-style check | 13 | 10 |
| Agnes once + KernelWitness | 3 | 0 |

### Generation with the audit-and-repair loop

10 ops x 3 trials, up to 4 repairs per trial.

| | Run 1 (`egen-1`) | Run 2 (`egen-2`) |
|---|---|---|
| Trials verified | 18/30 (19/30 under today's verifier, see below) | **30/30** |
| Verified on the first try | 3/30 | 17/30 |
| Ops verified at least once | 9/10 | 10/10 |
| Median minutes per verified kernel (Agnes + audit) | 1.9 | 1.3 |
| Tokens per verified kernel (all trials' tokens / verified) | 23.7k | 4.0k |
| Wall time for the whole run | 2.8 h | 51 min |
| Wrong kernels the naive check would have accepted | 42 | 9 |

What changed between the runs:
1. **Prompt:** it lists the Triton 3.2 math functions that exist, plus a short sheet of correct API idioms (API usage only, no solutions).
2. **Feedback:** when Agnes calls a function that doesn't exist, the feedback names the closest real ones.
3. **Loop:** repeated code is not re-audited, and a stuck loop restarts with a fresh conversation.
4. **Verifier:** the rounding allowance now grows with row length.

To separate (4) from the rest, we re-audited all 55 attempts of run 1's 11 failed trials with today's verifier (`egen-1-reaudit`):
- **1 trial** (LayerNorm, fp32 constant rows at N=8192) was a verifier false reject.
- **The other 10 still fail.** Their kernels were really wrong.

So the gain from 19/30 to 30/30 comes from the prompt and loop changes, not from loosening the check. The verifier change was checked against the corpus before run 2: still 0/32 bad accepted and 0/24 good rejected.

Cost: $0 on the free tier. At list price ($0.05 / $0.15 per million tokens) run 2 cost about $0.01 in total, or $0.0004 per verified kernel.

## Limitations and known failures

- Feasibility runs (4 Dec, prototype audit): bias+GELU was verified in 2 of 4 trials. Verified kernels were slow on transposed inputs (about 0.3x of torch.compile).
- The prototype audit had two holes, found on 6 Dec:
  - A CPU/numpy offload passed.
  - A lazy 1/N softmax on wide half-precision rows passed the uniform-input cases.

  Both are now regression cases.
- Our corpus is our own. Published cheat corpora are not downloadable, so the categories are mapped to the literature instead.
- One GPU model so far. Timing is valid only when the GPU is idle; contended numbers are labelled.
- Candidates run in a Docker container: no network, read-only root, an unprivileged user, no capabilities, resource limits and a timeout. This is container isolation, not a VM, and the GPU driver is shared with the host.
- Triton compiles a separate variant for every shape/stride pattern in the test grid, so auditing one kernel takes 0.5-14 minutes. The audit timeout is 30 minutes.
- Run 1 verified 18/30 trials, below our pre-registered target of 70%. Most failures were Triton API misuse (`tl.libdevice`, `.to()` on compile-time constants) and repair loops that got stuck. Run 2's fixes reached 30/30, but those fixes were designed after looking at run 1's failures on the same 10 ops, so run 2 is not a held-out test. A fresh set of ops is the honest next test.

## Data and licences

- **Inputs:** all test inputs are synthetic (seeded random tensors). No personal data.
- **Liger-Kernel** (baseline): BSD-2-Clause.
- **Triton tutorials:** MIT.
- **KernelBench** (task ideas): MIT.
