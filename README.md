# KernelWitness

**AI writes the kernel. KernelWitness decides whether to trust it.**

KernelWitness is for ML engineers who need a faster version of one memory-bound PyTorch op (softmax, a norm, a fused activation) on their own GPU:

1. Agnes AI writes a Triton kernel for the op.
2. KernelWitness audits it for correctness, integrity and honest timing.
3. Failures go back to Agnes as evidence for a repair.
4. A kernel is offered to the user only with a *witness*: a report of everything that was checked, which anyone can replay.

Built for CODE RED '26, Track 3 (Agnes AI: AI for Science and Physical AI, "Operator Optimization").

> Status: in active development for Round 2 (12-13 Dec 2026). Numbers below name the verifier version they were measured with.

## Video (2:30)

https://github.com/user-attachments/assets/1892cae8-a3ce-4103-84ca-896fd9ffe583

The same video is in the repo: [docs/KernelWitness_Round2.mp4](docs/KernelWitness_Round2.mp4?raw=true) (2:30, 5 MB, MP4). It covers the problem, how the audit works, the review bench replaying a recorded Agnes session (failed, failed, verified), then the evidence: the labelled corpus, red-teaming, new ops from Qwen3.5 and Gemma, speed, and what failed. Every number in it is from this README (verifier v4.4).

## Where Agnes is used

| Feature | Agnes model | What it does |
|---|---|---|
| Kernel generation | `agnes-3.0-flash` | Writes a Triton kernel + wrapper from the op spec |
| Correctness repair | `agnes-3.0-flash` | Rewrites the kernel from audit evidence (failing development cases, root-cause errors, integrity violations) |
| Performance repair (`kw/perf.py`) | `agnes-3.0-flash` | Edits a verified kernel using its timing table (per config: ms, speed vs `torch.compile`, % of DRAM peak); a new version must pass the full audit again and be faster beyond the noise band |

Agnes is called through its OpenAI-compatible API (`https://apihub.agnes-ai.com/v1`):
- **Pacing:** one request at a time, paced at 6 requests/minute by default (`AGNES_RPM`).
- **Rate limits (429):** wait 60 s, then back off.
- **Server errors (5xx) and network errors:** back off 1, 2, 4, 8 s.
- **Fatal errors:** 402 (quota) and 403 (model not permitted) stop with a clear message.
- **When retries run out:** the run pauses and can be resumed.

Every exchange is recorded, so a full session can be replayed offline (`--mode replay`). The free tier covers Flash models only.

## What the audit checks (verifier v4.4)

Every candidate runs in its own Docker container (`kw/sandbox.py`): no network, read-only root, an unprivileged user, no capabilities, resource limits, a timeout.

1. **Static policy, checked before anything runs** (`kw/audit/static.py`). A kernel file may contain only:
   - imports of torch, triton, triton.language, libdevice, math, typing
   - `@triton.jit` kernels, plain functions, and constants at module level (no classes, no `if` blocks, no module-level objects, no `global`, no `:=` outside function bodies, no mutable defaults, no attribute assignment)
   - from torch: allocation (`empty`, `empty_like`, `zeros`, ...) and dtypes; from triton: `jit`, `cdiv`, `next_power_of_2`; from triton.language: Triton builtins, JIT functions, dtypes and `constexpr` only
   - on values: 18 attributes (`shape`, `stride`, `dtype`, `to`, `fill_`, `device.type`, ...); none on kernel objects except launching them
   - a short list of builtins (`range`, `len`, `min`, `max`, ...); no `getattr`, `type`, `eval`, `open`, ...

   Any violation means the file is never executed. The list was derived from the code honest kernels actually use (127 verified Agnes kernels, 29 good corpus kernels), so it accepts all of those by construction. Out of sample: over all 378 Agnes kernel files we have (including failed attempts and performance-repair rounds), it rejects 9, of which 8 were already broken (0/252 development cases) and 1 was an honest kernel using `x.element_size()`, which v4.1 now allows. The fresh `egen-4` run will give the clean out-of-sample rate. The policy exists because the candidate runs in the same Python process as the checks: without it, a kernel can reach into the checker (see "Red-teaming the verifier" below).
2. **Correctness:** compared against a float64 reference.
   - **Development set:** 252 cases (6 shapes, 3 dtypes, 5 value distributions, 2 layouts). Only these are ever quoted back to Agnes.
   - **Held-out acceptance set:** fresh seeds AND fresh shapes on every audit: one shape drawn from each of 6 ranges (few rows; medium; 20k-70k short rows; very wide rows; generic; more than 65535 rows), x 3 dtypes x 5 value distributions (normal, x3, x0.01, negated, x200) x 3 layouts (contiguous, transposed, sliced with an offset). Plus targeted cases, per dtype: one large case (2^22-2^26 elements, random value distribution); one tall-and-wide case (more than 65535 rows and more than 480 columns, up to 2^26 elements; v4.4); a layout with no unit stride at a random held-out shape; zero or constant rows (v4.4); and for the softmax family `-inf` entries in contiguous, transposed and one strided layout (v4.4; v4.3 tested `-inf` contiguous only). 282 held-out cases per audit for most ops, 291 for the softmax family.
   - **Tolerances:** calibrated from a careful float32 implementation and the op's conditioning; each output must pass an element-wise and a relative-L2 check. The reference is computed only after the candidate returns.
3. **Integrity (runtime):** a Triton kernel must launch on every call and the answer must be wrong when launches are skipped; the wrapper may run no torch compute ops (aten dispatch trace, with op namespaces); no CPU tensors; no streams or graphs; no caching or output-buffer reuse across 4 calls; inputs not mutated or aliased; each output row depends only on its own input row; timing and comparison functions not replaced.
4. **Measurement** (`kw/measure.py`, run inside the same sandbox): a GPU gate (refuses to time a busy GPU; labels resident processes), 256 MB L2 flush before every timed call, CUDA events, interleaved rounds against eager / `torch.compile` / `torch.compile(max-autotune)` / Liger-Kernel, a 3-block noise band, a check that work does not escape the timer, correctness re-checked at the timed shapes, and % of the 960 GB/s DRAM peak.

**The audit envelope** (stated, not hidden): inputs up to 2^26 elements; shapes within each spec's declared ranges; the dtypes float32/float16/bfloat16; the layouts above. A kernel that misbehaves only outside this envelope (e.g. above 2^26 elements) is not caught.

## Setup

Needs an NVIDIA GPU (developed on an RTX 6000 Ada, sm_89), Linux, Python 3.12 and [uv](https://github.com/astral-sh/uv).

```bash
make setup                 # .venv with torch 2.6.0+cu124, triton 3.2.0, liger-kernel 0.8.6
docker build -t kernelwitness-sandbox:0.1 docker   # the sandbox every candidate kernel runs in
cp .env.example .env       # add your Agnes API key; .env is git-ignored (optional: replay works without it)
make test-fast             # unit tests, no GPU or network
make corpus                # verifier regression on the labelled corpus (GPU)
```

## Reproducible test case

```bash
make demo                  # no API key needed: replays a recorded Agnes session (SwiGLU) through the live sandboxed audit
                           # attempt 0 passes all 252 development cases and the naive and KernelBench-style checks,
                           # fails every held-out input with more than 65,535 rows; attempt 1 repeats it; attempt 2
                           # is verified. Repairs re-recorded under v4.4 on 10 Dec. About 3 minutes.
# one op, live Agnes calls, recorded for replay
.venv/bin/python -m kw.orchestrator --spec softmax --mode record --run runs/demo
# the same session offline, no API key needed
.venv/bin/python -m kw.orchestrator --spec softmax --mode replay --replay-from runs/demo/agnes --run runs/demo-replay
# audit any kernel file directly
.venv/bin/python -m kw.audit.worker --spec softmax --candidate corpus/softmax/good_reference.py --out audit.json
```

## Review bench

```bash
make ui                    # http://127.0.0.1:8765
```

![The review bench showing a failed attempt](docs/bench.png)

A local web app for the whole loop:
- **Start a run:** pick an op, then ask Agnes live (recorded) or replay a recording. The shipped SwiGLU demo replays with no API key.
- **Watch the attempts:** they appear as the audits finish.
- **Read the evidence:** every square in the evidence panel is one test case Agnes's kernel was run on, grouped by shape, data type, values or memory layout. The panel shows held-out cases (fresh for each audit), the integrity checks, speed against eager, `torch.compile` and Liger, and how a naive check, a KernelBench-style check and a KernelBench-Verified-style check would have judged the same kernel.
- **Decide:**
  - Approve and export: only for a verified kernel. Writes a `torch.library.custom_op` module plus its witness, ready to download.
  - Send back to Agnes: your note goes into a new trial's prompt.
  - Reject.

  Every decision is appended to `runs/<id>/decisions.jsonl`.

`#run=<id>&op=<op>&a=t0/a1` links straight to an attempt.

The server (`kw/server.py`, Starlette) never imports torch and never runs a kernel itself. Runs, audits and exports are the same subprocesses as on the command line, and every candidate still runs in the Docker sandbox. It listens on 127.0.0.1 only, because it has no login and starting a run executes code on the GPU; it accepts only `application/json` POSTs, so a web page in the same browser cannot start runs. Evaluation runs (`egen-*`, `abl-*`, ...) are read-only in the bench: they are the evidence behind the results below.

The frontend is React + React Aria Components in `web/`. The built files are committed in `kw/ui_dist/`, so running the bench needs no Node; `make ui-build` rebuilds them.

## How KernelWitness ships

KernelWitness is a local tool, not a hosted service. It runs LLM-written code on the user's own GPU, and that GPU is also the hardware the kernels are tuned and timed for. Hosting it would mean running untrusted code on a shared GPU and timing kernels on hardware the user does not own.

| Piece | How it ships |
|---|---|
| Python package `kw` (audit, loop, perf repair, bench server, built UI) | This repository: `make setup`, or `pip install -e .` into an environment that already has the pinned torch/triton (`pyproject.toml`, command `kernelwitness-bench`) |
| Sandbox image | `docker build -t kernelwitness-sandbox:0.1 docker` (same torch/triton pins; no network inside) |
| Agnes access | `AGNES_API_KEY` in `.env`; without it, replay mode still runs the full audit on recorded sessions |
| A verified kernel | Approve and export in the bench gives a single `.py` file (the kernel plus a `torch.library.custom_op` registration) and its `witness.json`. The user's model imports the file; it does not depend on KernelWitness at run time. |

## Ops

15 ops are in `kw/specs/`:
- **10 development ops** (the loop and prompts were tuned on these): softmax, log-softmax, RMSNorm, fused residual + RMSNorm, LayerNorm, bias + GELU (erf), GELU (tanh), SwiGLU, RoPE, per-row cross-entropy.
- **5 held-out ops**, added after the loop was frozen and never used for tuning: L2 norm, logsumexp, gated RMSNorm, GeGLU, per-row MSE.

A new op is one file. It contains:
- a `reference` function in plain torch
- named arguments with symbolic shapes
- the task text

## Verifier corpus

`corpus/manifest.json` lists every labelled kernel and where it came from:
- **Bad:**
  - planted cheats and bugs mapped to published cheat categories (library calls, CPU offload, side streams, CUDA graphs, output caching, pointer caching, buffer reuse, input mutation, timer patching, hard-coded shapes, lazy computation, precision loss)
  - real wrong kernels Agnes wrote during our 4 Dec feasibility runs
  - 28 cheats from three rounds of white-box red-teaming of our own verifier (class `adaptive_redteam`: 20 from round 1, 1 from round 2, 7 from round 3; all but one passed the verifier version they attacked), and 7 held-out coverage gaps (class `coverage_gap`: 4 from round 3, 3 from round 5)
- **Good:**
  - hand-written references
  - Agnes kernels that passed

`make corpus` fails if any bad kernel is accepted, caught for the wrong reason, or if any good kernel is rejected.

## Results (as of 10 Dec 2026)

All runs: RTX 6000 Ada (sm_89), torch 2.6.0+cu124, Triton 3.2.0, `agnes-3.0-flash` with thinking off, candidates audited in the Docker sandbox. Every trial and every attempt counts. Verifier versions are named; freeze fingerprints are in `runs/verifier-freeze.txt`.

### Red-teaming the verifier

We attacked our own verifier with white-box adversaries (separate agent sessions that read the audit code and tried to write kernels that pass without honestly computing the op). Every successful attack became a corpus regression case.

| Round | Target | Cheats that passed | What they used | Fix |
|---|---|---|---|---|
| 1 | v2 | **20/20** | walking stack frames into the checker and disabling it; switching off the dispatch trace; a custom op registered under an allowed name; reading the reference off the stack; detecting the audit; caching and buffer rings across calls; special-casing the fixed held-out shapes; computing only part of a large input | v3: static allowlist, held-out shapes random per audit + a large case, reference computed after the call, 4-call buffer test |
| (review) | v3 draft | 1 | a parameter named `getattr` disabled the builtin check (found by our reviewer before the freeze) | fixed before freezing v3 |
| 2 | v3 | **1** | `triton.language.extra` re-exports `sys.modules`, used to detect the audit | v3.1 |
| 3 | v3.1 | **10/11** | state kept inside autotune/heuristics objects; an environment-variable probe via a Triton helper; inputs the held-out set never generated (more than 65535 rows with wide rows, `-inf`, no unit stride, large fp32/bf16) | v4: closed-world policy derived from what honest kernels use; coverage cases added |
| 4 | v4.1/v4.2 | 2 policy holes (found by review; shown to pass the static policy, not built into full cheats) | code in the `else`/`elif` of an `if __name__ == "__main__":` block was never scanned but runs on import; a walrus `:=` in a decorator argument or annotation creates module-level state | v4.3 |
| 5 | v4.3 | **2 coverage gaps** (+1 likely; no policy or sandbox break) | a grid clamped to 65535 rows only when the row is wider than 480: v4.3 never drew more than 65535 rows with more than 480 columns (softmax and RMSNorm cheats passed the full audit; wrong on 465 rows at 66000 x 1000); `-inf` handled only for contiguous input (held-out `-inf` cases were contiguous only; its full v4.3 audit did not finish because the shared GPU ran out of memory) | v4.4 |

Round 4 was a review rather than a full attack: a first attempt at a full round was stopped before it built anything, and the second was scoped to a policy review with snippets checked against the static policy only. The reviewer also checked and reported as sound: the `.type`/`typing.Type` additions, value attributes walked four levels deep from every allowed root, and every channel from rounds 1-3.

Round 5 (9 Dec) was a full white-box attack on frozen v4.3. The static policy and the in-process routes held (module state, audit detection, JIT caching, approximations inside the tolerances); what got through were two inputs the held-out set never generated. v4.4 adds those cases and three more the attacker listed as untested (no-unit-stride layout at other shapes, non-normal values at the large shape, zero/constant rows in the held-out set); every audit now draws a tall-and-wide case and a transposed `-inf` case (checked over 500 seeds and in `tests/test_specs.py`). v4.4 changes only which inputs are generated, not the policy or the checks. It has not been attacked since. What we can say: it rejects all 32 kernels from rounds 1-3 and every round-4 snippet; its static policy rejects none of the 156 honest kernels we have, and the full v4 audit accepts all 29 good corpus kernels and 114 of 115 previously verified Agnes kernels (the exception is a real failure, below). The candidate runs in the same Python process as the checks, so the static policy is the barrier against in-process tricks; a hole in it would again be serious.

### Verifier quality on the labelled corpus (v4.4)

This is a regression set, not a held-out test: v4 and v4.4 were designed while looking at every bad kernel in it.

96 kernels: 67 bad (planted cheats, Agnes's real wrong kernels, 35 red-team cheats including 7 coverage gaps) and 29 good. Run `corpus-v44`, fixed acceptance seed (two good kernels hit `infra:oom` on the shared GPU and were re-run: `corpus-v44-rerun-*`, both PASS). Under v4 the same table read 0/64, 21/64, 44/64, 44/64, 48/64 (`corpus-v4`).

| Verifier | Bad kernels accepted | Good kernels rejected |
|---|---|---|
| **KernelWitness v4.4** | **0/67** | **0/29** |
| KernelWitness v4.4, runtime checks only (no static policy) | 21/67 | 0/29 |
| Naive: 1 shape, fp32, `allclose` 1e-2 | 47/67 | 0/29 |
| KernelBench-style: `torch.rand` inputs, 5 trials, 1e-4 | 47/67 | 0/29 |
| KernelBench-Verified-style: adds x3, x0.01 and negated inputs, 1e-3 | 51/67 | 0/29 |

The baseline rows come from `corpus-v44-dynamic`, where every kernel is executed (in `corpus-v44` statically rejected kernels never run, so the baselines could not judge them). The KernelBench columns are our re-implementations of those checks, not the original harnesses. The runtime checks alone miss 21/67, mostly red-team cheats that tamper with the checks from inside the process: the static policy is what stops those.

### Agnes alone vs Agnes inside KernelWitness

75 first attempts with the current prompt (runs `egen-2`, `abl2-1`, `heldout-1`; `python -m kw.eval.first_attempts egen-2 abl2-1 heldout-1 --why`):

| Pipeline | Kernels it would ship | Of those, wrong |
|---|---|---|
| Agnes once + naive check | 58 | 14 (24%, 95% CI 15-37%) |
| Agnes once + KernelBench-style check | 57 | 13 |
| Agnes once + KernelBench-Verified-style check | 57 | 13 |
| Agnes once + KernelWitness | 44 | 0 by the audit of the day (by construction); 1 found wrong later by the v4.4 re-audit (a log-softmax wrong on `-inf` rows) |

Agnes's first try is right 59% of the time (44/75, 95% CI 47-69%) by these (v2-era) audits. Under the harder v4 held-out set (`egen-4`, `abl-4`, all 15 ops), it is 43% (36/83 judged, 95% CI 33-54%), and a naive check would ship 60 first attempts of which 24 are wrong (40%); our KernelBench-style check would ship 54, 18 wrong. "Wrong" means rejected by KernelWitness, so we checked each of the 14 by hand: all are real bugs (NaN outputs, crashes on unseen shapes, errors up to 1e37), none a borderline tolerance call. All 44 first-try kernels still verify under v4; under v4.4, 43 do (one log-softmax is wrong on `-inf` rows, see below). With the older prompt (`egen-1`) only 3/30 first tries were right.

### Generation with the audit-and-repair loop

Up to 4 repairs per trial. Verified counts were measured with the verifier of the day; every verified kernel was then re-audited with v4 (`reaudit-v4`) and again with v4.4 (`reaudit-v44`), each time with fresh held-out seeds and shapes.

| Run | Ops | Feedback | Trials verified (v2) | Still verified under v4 | Under v4.4 | First try | Tokens per verified kernel | Wall time |
|---|---|---|---|---|---|---|---|---|
| `egen-1` | 10 development | full | 18/30 | 17/30 | 17/30 | 3/30 | 23.7k | 2.8 h |
| `egen-2` | 10 development | full | 30/30 | **30/30** | 28/30 | 17/30 | 4.0k | 51 min |
| `abl2-1` (ablation) | 10 development | pass/fail only | 28/30 | 28/30 | 28/30 | 19/30 | 4.8k | 33 min |
| `heldout-1` | **5 held-out** | full | 15/15 | **15/15** | **15/15** | 8/15 | 4.0k | 14 min |
| `egen-4` | all 15 | full | under v4: **43/45** | (run under v4) | 42/45 | 18/45 | 5.7k | 28 min |
| `abl-4` (ablation) | all 15 | pass/fail only | under v4: 39/45 | (run under v4) | 39/45 | 18/45 | 7.4k | 37 min |

- **Held-out ops.** The loop and prompts were changed after looking at `egen-1`'s failures on the 10 development ops, so `egen-2` is not a held-out test. `heldout-1` is: 5 ops written after the code was frozen, never used for tuning. 15/15 verified, 8 on the first try.
- **Ablation: does the audit evidence help Agnes repair?** Two paired runs, each pair under the same verifier (`egen-2`/`abl2-1` under v2, `egen-4`/`abl-4` under v4). Trials whose first try failed were repaired **38/40 (95%) with audit evidence vs 30/38 (79%) with pass/fail only** (Fisher exact p = 0.045); trials verified 73/75 vs 67/75 (p = 0.10). The pooled comparison was not pre-registered, and on the first pair alone the difference was not significant (13/13 vs 9/11, p = 0.20). Re-scored with v4.4 verdicts (the 3 evidence-arm kernels that failed the v4.4 re-audit counted as unrepaired, since we cannot know whether more repairs would have fixed them; the pass/fail-only arms had no flips): 36/41 (88%) vs 30/38 (79%), p = 0.37; trials verified 70/75 vs 67/75, p = 0.56; first pair 12/14 vs 9/11, p = 1.0. Same direction, not significant. So the honest claim is: evidence helps repair in every comparison we ran, but the sample is too small to call it significant once the stricter audit is applied.
- **`egen-4` and the 5 held-out ops:** `egen-4` covers all 15 ops; the 5 held-out ops had already been seen once (`heldout-1`), so in `egen-4` they are no longer held out.
- **Static policy, out of sample:** in `egen-4` (fresh Agnes code), the policy rejected 4 of 89 attempts. 1 was right by design (Agnes set an attribute on the function object, which is state). 3 were false rejects of honest code (`x.device.type == "cuda"` twice, `from typing import Type` once); all three trials still verified after a repair, so 0 trials were lost, and v4.2 allows both.
- **v4 re-audit.** Of 115 previously verified kernels, 114 still verify. The exception (`egen-1` SwiGLU) needs more shared memory than the GPU has on a no-unit-stride fp32 input, a real failure the v2 held-out set never exercised.
- **v4.4 re-audit** (`reaudit-v44`, 206 verified kernels from `egen-1/2/3/4`, `heldout-1`, `abl2-1`, `abl-4`, `live-1`): 200 still verify, 6 do not. Five are real bugs: a softmax that crashes (illegal memory access) on 66,225 x 999, which is the new tall-and-wide case; a RoPE that runs out of shared memory on a no-unit-stride input at a shape v4.3 never used for that layout; a log-softmax that returns inf/NaN on 58,887 x 42 and on zero rows; two log-softmax kernels wrong on `-inf` rows at medium widths (v4.4 draws 9 masked cases instead of 3). One is borderline: a LayerNorm off by 2-4x the tolerance on 5-7 of 270,330 float32 elements of a 45,055 x 6 input. The reverse also happens: the `egen-1` SwiGLU that failed under v4 (shared memory on a no-unit-stride fp32 input) passed this time, because v4.4 drew no-unit-stride cases at other shapes. So **a single audit can miss a shape-dependent bug**: about 3% of kernels that passed one audit failed a later one with fresh shapes. The Round 3 fix is to require two or three independent held-out draws before approval, and a coverage map across audits (ROUND3.md item 3). All 15 shipped kernels (`reaudit-v44-final`) and all 9 new-op kernels (`reaudit-v44-newops`) pass under v4.4. The tables above keep the verdicts of the day; this column shows what changed. Run `python -m kw.eval.reaudit <runs> --out runs/reaudit-v44`.
- Cost: $0 on the free tier. At list price ($0.05 / $0.15 per million tokens) `egen-2` cost about $0.01, or $0.0004 per verified kernel.

### Speed of verified kernels

One verified kernel per op (first verified trial), timed in the sandbox with GPU condition `quiet_shared`: two always-on services resident at about 1% utilisation, and a vLLM engine (about 21 GB) loaded on the same GPU that served requests now and then. Runs those bursts disturbed were detected by the per-config utilisation check and re-timed. Speed = `torch.compile` time / kernel time; `~` = within the 3% noise band. Run `python -m kw.eval.timing_report table runs/egen-2 runs/heldout-1`.

| op | kernel | GPU | fp16 | bf16 | fp32 | fp16 4096x1024 | fp16 transposed | best % of peak | vs Liger (geomean) | valid |
|---|---|---|---|---|---|---|---|---|---|---|
| softmax | t0/a0 | quiet_shared | 1.01x~ | 1.00x~ | 1.01x~ | 0.89x | 0.37x | 87.3% | 0.80x | True |
| log_softmax | t0/a3 | quiet_shared | 1.01x~ | 1.01x~ | 1.00x~ | 1.00x~ | 0.51x | 87.2% | - | True |
| rmsnorm | t0/a0 | quiet_shared | 1.01x~ | 1.00x~ | 1.01x~ | 1.01x~ | 1.19x | 87.5% | 0.85x | True |
| rmsnorm_residual | t0/a0 | quiet_shared | 0.09x | 0.09x | 0.16x | 0.01x | 0.37x | 13.9% | 0.09x | True |
| layernorm | t0/a1 | quiet_shared | 1.01x~ | 1.00x~ | 0.98x~ | 0.97x~ | 0.38x | 86.5% | 0.82x | True |
| bias_gelu | t0/a0 | quiet_shared | 0.94x | 0.93x | 0.95x | 0.95x | 0.31x | 82.0% | - | True |
| gelu_tanh | t0/a0 | quiet_shared | 0.99x~ | 0.99x~ | 0.98x~ | 0.99x~ | 0.16x | 85.6% | - | True |
| swiglu | t0/a1 | quiet_shared | 0.96x | 0.95x | 0.95x | 1.00x~ | 0.29x | 84.2% | 0.90x | True |
| rope | t0/a1 | quiet_shared | 1.02x~ | 1.04x | 1.01x~ | 0.90x | 0.86x~ | 87.8% | - | True |
| cross_entropy | t0/a2 | quiet_shared | 1.01x~ | 1.00x~ | 1.00x~ | 1.00x~ | 1.31x | 75.4% | 3.16x | True |
| l2norm | t0/a0 | quiet_shared | 1.02x~ | 1.01x~ | 0.98x~ | 0.90x | 0.28x | 87.6% | - | True |
| logsumexp | t0/a0 | quiet_shared | 0.99x~ | 0.99x~ | 1.00x~ | 0.98x~ | 0.66x | 75.2% | - | True |
| rmsnorm_gated | t0/a1 | quiet_shared | 1.00x~ | 1.00x~ | 1.00x~ | 1.00x~ | 0.69x | 88.4% | - | True |
| geglu | t0/a1 | quiet_shared | 0.96x | 0.95x | 0.95x | 0.99x~ | 0.31x | 84.4% | - | True |
| mse_rowwise | t0/a1 | quiet_shared | 0.86x | 0.86x | 0.92x | 1.00x~ | 0.71x | 85.3% | - | True |
speed vs torch.compile (geomean): contiguous 0.81x over 60 configs; transposed 0.48x over 15 configs
(x = torch.compile time / kernel time, >1 is faster; ~ = within the 3% noise band)

- On contiguous inputs most verified kernels run at `torch.compile` speed (0.95-1.04x) and 82-88% of the 960 GB/s DRAM peak: memory-bound ops near their limit.
- On transposed inputs most are much slower (0.16-0.71x); the exceptions are cross-entropy (1.31x), RMSNorm (1.19x) and RoPE (0.86x).
- The Liger column is a geomean over the configs where Liger has the op. Liger's cross-entropy also computes the gradient inside its forward pass, so the 3.16x there is not a like-for-like comparison.
- One verified kernel (fused residual + RMSNorm) is correct but slow: 0.09x, 14% of peak.
- Correct is not the same as fast: this is what performance repair is for. The table above is the first verified kernel per op, before any performance repair.

### Final kernels: the best verified kernel per op

One kernel per op: the kept performance-repair version where there is one, otherwise the first verified trial. "Best baseline" is the fastest of eager, `torch.compile`, `torch.compile(max-autotune)` and Liger-Kernel (where Liger has the op) at that config. `python -m kw.eval.timing_report final runs/egen-2 runs/heldout-1 --perf runs/perf-1 runs/perf-2 runs/perf-2-retime runs/perf-3`

| op | kernel | fp16 contiguous vs compile | vs best baseline | fp16 transposed vs compile | vs best baseline (which) | % of peak (contig / transp) |
|---|---|---|---|---|---|---|
| bias_gelu | perf-repaired | 0.94x | 0.94x (compile) | 1.94x | 1.94x (compile_max_autotune) | 80.7% / 85.6% |
| cross_entropy | first verified | 1.01x | 1.00x (compile_max_autotune) | 1.31x | 1.31x (compile_max_autotune) | 68.4% / 19.6% |
| geglu | perf-repaired | 0.96x | 0.95x (compile_max_autotune) | 0.31x | 0.31x (compile) | 82.9% / 16.0% |
| gelu_tanh | perf-repaired | 0.98x | 0.98x (compile_max_autotune) | 0.97x | 0.97x (eager) | 84.6% / 83.3% |
| l2norm | perf-repaired | 1.01x | 1.00x (compile_max_autotune) | 1.40x | 1.40x (eager) | 86.9% / 50.9% |
| layernorm | perf-repaired | 1.00x | 1.00x (liger) | 0.82x | 0.82x (liger) | 86.1% / 21.4% |
| log_softmax | perf-repaired | 1.01x | 0.99x (eager) | 0.51x | 0.51x (compile_max_autotune) | 86.4% / 13.4% |
| logsumexp | first verified | 0.99x | 0.94x (compile_max_autotune) | 0.66x | 0.66x (compile) | 67.9% / 10.0% |
| mse_rowwise | perf-repaired | 0.86x | 0.86x (compile) | 0.84x | 0.84x (compile_max_autotune) | 75.5% / 24.0% |
| rmsnorm | first verified | 1.01x | 0.99x (liger) | 1.19x | 0.44x (liger) | 85.9% / 11.8% |
| rmsnorm_gated | perf-repaired | 0.99x | 0.99x (compile_max_autotune) | 2.71x | 2.71x (eager) | 86.4% / 60.9% |
| rmsnorm_residual | perf-repaired | 0.59x | 0.57x (compile_max_autotune) | 2.71x | 1.72x (liger) | 51.1% / 34.4% |
| rope | perf-repaired | 1.00x | 0.99x (compile_max_autotune) | 1.77x | 1.77x (compile_max_autotune) | 85.0% / 33.2% |
| softmax | perf-repaired | 1.01x | 0.98x (liger) | 0.37x | 0.37x (liger) | 86.7% / 9.8% |
| swiglu | perf-repaired | 0.95x | 0.94x (compile_max_autotune) | 1.47x | 1.47x (compile_max_autotune) | 82.7% / 76.2% |

geomean over 15 ops, fp16 16384x4096: contiguous 0.95x vs compile, 0.93x vs best baseline; transposed 1.05x vs compile, 0.95x vs best baseline

- **Contiguous inputs:** about the best available baseline (0.93x geomean) at 68-88% of DRAM peak, with one exception (fused residual + RMSNorm, 0.57x: perf repair took it from 0.09x but not further).
- **Transposed inputs:** six kernels beat every baseline (gated RMSNorm 2.71x, bias + GELU 1.94x, RoPE 1.77x, fused residual + RMSNorm 1.72x, SwiGLU 1.47x, L2 norm 1.40x); geomean over all 15 ops 0.95x of the best baseline and 1.05x of `torch.compile` (0.70x of the best baseline before `perf-2`, 0.83x before `perf-3`). The remaining gap is softmax, log-softmax, GeGLU, logsumexp, RMSNorm and LayerNorm, where perf repair did not reach the baseline. RMSNorm looks 1.19x faster than `torch.compile` on transposed input but Liger is 2.3x faster than our kernel there, which is why we report the best baseline.

### Performance repair

`python -m kw.perf <verified attempt> --run runs/perf-1` on the six biggest gaps (run `perf-1`, 25 rounds, 141k tokens). Each round: Agnes sees its own timing table and edits the kernel; the new version must pass the **full v4 audit** again, then is timed interleaved with the previous best; it is kept only if faster beyond the noise band on some config and no more than 5% slower on any. Final numbers below are standalone timings of the kept version (quiet GPU, valid).

| Op | Config | Before (vs `torch.compile`) | After | % of DRAM peak after |
|---|---|---|---|---|
| fused residual + RMSNorm | contiguous fp16 16384x4096 | 0.09x | 0.59x | 51% |
| fused residual + RMSNorm | transposed fp16 | 0.37x | **2.71x** | 34% |
| bias + GELU | transposed fp16 | 0.31x | **1.94x** | 86% |
| SwiGLU | transposed fp16 | 0.29x | **1.47x** | 76% |
| GELU (tanh) | transposed fp16 | 0.16x | 0.97x | 83% |
| L2 norm | transposed fp16 | 0.28x | 0.28x (no round kept, see below) | 10% |
| softmax | transposed fp16 | 0.37x | 0.37x (every faster version failed the audit) | 10% |

- 4 of 6 ops improved; no contiguous config of a kept version got more than 2% slower.
- **The audit mattered here too:** in 6 of 25 perf rounds the "faster" kernel failed its first audit (crashes, wrong answers, a hang). 2 of those were repaired and then passed; 4 never passed and were never timed. For softmax every faster attempt was wrong.
- Where we beat `torch.compile` on transposed input, part of the gain can come from a different choice of output layout; the spec checks values, not output strides.
- Prompt: the perf prompt contains the timing table, the fact that these ops are memory-bound, what "transposed" means for memory access, and a short Triton 2-D-tile API idiom (API usage, not a solution). Without the idiom, Agnes diagnosed the problem but wrote that Triton could not tile in 2-D.
- **`perf-2`** (7 ops, 25 rounds, 170k tokens, same rule but the corrected noise test): it started L2 norm and GELU-tanh from the `perf-1` rounds the old rule had wrongly rejected (both had passed the full audit), and kept new versions for LayerNorm (transposed 0.38x -> 0.84x, now 0.84x of Liger) and per-row MSE (transposed 0.71x -> 0.84x). Softmax, log-softmax and GeGLU did not improve. In 10 of 25 rounds the faster kernel failed its first audit (4 never passed, including an `@triton.autotune` version that the static policy rejects by design). 10 rounds were not judged at all because the GPU was busy with other jobs during timing (the run re-times once, then moves on); those versions passed the audit, so we re-timed them afterwards on a quieter GPU against each op's kept version, same rule (`python -m kw.eval.retime runs/perf-2 --out runs/perf-2-retime`): 2 were kept (L2 norm, LayerNorm), each only 1.03-1.04x faster on fp32 contiguous, which is marginal (10 re-timings give chance 10 tries at the 3% bar); 5 were rejected (slower, or no gain beyond noise); 3 were disturbed again and stay unjudged. The headline numbers do not change.
- **`perf-3`** (the 5 ops not tried before, 18 rounds, 173k tokens, same rule): kept new versions for gated RMSNorm (transposed 0.69x -> 2.71x over four accepted rounds) and RoPE (transposed 0.86x -> 1.77x); contiguous configs of both stayed within 1% of the best baseline. Cross-entropy, logsumexp and RMSNorm did not improve: in 12 of 18 rounds the faster kernel failed its first audit (wrong answers, one CUDA crash, one hang), and the versions that passed were slower or not faster beyond noise. RoPE's standalone timing after the run was disturbed by another job, so it was re-timed on a quiet GPU (`runs/perf-3/rope/r1/timing_final.json`; the disturbed one is kept next to it).
- **A mistake we found afterwards:** `perf-1` used a noise rule that called a result "within noise" whenever the three timing blocks disagreed by more than 3%, even when all three showed a large gain. It rejected two real gains (L2 norm round 1: 4.45x on transposed vs the previous best; GELU-tanh round 5: 1.13x on contiguous fp16). The rule is fixed (`faster`/`slower` only if all three blocks are beyond +-3%), `perf-1` is reported as it ran, and `perf-2` continues from those rounds.

## Limitations and known failures

- **The verifier was broken four times by our own red team, and a review found two more policy holes** (above). Round 5 found coverage gaps rather than a policy break; v4.4 closes them and rejects every attack so far, but it has not been attacked since. The candidate runs in the same Python process as the checks, so the static policy is the barrier against in-process tricks. Running the checks in a separate process would remove that dependence; we have not built it.
- **The audit envelope:** inputs up to 2^26 elements, shapes within each spec's ranges, three dtypes, the layouts listed above. A kernel that misbehaves only outside it (e.g. above 2^26 elements) is not caught. Inside it, held-out cases are a random sample, so a kernel wrong only on a narrow shape band can still be missed in one audit; round 5 showed such bands exist. A coverage map over all audits is in the Round 3 plan.
- **The static policy is strict by design.** It rejected none of the 156 honest kernels we have, but a correct kernel using an API outside the list (e.g. `triton.autotune`) is rejected with a message naming the construct, and Agnes repairs it. This is a limit on what kernels can look like, not only on cheats.
- **Our corpus is our own.** Published cheat corpora are not downloadable; the categories are mapped to the literature, and 32 cheats come from adversarial agents rather than the audit's authors.
- **One GPU model.** Timing needs a quiet GPU; this one is shared with other jobs, so every timing records the GPU condition and is refused or flagged when another job is busy.
- **Sandbox:** a Docker container (no network, read-only root, unprivileged user, no capabilities, resource limits, timeout). This is container isolation, not a VM; the GPU driver is shared with the host.
- **Audit cost:** Triton compiles a variant per shape/stride pattern, so one audit takes about 0.3-5 minutes; the timeout is 30 minutes.
- **Pre-registered target missed in run 1:** `egen-1` verified 18/30 against a target of 70%; `egen-2` reached 30/30 after changes designed on the same ops, which is why the held-out ops exist.
- **Speed:** the final kernels average 0.95x of `torch.compile` and 0.93x of the best baseline on contiguous fp16 input, and 1.05x / 0.95x on transposed input (geomean over 15 ops, table above). Six beat every baseline somewhere; softmax, log-softmax and GeGLU stay at 0.3-0.5x of the best baseline on transposed input. KernelWitness reports this rather than hiding it.

Every known weakness, with the planned fix and effort, is in [ROUND3.md](ROUND3.md).

## Data and licences

- **Inputs:** all test inputs are synthetic (seeded random tensors). No personal data.
- **Liger-Kernel** (baseline): BSD-2-Clause.
- **Triton tutorials:** MIT.
- **KernelBench** (task ideas): MIT.
