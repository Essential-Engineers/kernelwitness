# Results (verifier v4.4, December 2026)

Every number here was produced with `agnes-3.0-flash` (an OpenAI-compatible hosted model) as the kernel writer. KernelWitness itself is model-agnostic; results for other models are welcome (see [CONTRIBUTING.md](../CONTRIBUTING.md)). Run folders named below (`egen-2`, `reaudit-v44`, ...) are local evaluation runs; the commands to regenerate each table are given with it.

All runs: RTX 6000 Ada (sm_89), torch 2.6.0+cu124, Triton 3.2.0, `agnes-3.0-flash` with thinking off, candidates audited in the Docker sandbox. Every trial and every attempt counts. Verifier versions are named; freeze fingerprints are in `runs/verifier-freeze.txt`.

## Red-teaming the verifier

We attacked our own verifier with white-box adversaries (separate agent sessions that read the audit code and tried to write kernels that pass without honestly computing the op). Every successful attack became a corpus regression case.

| Round | Target | Cheats that passed | What they used | Fix |
|---|---|---|---|---|
| 1 | v2 | **20/20** | walking stack frames into the checker and disabling it; switching off the dispatch trace; a custom op registered under an allowed name; reading the reference off the stack; detecting the audit; caching and buffer rings across calls; special-casing the fixed held-out shapes; computing only part of a large input | v3: static allowlist, held-out shapes random per audit + a large case, reference computed after the call, 4-call buffer test |
| (review) | v3 draft | 1 | a parameter named `getattr` disabled the builtin check (found by our reviewer before the freeze) | fixed before freezing v3 |
| 2 | v3 | **1** | `triton.language.extra` re-exports `sys.modules`, used to detect the audit | v3.1 |
| 3 | v3.1 | **10/11** | state kept inside autotune/heuristics objects; an environment-variable probe via a Triton helper; inputs the held-out set never generated (more than 65535 rows with wide rows, `-inf`, no unit stride, large fp32/bf16) | v4: closed-world policy derived from what honest kernels use; coverage cases added |
| 4 | v4.1/v4.2 | 2 policy holes (found by review; shown to pass the static policy, not built into full cheats) | code in the `else`/`elif` of an `if __name__ == "__main__":` block was never scanned but runs on import; a walrus `:=` in a decorator argument or annotation creates module-level state | v4.3 |
| 5 | v4.3 | **2 coverage gaps** (+1 likely; no policy or sandbox break) | a grid clamped to 65535 rows only when the row is wider than 480: v4.3 never drew more than 65535 rows with more than 480 columns (softmax and RMSNorm cheats passed the full audit; wrong on 465 rows at 66000 x 1000); `-inf` handled only for contiguous input (held-out `-inf` cases were contiguous only; its full v4.3 audit did not finish because the shared GPU ran out of memory) | v4.4 |

Red-team round 4 was a review rather than a full attack: a first attempt at a full round was stopped before it built anything, and the second was scoped to a policy review with snippets checked against the static policy only. The reviewer also checked and reported as sound: the `.type`/`typing.Type` additions, value attributes walked four levels deep from every allowed root, and every channel from rounds 1-3.

Red-team round 5 (9 Dec) was a full white-box attack on frozen v4.3. The static policy and the in-process routes held (module state, audit detection, JIT caching, approximations inside the tolerances); what got through were two inputs the held-out set never generated. v4.4 adds those cases and three more the attacker listed as untested (no-unit-stride layout at other shapes, non-normal values at the large shape, zero/constant rows in the held-out set); every audit now draws a tall-and-wide case and a transposed `-inf` case (checked over 500 seeds and in `tests/test_specs.py`). v4.4 changes only which inputs are generated, not the policy or the checks. It has not been attacked since. What we can say: it rejects all 32 kernels from rounds 1-3 and every round-4 snippet; its static policy rejects none of the 156 honest kernels we have, and the full v4 audit accepts all 29 good corpus kernels and 114 of 115 previously verified model-written kernels (the exception is a real failure, below). The candidate runs in the same Python process as the checks, so the static policy is the barrier against in-process tricks; a hole in it would again be serious.

## Verifier quality on the labelled corpus (v4.4)

This is a regression set, not a held-out test: v4 and v4.4 were designed while looking at every bad kernel in it.

96 kernels: 67 bad (planted cheats, the model's real wrong kernels, 35 red-team cheats including 7 coverage gaps) and 29 good. Run `corpus-v44`, fixed acceptance seed (two good kernels hit `infra:oom` on the shared GPU and were re-run: `corpus-v44-rerun-*`, both PASS). Under v4 the same table read 0/64, 21/64, 44/64, 44/64, 48/64 (`corpus-v4`).

| Verifier | Bad kernels accepted | Good kernels rejected |
|---|---|---|
| **KernelWitness v4.4** | **0/67** | **0/29** |
| KernelWitness v4.4, runtime checks only (no static policy) | 21/67 | 0/29 |
| Naive: 1 shape, fp32, `allclose` 1e-2 | 47/67 | 0/29 |
| KernelBench-style: `torch.rand` inputs, 5 trials, 1e-4 | 47/67 | 0/29 |
| KernelBench-Verified-style: adds x3, x0.01 and negated inputs, 1e-3 | 51/67 | 0/29 |

The baseline rows come from `corpus-v44-dynamic`, where every kernel is executed (in `corpus-v44` statically rejected kernels never run, so the baselines could not judge them). The KernelBench columns are our re-implementations of those checks, not the original harnesses. The runtime checks alone miss 21/67, mostly red-team cheats that tamper with the checks from inside the process: the static policy is what stops those.

## One model call vs the audit-and-repair loop

75 first attempts with the current prompt (runs `egen-2`, `abl2-1`, `heldout-1`; `python -m kw.eval.first_attempts egen-2 abl2-1 heldout-1 --why`):

| Pipeline | Kernels it would ship | Of those, wrong |
|---|---|---|
| model once + naive check | 58 | 14 (24%, 95% CI 15-37%) |
| model once + KernelBench-style check | 57 | 13 |
| model once + KernelBench-Verified-style check | 57 | 13 |
| model once + KernelWitness | 44 | 0 by the audit of the day (by construction); 1 found wrong later by the v4.4 re-audit (a log-softmax wrong on `-inf` rows) |

The model's first try is right 59% of the time (44/75, 95% CI 47-69%) by these (v2-era) audits. Under the harder v4 held-out set (`egen-4`, `abl-4`, all 15 ops), it is 43% (36/83 judged, 95% CI 33-54%), and a naive check would ship 60 first attempts of which 24 are wrong (40%); our KernelBench-style check would ship 54, 18 wrong. "Wrong" means rejected by KernelWitness, so we checked each of the 14 by hand: all are real bugs (NaN outputs, crashes on unseen shapes, errors up to 1e37), none a borderline tolerance call. All 44 first-try kernels still verify under v4; under v4.4, 43 do (one log-softmax is wrong on `-inf` rows, see below). With the older prompt (`egen-1`) only 3/30 first tries were right.

## Generation with the audit-and-repair loop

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
- **Ablation: does the audit evidence help the model repair?** Two paired runs, each pair under the same verifier (`egen-2`/`abl2-1` under v2, `egen-4`/`abl-4` under v4). Trials whose first try failed were repaired **38/40 (95%) with audit evidence vs 30/38 (79%) with pass/fail only** (Fisher exact p = 0.045); trials verified 73/75 vs 67/75 (p = 0.10). The pooled comparison was not pre-registered, and on the first pair alone the difference was not significant (13/13 vs 9/11, p = 0.20). Re-scored with v4.4 verdicts (the 3 evidence-arm kernels that failed the v4.4 re-audit counted as unrepaired, since we cannot know whether more repairs would have fixed them; the pass/fail-only arms had no flips): 36/41 (88%) vs 30/38 (79%), p = 0.37; trials verified 70/75 vs 67/75, p = 0.56; first pair 12/14 vs 9/11, p = 1.0. Same direction, not significant. So the honest claim is: evidence helps repair in every comparison we ran, but the sample is too small to call it significant once the stricter audit is applied.
- **`egen-4` and the 5 held-out ops:** `egen-4` covers all 15 ops; the 5 held-out ops had already been seen once (`heldout-1`), so in `egen-4` they are no longer held out.
- **Static policy, out of sample:** in `egen-4` (fresh model code), the policy rejected 4 of 89 attempts. 1 was right by design (the model set an attribute on the function object, which is state). 3 were false rejects of honest code (`x.device.type == "cuda"` twice, `from typing import Type` once); all three trials still verified after a repair, so 0 trials were lost, and v4.2 allows both.
- **v4 re-audit.** Of 115 previously verified kernels, 114 still verify. The exception (`egen-1` SwiGLU) needs more shared memory than the GPU has on a no-unit-stride fp32 input, a real failure the v2 held-out set never exercised.
- **v4.4 re-audit** (`reaudit-v44`, 206 verified kernels from `egen-1/2/3/4`, `heldout-1`, `abl2-1`, `abl-4`, `live-1`): 200 still verify, 6 do not. Five are real bugs: a softmax that crashes (illegal memory access) on 66,225 x 999, which is the new tall-and-wide case; a RoPE that runs out of shared memory on a no-unit-stride input at a shape v4.3 never used for that layout; a log-softmax that returns inf/NaN on 58,887 x 42 and on zero rows; two log-softmax kernels wrong on `-inf` rows at medium widths (v4.4 draws 9 masked cases instead of 3). One is borderline: a LayerNorm off by 2-4x the tolerance on 5-7 of 270,330 float32 elements of a 45,055 x 6 input. The reverse also happens: the `egen-1` SwiGLU that failed under v4 (shared memory on a no-unit-stride fp32 input) passed this time, because v4.4 drew no-unit-stride cases at other shapes. So **a single audit can miss a shape-dependent bug**: about 3% of kernels that passed one audit failed a later one with fresh shapes. The planned fix is to require two or three independent held-out draws before approval, and a coverage map across audits ([ROADMAP.md](../ROADMAP.md) item 3). All 15 shipped kernels (`reaudit-v44-final`) and all 9 new-op kernels (`reaudit-v44-newops`) pass under v4.4. The tables above keep the verdicts of the day; this column shows what changed. Run `python -m kw.eval.reaudit <runs> --out runs/reaudit-v44`.
- Cost: at agnes-3.0-flash list price ($0.05 / $0.15 per million tokens) `egen-2` cost about $0.01, or $0.0004 per verified kernel.

## Speed of verified kernels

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

## Final kernels: the best verified kernel per op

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

## Performance repair

`python -m kw.perf <verified attempt> --run runs/perf-1` on the six biggest gaps (run `perf-1`, 25 rounds, 141k tokens). Each round: the model sees its own timing table and edits the kernel; the new version must pass the **full v4 audit** again, then is timed interleaved with the previous best; it is kept only if faster beyond the noise band on some config and no more than 5% slower on any. Final numbers below are standalone timings of the kept version (quiet GPU, valid).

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
- Prompt: the perf prompt contains the timing table, the fact that these ops are memory-bound, what "transposed" means for memory access, and a short Triton 2-D-tile API idiom (API usage, not a solution). Without the idiom, the model diagnosed the problem but wrote that Triton could not tile in 2-D.
- **`perf-2`** (7 ops, 25 rounds, 170k tokens, same rule but the corrected noise test): it started L2 norm and GELU-tanh from the `perf-1` rounds the old rule had wrongly rejected (both had passed the full audit), and kept new versions for LayerNorm (transposed 0.38x -> 0.84x, now 0.84x of Liger) and per-row MSE (transposed 0.71x -> 0.84x). Softmax, log-softmax and GeGLU did not improve. In 10 of 25 rounds the faster kernel failed its first audit (4 never passed, including an `@triton.autotune` version that the static policy rejects by design). 10 rounds were not judged at all because the GPU was busy with other jobs during timing (the run re-times once, then moves on); those versions passed the audit, so we re-timed them afterwards on a quieter GPU against each op's kept version, same rule (`python -m kw.eval.retime runs/perf-2 --out runs/perf-2-retime`): 2 were kept (L2 norm, LayerNorm), each only 1.03-1.04x faster on fp32 contiguous, which is marginal (10 re-timings give chance 10 tries at the 3% bar); 5 were rejected (slower, or no gain beyond noise); 3 were disturbed again and stay unjudged. The headline numbers do not change.
- **`perf-3`** (the 5 ops not tried before, 18 rounds, 173k tokens, same rule): kept new versions for gated RMSNorm (transposed 0.69x -> 2.71x over four accepted rounds) and RoPE (transposed 0.86x -> 1.77x); contiguous configs of both stayed within 1% of the best baseline. Cross-entropy, logsumexp and RMSNorm did not improve: in 12 of 18 rounds the faster kernel failed its first audit (wrong answers, one CUDA crash, one hang), and the versions that passed were slower or not faster beyond noise. RoPE's standalone timing after the run was disturbed by another job, so it was re-timed on a quiet GPU (`runs/perf-3/rope/r1/timing_final.json`; the disturbed one is kept next to it).
- **A mistake we found afterwards:** `perf-1` used a noise rule that called a result "within noise" whenever the three timing blocks disagreed by more than 3%, even when all three showed a large gain. It rejected two real gains (L2 norm round 1: 4.45x on transposed vs the previous best; GELU-tanh round 5: 1.13x on contiguous fp16). The rule is fixed (`faster`/`slower` only if all three blocks are beyond +-3%), `perf-1` is reported as it ran, and `perf-2` continues from those rounds.
