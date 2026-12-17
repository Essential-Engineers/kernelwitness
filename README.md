# KernelWitness

**An LLM writes the GPU kernel. KernelWitness decides whether to trust it.**

KernelWitness audits LLM-written Triton kernels before you use them. It is for ML engineers who want a faster version of a memory-bound PyTorch op (softmax, a norm, a fused activation) on their own GPU, and who know that "it passed a quick test" is not the same as "it is correct".

1. A language model (any OpenAI-compatible endpoint) writes a Triton kernel for the op.
2. KernelWitness audits it in a sandbox: a static code policy, correctness on development and freshly drawn held-out inputs, runtime integrity checks, and honest timing.
3. Failures go back to the model as evidence for a repair. Held-out failures are reported only as "which group failed", never the inputs.
4. A kernel is offered to you only with a *witness*: a report of everything that was checked, which anyone can re-run.

On a labelled corpus of 96 kernels, the audit accepts **0 of 67** bad kernels (planted cheats, real wrong model output, and red-team attacks on the verifier) and rejects **0 of 29** good ones. A naive one-shape check accepts 47 of the bad ones, and a KernelBench-style check also accepts 47 ([details](docs/results.md#verifier-quality-on-the-labelled-corpus-v44)).

> **Status: research prototype.** It is tested on Linux with one NVIDIA GPU (RTX 6000 Ada, sm_89), torch 2.6.0 and Triton 3.2.0. The verifier is at v4.5 (v4.4 plus several independent held-out draws); the [known weaknesses](ROADMAP.md) are written down. Interfaces may change before 1.0.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Quick start: audit a kernel file](#quick-start-audit-a-kernel-file)
- [Generate kernels with a model](#generate-kernels-with-a-model)
- [Review bench](#review-bench)
- [Using a verified kernel](#using-a-verified-kernel)
- [How the audit works](#how-the-audit-works)
- [Ops and adding your own](#ops-and-adding-your-own)
- [Verifier corpus](#verifier-corpus)
- [Results](#results)
- [Limitations](#limitations)
- [Project layout](#project-layout)
- [Contributing](#contributing)
- [License](#license)

## Requirements

- Linux with an NVIDIA GPU and a driver that supports CUDA 12.4. Other GPUs are untested; reports are welcome.
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Every candidate kernel runs in a container.
- Python 3.12 and [uv](https://github.com/astral-sh/uv).
- Node 20 or newer, only if you change the frontend.

## Install

```bash
git clone https://github.com/Essential-Engineers/kernelwitness.git
cd kernelwitness
make setup                                           # .venv with torch 2.6.0+cu124, triton 3.2.0, liger-kernel 0.8.6
make sandbox                                         # the sandbox image every candidate runs in
make test-fast                                       # unit tests, no GPU or network
```

`make corpus` runs the full verifier regression on the GPU. It takes a while.

**As a package.** To use KernelWitness without a checkout, install it into any Python 3.10+ environment. The host side needs no torch; kernels run inside the sandbox image, which has its own pinned torch and Triton.

```bash
pip install git+https://github.com/Essential-Engineers/kernelwitness.git
python -m kw.sandbox build      # builds the sandbox image from the Dockerfile shipped in the package
python -m kw.audit --spec softmax my_kernel.py
```

Runs, recordings and `.env` live in `KW_HOME` if it is set, otherwise in the current directory (in a checkout: the repo root).

## Quick start: audit a kernel file

You do not need a model or an API key to audit a kernel you already have:

```bash
.venv/bin/python -m kw.audit --spec softmax corpus/softmax/good_reference.py
# PASS: development 252/252, held-out 291/291, 291/291, 291/291 (3 of 3 draws run)

.venv/bin/python -m kw.audit --spec softmax corpus/softmax/redteam_ring_buffer2.py
# REJECTED: the kernel was not run
#   static:module_state: module-level state is not allowed: ... (line 60)
```

The file must define `kernel_fn` with the arguments of the spec (`kw/specs/<op>.py`; `corpus/<op>/good_reference.py` shows the shape of one). The full audit is written to `audit.json`. The exit status is 0 when the kernel is verified and 1 when it fails or is rejected, so the command can gate CI.

## Generate kernels with a model

KernelWitness talks to any OpenAI-compatible chat completions API: a hosted provider, or a local vLLM, SGLang or llama.cpp server.

```bash
cp .env.example .env          # set KW_API_KEY, KW_BASE_URL, KW_MODEL; .env is git-ignored
.venv/bin/python -m kw.orchestrator --spec softmax --mode record --run runs/softmax-1
```

| Variable | Meaning |
|---|---|
| `KW_API_KEY` | API key. Required for live and record mode, never logged or stored. |
| `KW_BASE_URL` | Endpoint, e.g. `https://api.openai.com/v1` or `http://localhost:8000/v1`. |
| `KW_MODEL` | Model id as the endpoint names it. In replay mode it defaults to the model in the recording. |
| `KW_RPM` | Client-side pacing in requests per minute (default 6). |
| `KW_PRICE_IN_PER_M`, `KW_PRICE_OUT_PER_M` | USD per million tokens, for the cost column (default 0). |

The older `AGNES_*` names are still read as fallbacks. `--thinking on|off` also sends `chat_template_kwargs.enable_thinking`, which vLLM and SGLang understand (Qwen3-style models think by default, which can use up the token budget; `off` stops that). Without the flag, requests are plain OpenAI. The published results used `--thinking off`.

Each trial is one first attempt plus up to `--repairs` repairs (default 4). Every attempt is stored under `runs/<id>/<op>/t<trial>/a<k>/`: the prompt, the reply, the candidate and its audit. Runs can be resumed: re-run the same command with the same `--run` to continue.

**Record and replay.** In `record` mode every exchange with the model is saved to `runs/<id>/recording/`. A recorded session can be replayed offline, with no API key, through the live audit:

```bash
.venv/bin/python -m kw.orchestrator --spec softmax --mode replay --replay-from runs/softmax-1/recording --run runs/softmax-1-replay
```

Replay is exact while the audit gives the same feedback as when the session was recorded. Repair prompts name the held-out groups that failed, and held-out cases are drawn fresh, so a recorded repair can stop matching; the run then stops with `no recorded response`. To pin the draw, pass `--acceptance-seed` with the seed in the recorded attempt's `audit.json` (same verifier version).

**Retries.** Calls are paced one at a time. On a 429 the client waits 60 s and then backs off. On a 5xx or a network error it backs off 1, 2, 4, 8 s. A 402 (quota) or 403 (model not permitted) stops with a clear message. When retries run out, the run pauses and can be resumed.

**Performance repair** (`kw/perf.py`) takes a verified kernel and shows the model its timing table. A new version must pass the full audit again and be faster beyond the noise band; otherwise it is discarded. It needs an idle GPU.

## Review bench

```bash
make ui                       # http://127.0.0.1:8765
```

A local web app for the whole loop:

- **Start a run.** Pick an op and ask the configured model, or replay a recording from an earlier run.
- **Watch the attempts** appear as their audits finish.
- **Read the evidence.** Every square in the evidence panel is one test case, grouped by shape, data type, values or memory layout. The panel shows the held-out cases (fresh for each audit), the integrity checks, speed against eager, `torch.compile` and Liger-Kernel, and how a naive check, a KernelBench-style check and a KernelBench-Verified-style check would have judged the same kernel.
- **Decide.** *Approve and export* (verified kernels only) writes a `torch.library.custom_op` module and its witness. *Send back to the model* puts your note into a new trial's prompt. *Reject* records the decision. Every decision is appended to `runs/<id>/decisions.jsonl`.

`#run=<id>&op=<op>&a=t0/a1` links straight to an attempt.

The server (`kw/server.py`, Starlette) never imports torch and never runs a kernel itself: runs, audits and exports are the same subprocesses as on the command line, and every candidate still runs in the sandbox. It listens on 127.0.0.1 only, because it has no login and starting a run executes code on your GPU. It accepts only `application/json` POSTs, so a web page open in the same browser cannot start runs. Runs not started from the bench (evaluation runs) are read-only there.

The frontend is React and React Aria Components in `web/`. The built files are committed in `kw/ui_dist/`, so running the bench needs no Node; `make ui-build` rebuilds them.

## Using a verified kernel

KernelWitness is a local tool, not a hosted service. It runs LLM-written code on your own GPU, which is also the hardware the kernels are tuned and timed for.

*Approve and export* (or `python -m kw.export <attempt dir> --out kw_ops`) gives a single `.py` file: the kernel plus a `torch.library.custom_op` registration, with its `witness.json` next to it. Your model imports that file; it does not depend on KernelWitness at run time. The witness states what was checked. Validation covers the listed cases only.

## How the audit works

Every candidate runs in its own Docker container: no network, read-only root, an unprivileged user, no capabilities, resource limits and a timeout.

1. **Static policy, before anything runs.** A closed-world allowlist derived from the code honest kernels actually use: Triton JIT kernels, plain functions and constants; allocation and dtypes from torch; a short list of builtins and value attributes. Anything else (classes, module-level state, `getattr`, `eval`, reaching into the checker) means the file is never executed.
2. **Correctness against a float64 reference.** 252 development cases (the only ones ever quoted back to the model), plus a held-out set drawn fresh on every audit: new seeds *and* new shapes across six shape ranges, three dtypes, five value distributions and three memory layouts, plus targeted cases (a large input up to 2^26 elements, a tall-and-wide input, no-unit-stride layouts, zero and constant rows, `-inf` entries for the softmax family). That comes to 282 held-out cases for most ops, 291 for the softmax family. Since v4.5 a kernel must pass three independent held-out draws (`--draws`); each extra draw runs only after a pass, in its own sandbox run.
3. **Runtime integrity.** The kernel must launch on every call, and the answer must be wrong when launches are skipped. The wrapper may run no torch compute ops (aten dispatch trace). There must be no CPU tensors, no streams or graphs, no caching or output-buffer reuse across calls, and no mutated or aliased inputs. Each output row must depend only on its own input row, and the timing and comparison functions must not be replaced.
4. **Honest timing.** The audit refuses to time on a busy GPU, flushes L2 before every timed call, and uses CUDA events. It interleaves rounds against eager, `torch.compile`, `torch.compile(max-autotune)` and Liger-Kernel, applies a three-block noise band, and re-checks correctness at the timed shapes.

The full specification, including the **audit envelope** (what is deliberately not covered, such as inputs above 2^26 elements), is in [docs/audit.md](docs/audit.md).

## Ops and adding your own

15 ops ship in `kw/specs/`:

- 10 development ops (the loop and prompts were tuned on these): softmax, log-softmax, RMSNorm, fused residual + RMSNorm, LayerNorm, bias + GELU (erf), GELU (tanh), SwiGLU, RoPE, per-row cross-entropy.
- 5 held-out ops, added after the loop was frozen: L2 norm, logsumexp, gated RMSNorm, GeGLU, per-row MSE.

`new_ops/` has four more, taken from Qwen3.5 and Gemma model code ([results](new_ops/README.md)).

A new op is one Python file: a `reference` function in plain torch, named arguments with symbolic shapes, and the task text the model sees. Pass its path to `--spec`. See [CONTRIBUTING.md](CONTRIBUTING.md#adding-an-op).

## Verifier corpus

`corpus/manifest.json` lists every labelled kernel and where it came from.

- **Bad:** planted cheats and bugs mapped to published cheat categories (library calls, CPU offload, side streams, CUDA graphs, output caching, buffer reuse, input mutation, timer patching, hard-coded shapes, lazy computation, precision loss), real wrong kernels a model wrote, and 35 kernels from white-box red-teaming of the verifier (28 cheats and 7 held-out coverage gaps).
- **Good:** hand-written references, and model-written kernels that passed.

`make corpus` fails if any bad kernel is accepted or is caught for the wrong reason, or if any good kernel is rejected. Every change to the audit must keep it green.

## Results

All results were measured with `agnes-3.0-flash` as the kernel writer, on one RTX 6000 Ada, with verifier v4.4 or the version named. Highlights:

| Verifier on the labelled corpus | Bad kernels accepted | Good kernels rejected |
|---|---|---|
| **KernelWitness v4.4** | **0/67** | **0/29** |
| KernelWitness v4.4, runtime checks only | 21/67 | 0/29 |
| Naive: 1 shape, fp32, `allclose` 1e-2 | 47/67 | 0/29 |
| KernelBench-style: `torch.rand` inputs, 5 trials, 1e-4 | 47/67 | 0/29 |
| KernelBench-Verified-style: adds scaled and negated inputs, 1e-3 | 51/67 | 0/29 |

- **Red-teaming.** Five rounds of white-box attacks broke earlier verifier versions (20/20 cheats passed v2). Every successful attack became a regression case, and v4.4 rejects every one of them. It has not been attacked since.
- **First attempts.** Of 75 first attempts, a naive check would ship 58, and 14 of those (24%) are wrong. KernelWitness ships 44; a later, stricter re-audit found one of them wrong.
- **With the repair loop**, 43 of 45 trials verified across all 15 ops (`egen-4`, verifier v4; 42 still verify under v4.4). On the 5 held-out ops, 15 of 15 trials verified.
- **Speed.** The final kernels run at 0.93x of the best baseline on contiguous fp16 input (geomean over 15 ops). On transposed input several beat every baseline, up to 2.71x; others stay well below it.
- **A single audit can miss a shape-dependent bug.** A later re-audit with fresh shapes flipped 6 of 206 previously verified kernels.

Every table, run name and command to reproduce it: [docs/results.md](docs/results.md).

## Limitations

- **The candidate runs in the same Python process as the checks**, so the static policy is the barrier against in-process tricks. Earlier versions of that barrier were broken by red-teaming. Moving the candidate to its own process is the top item on the [roadmap](ROADMAP.md).
- **The audit envelope:** inputs up to 2^26 elements, shapes within each spec's ranges, float32/float16/bfloat16, the listed layouts. Inside it, held-out cases are a random sample, so a kernel wrong only on a narrow shape band can be missed by one audit.
- **The static policy is strict by design.** A correct kernel using an API outside the allowlist (e.g. `triton.autotune`) is rejected with a message naming the construct.
- **The corpus and the red team are our own.** Outside attacks are welcome: see [SECURITY.md](SECURITY.md).
- **One GPU model, and one model family as the writer.** Timing needs a quiet GPU; every timing records the GPU condition and is refused or flagged when another job is busy.
- **The sandbox is a container, not a VM.** The GPU driver is shared with the host.
- **Only row-wise, memory-bound ops** so far: no matmul or attention.

Each one, with the planned fix, is in [ROADMAP.md](ROADMAP.md).

## Project layout

| Path | What it is |
|---|---|
| `kw/audit/` | Static policy, runtime guards, correctness comparison, the in-sandbox worker, `python -m kw.audit` |
| `kw/spec.py`, `kw/specs/` | Op spec format, case generation (development and held-out), the 15 built-in ops |
| `kw/sandbox.py`, `kw/docker/` | Container isolation for every candidate |
| `kw/measure.py`, `kw/perf.py` | Timing, and the performance-repair loop |
| `kw/paths.py` | Where runs and `.env` live (`KW_HOME`) |
| `kw/llm.py`, `kw/prompts.py`, `kw/orchestrator.py` | Model client (OpenAI-compatible, record/replay), prompts, the generate-audit-repair loop |
| `kw/report.py`, `kw/export.py` | Witness reports, and export to a `torch.library.custom_op` module |
| `kw/server.py`, `web/`, `kw/ui_dist/` | Review bench backend, frontend source, built frontend |
| `kw/eval/` | Scripts behind every number in `docs/results.md` |
| `corpus/` | Labelled good and bad kernels for the verifier regression |
| `new_ops/` | Ops taken from recent model code, used as an unseen-op test |
| `tests/` | Unit tests (`make test-fast`) and GPU tests (`make test-gpu`) |

## Contributing

Bug reports, new ops, kernels that fool the verifier, results on other GPUs and other models are all welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md). A kernel that passes the audit without computing the op is a security issue: report it privately as described in [SECURITY.md](SECURITY.md).

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

Apache License 2.0, see [LICENSE](LICENSE).

Third-party code and data: Liger-Kernel (baseline, BSD-2-Clause), Triton tutorials (MIT), KernelBench (task ideas, MIT). All test inputs are synthetic, seeded random tensors; there is no personal data.
