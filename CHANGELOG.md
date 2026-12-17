# Changelog

All notable changes to this project are listed here. Verifier versions (`v4.4`, ...) are tracked separately from package versions; a verifier change is always called out.

## [Unreleased]

### Verifier v4.5
- A kernel is verified only if it passes several independent held-out draws (`--draws`, default 3) instead of one. Extra draws run only after a pass, each in its own sandbox run; the first failing draw is reported and fed back to repair. Draw seeds derive from `acceptance_seed`. `--draws 1` reproduces v4.4. `audit.json` and the witness record `verifier`, `draws` and `acceptance_draws`.
- The witness's reproduce command is now the sandboxed `python -m kw.audit ... --acceptance-seed S --draws N`.

### Added
- Works as a plain `pip install`: `kw/paths.py` puts runs and `.env` in `KW_HOME` or the current directory (the repo root in a checkout); the sandbox Dockerfile moved to `kw/docker/` and ships in the package; `python -m kw.sandbox build` / `make sandbox` builds the image.
- Apache-2.0 license, contributing guide, code of conduct, security policy, issue and pull request templates, CI for the unit tests.
- `python -m kw.audit --spec <op> <kernel.py>`: audit one kernel file in the sandbox, with an exit status usable in CI.
- `docs/audit.md` (full audit specification) and `docs/results.md` (all evaluation results); `ROADMAP.md` (known weaknesses and planned fixes).

### Changed
- The model client works with any OpenAI-compatible endpoint: `kw/agnes.py` is now `kw/llm.py` (`LLMClient`), configured with `KW_API_KEY`, `KW_BASE_URL` and `KW_MODEL`. The older `AGNES_*` variables are still read. The base URL and model have no built-in default.
- `--thinking` is now `--thinking on|off` (orchestrator and perf repair). Without it, requests are plain OpenAI and send no `chat_template_kwargs`; `off` reproduces the published runs. Recordings made earlier still replay.
- A replay that no longer matches its recording stops with a clear message instead of a traceback.
- New runs save recordings to `runs/<id>/recording/` (older runs used `runs/<id>/agnes/`, which the bench still finds). Reason codes `agnes:no_code` and `agnes:repeated_code` are now `model:no_code` and `model:repeated_code`.
- Bench API: `status.agnes_key` is now `status.llm_ready`; the run summary field `agnes` is now `model_calls`; the witness field `agnes` is now `generator`.

### Fixed
- `tests/test_sandbox.py::test_process_crash_fails_only_that_attempt` probed a crash with `getattr`, which the static policy has rejected since v3; it now uses an allowed out-of-bounds store and checks for `integrity:cuda_crash`.

### Removed
- The shipped demo recording and `make demo`. Replay works with any recording from an earlier run.
- The early feasibility scripts (`gonogo/`).


## [0.2.0]

Verifier v4.4, the review bench, performance repair, and the evaluation in `docs/results.md`.
