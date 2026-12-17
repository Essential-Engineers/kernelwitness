# Changelog

All notable changes to this project are listed here. Verifier versions (`v4.4`, ...) are tracked separately from package versions; a verifier change is always called out.

## [Unreleased]

### Added
- Apache-2.0 license, contributing guide, code of conduct, security policy, issue and pull request templates, CI for the unit tests.
- `python -m kw.audit --spec <op> <kernel.py>`: audit one kernel file in the sandbox, with an exit status usable in CI.
- `docs/audit.md` (full audit specification) and `docs/results.md` (all evaluation results); `ROADMAP.md` (known weaknesses and planned fixes).

### Changed
- The model client works with any OpenAI-compatible endpoint: `kw/agnes.py` is now `kw/llm.py` (`LLMClient`), configured with `KW_API_KEY`, `KW_BASE_URL` and `KW_MODEL`. The older `AGNES_*` variables are still read. The base URL and model have no built-in default.
- Requests no longer send `chat_template_kwargs` unless `--thinking` is given. Recordings made earlier still replay.
- New runs save recordings to `runs/<id>/recording/` (older runs used `runs/<id>/agnes/`, which the bench still finds). Reason codes `agnes:no_code` and `agnes:repeated_code` are now `model:no_code` and `model:repeated_code`.
- Bench API: `status.agnes_key` is now `status.llm_ready`; the run summary field `agnes` is now `model_calls`; the witness field `agnes` is now `generator`.

### Removed
- The shipped demo recording and `make demo`. Replay works with any recording from an earlier run.
- The early feasibility scripts (`gonogo/`).

The verifier is unchanged in this release (v4.4).

## [0.2.0]

Verifier v4.4, the review bench, performance repair, and the evaluation in `docs/results.md`.
