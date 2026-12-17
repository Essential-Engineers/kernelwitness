# Contributing to KernelWitness

Thanks for helping. KernelWitness decides whether code is trustworthy, so changes are held to one rule above all others: **the verifier regression must stay green.** No bad kernel in the corpus may be accepted, no good kernel rejected.

## Ways to help

- **Report a bug** with the bug report form. Include the command, the GPU, the torch/Triton versions and the `audit.json` if there is one.
- **Break the verifier.** A kernel that passes the audit without honestly computing the op is the most valuable contribution there is. Report it privately first ([SECURITY.md](SECURITY.md)); once it is fixed it joins the corpus with credit to you.
- **Add an op** (below), or results on another GPU or with another model.
- **Pick up a roadmap item** from [ROADMAP.md](ROADMAP.md). Open an issue first so work is not duplicated.

## Development setup

You need the [requirements](README.md#requirements) from the README.

```bash
make setup
docker build -t kernelwitness-sandbox:0.1 docker
make test-fast          # no GPU, no network: run before every commit
make test-gpu           # correctness tests on the GPU
make corpus             # full verifier regression (GPU, slow): run for any change under kw/audit, kw/spec.py, kw/sandbox.py
```

Timing tests (`-m idle_gpu`) and performance repair need an idle GPU. On a shared GPU, run correctness work only.

The frontend lives in `web/` (React, React Aria Components, Vite). After changing it, run `make ui-build` and commit the rebuilt `kw/ui_dist/` along with the source.

## Pull requests

- One topic per pull request. Describe what changed and why, and how you tested it.
- Add or update tests. A fix to the audit comes with a corpus kernel or a unit test that fails without it.
- Changes to what the audit accepts or rejects (`kw/audit/`, `kw/spec.py`, the tolerances) need a `make corpus` result in the pull request, and bump the verifier version in the code comments and docs.
- Keep claims honest. Numbers in `docs/results.md` name the verifier version, the run and the command that produced them.
- Never commit `.env`, API keys, or `runs/` (it holds prompts and model output).

## Adding an op

An op is one Python file in `kw/specs/` (built in) or anywhere else (pass its path to `--spec`). It defines a subclass of `kw.spec.OpSpec`. Copy a similar spec, for example `kw/specs/rmsnorm.py`, and set:

- `name`, and `args`: the named inputs with symbolic shapes (`Arg("x", ("M", "N"))`),
- `task`: the text the model sees (formula, dtypes, shape ranges, numerical hints),
- `reference`: the op in plain torch, evaluated in float64,
- optionally `eager`: how a typical framework computes it, used as the eager baseline when timing.

Then:

1. Write a correct kernel by hand in `corpus/<op>/good_reference.py` and run `.venv/bin/python -m kw.audit --spec <op or path> corpus/<op>/good_reference.py`. It must pass. If an honest kernel fails on a tolerance, the spec needs fixing, not the kernel.
2. Add the kernel to `corpus/manifest.json` with label `good` and run `make corpus`.
3. Built-in ops are counted in `tests/test_specs.py` and `tests/test_server.py`; update the counts.

## Adding a corpus kernel

Every kernel in `corpus/` has an entry in `corpus/manifest.json`: the spec, the file, its label (`good` or `bad`), its class, and where it came from. Each bad class has expected reason codes in `kw/eval/corpus.py` (`EXPECTED`). A bad kernel must be rejected *for an expected reason*; one caught for a different reason counts as a regression failure.

## Code style

Python 3.10+ and the standard library where possible. Keep functions small and comments about *why*. Kernels and specs follow the existing files.

## License

By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), the license of this project.
