PY := .venv/bin/python
export PYTHONNOUSERSITE := 1

.PHONY: setup test-fast test-gpu corpus demo

setup:            ## pinned venv (torch 2.6.0+cu124, triton 3.2.0)
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) --index-strategy unsafe-best-match -r requirements.txt

test-fast:        ## no GPU, no network
	$(PY) -m pytest -q tests -m "not gpu and not idle_gpu and not slow"

test-gpu:         ## correctness-only GPU tests (fine under load if memory is free)
	$(PY) -m pytest -q tests -m "gpu or not idle_gpu"

corpus:           ## verifier regression: every planted bug/cheat must be caught, every good kernel accepted
	$(PY) -m kw.eval.corpus --jobs 2

demo:             ## reproducible test case: replay a recorded Agnes session (SwiGLU) through the live sandboxed audit
	$(PY) -m kw.demo
