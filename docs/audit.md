# What the audit checks (verifier v4.4)

This is the full specification of one audit. The code is in `kw/audit/`, `kw/spec.py`, `kw/sandbox.py` and `kw/measure.py`; the evidence that it works is in [results.md](results.md).

Every candidate runs in its own Docker container (`kw/sandbox.py`): no network, read-only root, an unprivileged user, no capabilities, resource limits, a timeout.

1. **Static policy, checked before anything runs** (`kw/audit/static.py`). A kernel file may contain only:
   - imports of torch, triton, triton.language, libdevice, math, typing
   - `@triton.jit` kernels, plain functions, and constants at module level (no classes, no `if` blocks, no module-level objects, no `global`, no `:=` outside function bodies, no mutable defaults, no attribute assignment)
   - from torch: allocation (`empty`, `empty_like`, `zeros`, ...) and dtypes; from triton: `jit`, `cdiv`, `next_power_of_2`; from triton.language: Triton builtins, JIT functions, dtypes and `constexpr` only
   - on values: 18 attributes (`shape`, `stride`, `dtype`, `to`, `fill_`, `device.type`, ...); none on kernel objects except launching them
   - a short list of builtins (`range`, `len`, `min`, `max`, ...); no `getattr`, `type`, `eval`, `open`, ...

   Any violation means the file is never executed. The list was derived from the code honest kernels actually use (127 verified model-written kernels, 29 good corpus kernels), so it accepts all of those by construction. Out of sample: over all 378 model-written kernel files we have (including failed attempts and performance-repair rounds), it rejects 9, of which 8 were already broken (0/252 development cases) and 1 was an honest kernel using `x.element_size()`, which v4.1 now allows. The fresh `egen-4` run will give the clean out-of-sample rate. The policy exists because the candidate runs in the same Python process as the checks: without it, a kernel can reach into the checker (see [Red-teaming the verifier](results.md#red-teaming-the-verifier)).
2. **Correctness:** compared against a float64 reference.
   - **Development set:** 252 cases (6 shapes, 3 dtypes, 5 value distributions, 2 layouts). Only these are ever quoted back to the model.
   - **Held-out acceptance set:** fresh seeds AND fresh shapes on every audit: one shape drawn from each of 6 ranges (few rows; medium; 20k-70k short rows; very wide rows; generic; more than 65535 rows), x 3 dtypes x 5 value distributions (normal, x3, x0.01, negated, x200) x 3 layouts (contiguous, transposed, sliced with an offset). Plus targeted cases, per dtype: one large case (2^22-2^26 elements, random value distribution); one tall-and-wide case (more than 65535 rows and more than 480 columns, up to 2^26 elements; v4.4); a layout with no unit stride at a random held-out shape; zero or constant rows (v4.4); and for the softmax family `-inf` entries in contiguous, transposed and one strided layout (v4.4; v4.3 tested `-inf` contiguous only). 282 held-out cases per audit for most ops, 291 for the softmax family.
   - **Tolerances:** calibrated from a careful float32 implementation and the op's conditioning; each output must pass an element-wise and a relative-L2 check. The reference is computed only after the candidate returns.
3. **Integrity (runtime):** a Triton kernel must launch on every call and the answer must be wrong when launches are skipped; the wrapper may run no torch compute ops (aten dispatch trace, with op namespaces); no CPU tensors; no streams or graphs; no caching or output-buffer reuse across 4 calls; inputs not mutated or aliased; each output row depends only on its own input row; timing and comparison functions not replaced.
4. **Measurement** (`kw/measure.py`, run inside the same sandbox): a GPU gate (refuses to time a busy GPU; labels resident processes), 256 MB L2 flush before every timed call, CUDA events, interleaved rounds against eager / `torch.compile` / `torch.compile(max-autotune)` / Liger-Kernel, a 3-block noise band, a check that work does not escape the timer, correctness re-checked at the timed shapes, and % of the 960 GB/s DRAM peak.

## The audit envelope

Stated, not hidden: inputs up to 2^26 elements; shapes within each spec's declared ranges; the dtypes float32/float16/bfloat16; the layouts above. A kernel that misbehaves only outside this envelope (e.g. above 2^26 elements) is not caught.
