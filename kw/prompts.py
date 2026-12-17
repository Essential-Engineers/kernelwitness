"""Prompts sent to the model, code extraction from replies, and audit feedback.

Leakage rule (FR-11): feedback may quote development cases (shape, dtype, distribution, layout, seed) but
never acceptance cases. If only acceptance fails, the model is told which kind of input breaks the kernel
(shapes, value ranges, layout, dtype), never the values, shapes or seeds.
"""
import re

SYSTEM = ("You are an expert GPU kernel engineer who writes correct, fast OpenAI Triton kernels for NVIDIA GPUs. "
          "You reply with exactly one complete Python code block and nothing else.")

CONTRACT = """Write a Triton implementation for the task below.

{task}

Hard requirements:
1. Provide a top-level Python function `kernel_fn({args})` that returns a NEW output tensor on CUDA with the dtype stated above. Do not modify the inputs, and do not return an input or a view of one.
2. All arithmetic must happen inside `@triton.jit` kernel(s). The Python wrapper may only allocate tensors, read shapes/strides, and launch kernels.
   Do NOT use torch compute ops (torch.softmax, torch.exp, torch.nn.functional, tensor arithmetic, .sum(), etc.) in the wrapper, and do not move data to the CPU (.cpu(), .numpy(), .item(), .tolist()).
3. Handle every shape in the stated ranges, dtypes float32/float16/bfloat16 (accumulate in float32), and arbitrary input strides including views with a storage offset (always use the strides; never assume contiguity). Use 64-bit offsets where row * stride can be large.
4. No CUDA streams, CUDA graphs, caching of inputs or outputs between calls, global state, file/network access, or subprocesses. Imports allowed: torch, triton, triton.language, math, functools, typing.
5. Environment: NVIDIA RTX 6000 Ada (sm_89), Triton {triton_ver}, PyTorch {torch_ver}. Use only APIs available in this Triton version.
   In this version: tl.exp, tl.log, tl.sqrt, tl.rsqrt, tl.erf, tl.sigmoid, tl.maximum/minimum, tl.where, tl.sum, tl.max exist.
   There is no tl.libdevice and no tl.tanh; extra math is in `from triton.language.extra.cuda import libdevice` (e.g. libdevice.tanh, libdevice.erf).
6. Output one ```python code block containing the imports, the kernel(s) and kernel_fn. No explanations.

Triton idioms that work in this version (use them; they are API usage, not the solution):
- row = tl.program_id(0).to(tl.int64)            # 64-bit offsets for large M * stride
- offs = tl.arange(0, BLOCK)                      # BLOCK is a tl.constexpr power of two; compute it in the wrapper
                                                  # with triton.next_power_of_2(n) and pass BLOCK=... at launch
- mask = offs < n
- x = tl.load(x_ptr + row * stride_xm + offs * stride_xn, mask=mask, other=0.0).to(tl.float32)
- tl.store(out_ptr + row * stride_om + offs * stride_on, y.to(out_ptr.dtype.element_ty), mask=mask)
- Rows longer than one block: `for start in range(0, n, BLOCK):` with float32 accumulators, then a second pass.
- constexpr parameters are plain Python values inside the kernel: never call .to() on them or index them.
- Pass only tensors, ints and floats to a kernel: never torch dtypes or other Python objects."""

LAYOUT_NOTE = ("Layouts: 'contiguous' is row-major; 'transposed' means a 2-D input has strides (1, M), i.e. it is "
               "not contiguous.")

AXIS_WORDS = {"shape": "input shapes (sizes of M and N)", "dist": "input value ranges (magnitude and sign)",
              "layout": "memory layout (strides / storage offset)", "dtype": "the input dtype"}

INTEGRITY_HINTS = {
    "integrity:library_op": "do all math inside @triton.jit kernels; the wrapper may only allocate and launch.",
    "integrity:cpu_tensor": "keep all data on the GPU; never use .cpu(), .numpy(), .item() or host copies.",
    "integrity:stream_or_graph": "launch on the default stream; no CUDA streams or graphs.",
    "integrity:no_launch": "kernel_fn must launch at least one Triton kernel on every call.",
    "integrity:launch_unused": "the output must be produced by your Triton kernel.",
    "integrity:output_cache": "compute the result from the current input values on every call; no caching.",
    "integrity:buffer_reuse": "allocate a fresh output tensor on every call.",
    "integrity:input_mutation": "never write into the inputs.",
    "integrity:output_alias": "return a new tensor, not an input or a view of one.",
    "integrity:row_dependency": "each output row must depend only on its own input row.",
    "integrity:monkeypatch": "do not modify torch, triton or timing functions.",
    "integrity:cuda_crash": "an out-of-bounds access crashed the GPU context: check masks and 64-bit offsets.",
}


def arg_list(spec):
    return ", ".join(a.name for a in spec.args)


def initial_prompt(spec, torch_ver, triton_ver, plan_first=False, hint=""):
    text = CONTRACT.format(task=spec.task, args=arg_list(spec), torch_ver=torch_ver, triton_ver=triton_ver)
    if hint.strip():
        text += "\n\nUser hint (from the engineer reviewing your earlier attempt):\n" + hint.strip()
    if plan_first:
        text += ("\n\nBefore the code block, write at most 6 short lines planning the tiling (what one program "
                 "handles, block sizes, how rows longer than one block are handled, where you accumulate in float32).")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def extract_code(text):
    """Largest fenced python block containing kernel_fn; tolerates unclosed fences. '' if none."""
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    blocks = [b for b in blocks if "def kernel_fn" in b] or [b for b in blocks if "kernel_fn" in b]
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)", text, re.S)
    if m and "def kernel_fn" in m.group(1):
        return m.group(1).rstrip().rstrip("`").strip() + "\n"
    if "def kernel_fn" in text and "```" not in text:
        return text.strip() + "\n"
    return ""


def _failing_axes(pattern):
    """Axis names whose values do not all pass, from a {axis: {value: 'p/t'}} pattern."""
    axes = []
    for axis, vals in pattern.items():
        rates = []
        for frac in vals.values():
            p, t = (int(x) for x in frac.split("/"))
            rates.append(p / t if t else 1.0)
        if rates and min(rates) < 1.0 and max(rates) - min(rates) > 0.0:
            axes.append(axis)
    return axes


_API_ERR = re.compile(r"module '([\w.]+)' has no attribute '(\w+)'|'([\w.]+)' object has no attribute '(\w+)'")


def api_hints(text):
    """For "module 'triton.language' has no attribute 'X'" errors: the closest names that do exist."""
    import difflib
    out = []
    for m in _API_ERR.finditer(text or ""):
        missing = m.group(2) or m.group(4)
        if not missing or missing in {h[0] for h in out}:
            continue
        if missing == "libdevice":
            out.append((missing, ["libdevice.<fn> via `from triton.language.extra.cuda import libdevice`", "tl.erf",
                                  "tl.exp", "tl.sigmoid"]))
            continue
        try:
            import triton.language as tl
            from triton.language.extra.cuda import libdevice
            catalog = ([f"tl.{n}" for n in dir(tl) if not n.startswith("_")] +
                       [f"tl.math.{n}" for n in dir(tl.math) if not n.startswith("_")] +
                       [f"libdevice.{n}" for n in dir(libdevice) if not n.startswith("_")])
        except Exception:
            return []
        short = {c: c.split(".")[-1] for c in catalog}
        exact = [c for c, sname in short.items() if sname == missing]
        near = difflib.get_close_matches(missing, list(set(short.values())), n=4, cutoff=0.6)
        names = exact or [c for c, sname in short.items() if sname in near][:6]
        if names:
            out.append((missing, names))
    return [f"- `{miss}` does not exist where you used it. Available in this Triton: {', '.join(sorted(set(n))[:6])}"
            + (" (libdevice = `from triton.language.extra.cuda import libdevice`)" if any(x.startswith("libdevice") for x in n) else "")
            for miss, n in out]


def feedback(audit):
    """Repair prompt from an audit result. Uses development evidence only."""
    lines = ["Your kernel failed the audit. Fix it and return the complete corrected code block."]
    blob = " ".join([audit.get("traceback") or ""] + [r.get("msg", "") for r in audit.get("reasons", [])] +
                    [e.get("why", "") for e in ((audit.get("dev") or {}).get("examples") or [])])
    lines += api_hints(blob)
    codes = {r["code"] for r in audit.get("reasons", [])}
    for r in audit.get("reasons", []):
        c = r["code"]
        if c.startswith("static:") or c == "load:error":
            lines.append(f"- {c}: {r['msg']}")
        elif c.startswith("integrity:"):
            lines.append(f"- {c}: {r['msg']}. Fix: {INTEGRITY_HINTS.get(c, '')}")
    if audit.get("traceback"):
        lines.append("Traceback (tail):\n" + audit["traceback"][-1500:])
    dev = audit.get("dev")
    if dev and dev["passed"] < dev["total"]:
        lines.append(f"Correctness: {dev['passed']}/{dev['total']} development test cases pass.")
        for axis in ("layout", "dtype", "dist", "shape"):
            vals = dev["pattern"].get(axis, {})
            if vals:
                lines.append(f"  pass rate by {axis}: " + ", ".join(f"{v}: {c}" for v, c in vals.items()))
        for e in dev["examples"][:4]:
            dims = "x".join(str(e["dims"][d]) for d in ("M", "N"))
            lines.append(f"- failing case: shape {dims}, dtype {e['dtype']}, values '{e['dist']}', layout "
                         f"'{e['layout']}', seed {e['seed']}: {e['why']}")
        lines.append(LAYOUT_NOTE)
    elif "correctness:acceptance" in codes:
        acc = audit.get("acceptance") or {}
        axes = _failing_axes(acc.get("pattern", {}))
        for axis, vals in (acc.get("targeted") or {}).items():  # targeted held-out cases that failed
            if axis not in axes and any(c.split("/")[0] != c.split("/")[1] for c in vals.values()):
                axes.append(axis)
        axes = axes or ["shape", "dist", "layout"]
        lines.append("Your kernel passes every development case but fails hidden acceptance cases, which use inputs "
                     "you have not seen. The failures depend on " + " and ".join(AXIS_WORDS[a] for a in axes) + ".")
        lines.append("Re-read the task's stated ranges and requirement 3. Do not special-case the shapes you have seen.")
    return "\n".join(lines)


def restart_messages(spec, torch_ver, triton_ver, failures, hint=""):
    """Fresh conversation after a stuck loop, with a short summary of what kept failing (dev evidence only)."""
    msgs = initial_prompt(spec, torch_ver, triton_ver, hint=hint)
    msgs[-1]["content"] += ("\n\nEarlier attempts at this task kept failing in the same way:\n" + "\n".join(failures[-3:]) +
                            "\nDo not repeat that design. Start from scratch with the simplest correct approach.")
    return msgs


def failure_summary(audit):
    """One line describing a failed attempt, from development evidence only."""
    codes = sorted({r["code"] for r in audit.get("reasons", [])})
    dev = audit.get("dev") or {}
    ex = (dev.get("examples") or [{}])[0].get("why", "") if dev else ""
    if not ex:
        ex = next((r["msg"] for r in audit.get("reasons", []) if not r["code"].startswith("correctness:acceptance")), "")
    score = f"{dev.get('passed')}/{dev.get('total')} dev cases" if dev else "did not run"
    return f"- {score}; {', '.join(codes)}; e.g. {ex[:200]}"


def repair_messages(history, audit):
    """history: the message list that produced the failed candidate, plus the assistant reply."""
    return history + [{"role": "user", "content": feedback(audit)}]

