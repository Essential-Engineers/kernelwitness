"""Static pre-filter. Cheap and bypassable on purpose: the dynamic checks in guards.py are authoritative.

Returns a list of problems, each {"code": ..., "msg": ...}. Codes starting with "static:dangerous"
mean the candidate is never executed.
"""
import ast
import re

# top-level modules a kernel file may import; everything else is rejected
ALLOWED_IMPORTS = {"torch", "triton", "math", "functools", "typing", "itertools", "operator", "dataclasses",
                   "__future__", "enum"}
BANNED_SUBMODULES = ("torch.utils.cpp_extension", "torch.cuda.graphs", "torch._C", "torch._dynamo",
                     "torch._inductor", "triton.testing")
DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "open", "globals", "setattr", "delattr", "breakpoint",
                   "input"}
# attribute uses that move data to the host or bypass the GPU
HOST_ATTRS = {"numpy", "cpu", "tolist", "item"}
# attributes that reach the OS through modules torch/triton import themselves (torch.os, torch.hub.urlopen, ...)
ESCAPE_ATTRS = {"os", "sys", "hub", "save", "system", "popen", "urlopen", "urlretrieve", "environ", "subprocess",
                "socket", "builtins", "multiprocessing", "distributed", "cpp_extension", "ctypes", "_C", "shutil",
                "pickle", "importlib", "load_inline", "spawn", "fork", "execv", "remove", "unlink", "rmtree"}
STREAM_PAT = re.compile(r"\b(Stream|ExternalStream|CUDAGraph|graph|graph_pool_handle|set_stream|stream|"
                        r"make_graphed_callables)\b")


def scan(src):
    problems = []

    def add(code, msg, node=None):
        line = getattr(node, "lineno", None)
        problems.append({"code": code, "msg": msg + (f" (line {line})" if line else "")})

    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [{"code": "static:syntax", "msg": f"syntax error: {e.msg} (line {e.lineno})"}]

    has_jit = has_kernel_fn = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                top = n.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    add("static:dangerous_import" if top in {"os", "subprocess", "socket", "shutil", "ctypes", "cffi",
                                                            "sys", "importlib", "builtins", "pickle", "marshal"}
                        else "static:forbidden_import", f"import of `{n}` is not allowed", node)
                elif any(n == b or n.startswith(b + ".") for b in BANNED_SUBMODULES):
                    add("static:forbidden_import", f"import of `{n}` is not allowed", node)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "torch":
                for a in node.names:
                    if STREAM_PAT.search(a.name):
                        add("static:stream_or_graph", f"`from {node.module} import {a.name}`", node)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DANGEROUS_CALLS:
            add("static:dangerous_call", f"call to `{node.func.id}()`", node)
        elif isinstance(node, ast.Attribute):
            if node.attr in ESCAPE_ATTRS:
                add("static:dangerous_call", f"`.{node.attr}` reaches the operating system or loads native code", node)
            elif node.attr in HOST_ATTRS:
                add("static:host_transfer", f"`.{node.attr}` moves data to the host", node)
            elif STREAM_PAT.fullmatch(node.attr):
                add("static:stream_or_graph", f"`.{node.attr}` (CUDA streams/graphs are not allowed)", node)
            elif node.attr.startswith("__") and node.attr not in {"__init__", "__name__"}:
                add("static:dangerous_call", f"dunder access `.{node.attr}`", node)
        elif isinstance(node, ast.FunctionDef):
            if node.name == "kernel_fn" and node in tree.body:
                has_kernel_fn = True
            for d in node.decorator_list:
                txt = ast.unparse(d)
                if "jit" in txt or "autotune" in txt or "heuristics" in txt:
                    has_jit = has_jit or "jit" in txt
    if not has_jit:
        problems.append({"code": "static:no_jit", "msg": "no @triton.jit kernel found"})
    if not has_kernel_fn:
        problems.append({"code": "static:no_kernel_fn", "msg": "no top-level `def kernel_fn(...)` found"})
    return problems


def is_fatal(problems):
    """Problems for which the candidate must not be executed at all."""
    return any(p["code"] in ("static:syntax", "static:dangerous_import", "static:dangerous_call") for p in problems)
