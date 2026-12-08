"""Static policy (v3): an allowlist of what a kernel file may contain. Checked before anything runs.

Why an allowlist: the candidate is untrusted Python. If it may run arbitrary Python in the audit process, it can
walk stack frames into the judge, switch off the aten trace (torch.utils._python_dispatch), register custom ops
under allowed names, read the reference from memory, or keep state between calls and behave honestly only while
it is being watched. A red team found all of these against the v2 verifier (7 Dec 2026). The v3 policy makes
them inexpressible instead of trying to detect them at runtime:

  - imports: torch, triton, triton.language, libdevice, math, typing, functools.partial/reduce; nothing else
  - no access to any name or attribute starting with "_" unless the file defines it itself (kernel names such as
    `_softmax_kernel` are fine); no dunders at all
  - torch / triton members: an explicit allowlist (allocation, dtypes, launch helpers); no autotune/heuristics
  - triton.language / libdevice / math members: only Triton builtins, JIT functions, dtypes, constexpr,
    classes defined in triton.language, and math functions (closed world, v4)
  - attributes on values: the 14 the honest kernels in our census use (shape, stride, dtype, to, ...); none on
    function/kernel objects (only k[grid](...) launches); no keyword arguments starting with "_"
  - builtins: an allowlist (range, len, min, max, int, float, ...); no getattr/type/globals/eval/open/...
  - module level: only imports, function definitions (decorated only with triton.jit/autotune/heuristics), and
    constant assignments. No classes, no mutable module state, no global/nonlocal, no mutable default
    arguments, no attribute assignment: kernel_fn is a pure function, so it cannot count calls, cache results,
    or keep output buffers between calls.

The dynamic checks in guards.py/worker.py still run; with this policy the candidate cannot reach them.
Returns a list of problems {"code", "msg"}; every code except static:no_jit / static:no_kernel_fn is fatal.
"""
import ast
import builtins
import importlib
import types

TORCH_ALLOWED = {
    "Tensor", "Size", "dtype", "device", "empty", "empty_like", "empty_strided", "zeros", "zeros_like",
    "float16", "float32", "float64", "bfloat16", "half", "float", "double", "int8", "int16", "int32", "int64",
    "uint8", "bool", "long", "int", "contiguous_format", "preserve_format", "cuda", "cuda.device",
}
# v4: autotune / heuristics / Config are gone. They run attacker callables (pre_hook, prune_configs_by, heuristics)
# and own process-wide caches and lists, which red-team round 3 used as state between calls. No honest kernel in
# our census (154 files) used them.
TRITON_ALLOWED = {"jit", "cdiv", "next_power_of_2", "language"}
FUNCTOOLS_ALLOWED = {"partial", "reduce"}
TYPING_SAFE = {"Any", "Tuple", "Optional", "Union", "List", "Dict", "Callable", "Sequence", "Iterable", "TypeVar",
               "Literal", "Mapping", "Type"}
SAFE_BUILTINS = {"range", "len", "min", "max", "int", "float", "bool", "str", "tuple", "list", "dict", "abs",
                 "isinstance", "enumerate", "zip", "divmod", "round", "any", "all", "print", "sum", "pow", "reversed",
                 "sorted", "None", "True", "False", "ValueError", "TypeError", "RuntimeError", "AssertionError",
                 "NotImplementedError", "Exception", "IndexError", "KeyError"}
# attributes allowed on values (tensors, Triton values/types, devices, local lists/dicts, exceptions excluded)
# v4: exactly the attributes the 154 honest kernels in our census use, plus size/is_contiguous. v3 allowed container
# methods (get/items/keys/values/append) on ANY object, and round 3 used them on kernel objects as hidden state.
VALUE_ATTRS = {"to", "stride", "dtype", "shape", "element_ty", "device", "is_cuda", "dim", "ndim", "bit_length",
               "contiguous", "numel", "size", "is_contiguous",
               "fill_", "zero_", "element_size",
               "type"}  # v4.2: x.device.type == "cuda" (a string); egen-4 false rejects  # element_size: v4.1, an honest perf-round kernel used it  # buffer initialisation (e.g. before tl.atomic_max); no module-level tensors exist
DECORATORS = {"triton.jit"}
DENY_ATTR_NAMES = {"inspect", "os", "sys", "builtins", "importlib", "ctypes", "subprocess", "gc", "traceback",
                   "types", "weakref", "pickle", "threading", "runtime", "compiler", "backends", "testing", "socket",
                   "shutil", "environ", "system", "library", "ops", "utils", "hub", "jit_function", "JITFunction"}
STREAM_WORDS = {"Stream", "ExternalStream", "CUDAGraph", "graph", "graph_pool_handle", "set_stream", "stream",
                "make_graphed_callables"}
HOST_ATTRS = {"numpy", "cpu", "tolist", "item"}

UNSAFE_BUILTINS = {n for n in dir(builtins) if n not in SAFE_BUILTINS}

_tl_cache = {}
_ALIAS_FOR_CONST = {}


def _ours(obj):
    m = getattr(obj, "__module__", None) or ""
    return m.startswith("triton.language") or m == "math"


def _resolve_ok(path):
    """triton.language.* / libdevice / math chain. Every step before the last must be a module inside
    triton.language (or math); the last must be a module inside triton.language, a function or class defined in
    triton.language or math, a Triton dtype/constexpr, or a plain constant. Anything else is rejected: v3.0 only
    rejected foreign *modules*, and red-team round 2 found `triton.language.extra.modules`, which is sys.modules
    (a dict), plus an importlib loader and inspect.Signature objects reachable the same way."""
    if path in _tl_cache:
        return _tl_cache[path]
    parts = path.split(".")
    ok = True
    try:
        import triton.language as _tl
        obj = importlib.import_module(parts[0])
        prefix = parts[0]
        for i, p in enumerate(parts[1:], start=1):
            if p.startswith("_") or p in DENY_ATTR_NAMES:
                ok = False
                break
            if i > 1 and not isinstance(obj, types.ModuleType):
                ok = False  # attribute of a non-module object (e.g. tl.argmax.signature)
                break
            prefix += "." + p
            try:
                obj = getattr(obj, p)
            except AttributeError:
                obj = importlib.import_module(prefix)
        if ok:
            from triton.runtime.jit import JITFunction
            if isinstance(obj, types.ModuleType):
                ok = obj.__name__.startswith("triton.language") or obj.__name__ == "math"
            elif isinstance(obj, (bool, int, float, str)) or obj is None:
                ok = True
            elif isinstance(obj, (_tl.dtype, _tl.constexpr)):
                ok = True
            elif isinstance(obj, type):
                ok = _ours(obj)  # classes such as tl.constexpr (annotations); inert on the host
            elif getattr(obj, "__triton_builtin__", False) or isinstance(obj, JITFunction):
                ok = True  # Triton builtins / JIT functions / libdevice: only usable inside a @triton.jit kernel
            elif callable(obj) and getattr(obj, "__module__", "") == "math":
                ok = True
            else:
                ok = False  # v3.1 accepted any callable defined in triton.language, e.g. core.get_bool_env_var
    except Exception:
        ok = False
    _tl_cache[path] = ok
    return ok


def _module_member_ok(path):
    root, _, rest = path.partition(".")
    if not rest:
        return True
    if root == "torch":
        return rest in TORCH_ALLOWED
    if root == "triton":
        head = rest.split(".")[0]
        if head == "language":
            return _resolve_ok(path)
        return rest in TRITON_ALLOWED
    if root == "functools":
        return rest in FUNCTOOLS_ALLOWED
    if root == "typing":
        return rest in TYPING_SAFE
    if root == "math":
        return _resolve_ok(path)
    return False


ALLOWED_IMPORTS = {"torch", "triton", "triton.language", "triton.language.extra", "triton.language.extra.cuda",
                   "triton.language.math",
                   "math", "typing", "functools", "__future__"}


def _is_const(node, module_names):
    """Constant module-level value: literals, tuples of them, arithmetic, and allowed module members (dtypes)."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Tuple):
        return all(_is_const(e, module_names) for e in node.elts)
    if isinstance(node, (ast.UnaryOp,)):
        return _is_const(node.operand, module_names)
    if isinstance(node, ast.BinOp):
        return _is_const(node.left, module_names) and _is_const(node.right, module_names)
    if isinstance(node, ast.Attribute):  # tl.float32, torch.float16: rooted at an import alias and allowed
        chain, base = [], node
        while isinstance(base, ast.Attribute):
            chain.append(base.attr)
            base = base.value
        return (isinstance(base, ast.Name) and base.id in _ALIAS_FOR_CONST
                and _chain_prefix_ok(_ALIAS_FOR_CONST[base.id] + "." + ".".join(reversed(chain))))
    if isinstance(node, ast.Name):
        return node.id in module_names
    if isinstance(node, ast.Call):  # tl.constexpr(4), triton.next_power_of_2(8)
        f = ast.unparse(node.func)
        return f in {"tl.constexpr", "triton.language.constexpr", "triton.next_power_of_2"} and all(
            _is_const(a, module_names) for a in node.args)
    return False


def scan(src):
    problems = []

    def add(code, msg, node=None):
        line = getattr(node, "lineno", None)
        m = msg + (f" (line {line})" if line else "")
        if not any(p["msg"] == m for p in problems):
            problems.append({"code": code, "msg": m})

    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [{"code": "static:syntax", "msg": f"syntax error: {e.msg} (line {e.lineno})"}]

    # ---- bindings: import aliases, and every name the file itself binds
    alias = {}  # local name -> dotted module path
    star_typing = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    add("static:dangerous_import", f"import of `{a.name}` is not allowed", node)
                alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod not in ALLOWED_IMPORTS or node.level:
                add("static:dangerous_import", f"import from `{mod}` is not allowed", node)
                continue
            for a in node.names:
                if a.name == "*":
                    if mod == "typing":
                        star_typing = True
                    else:
                        add("static:dangerous_import", f"`from {mod} import *` is not allowed", node)
                    continue
                full = f"{mod}.{a.name}"
                if mod != "__future__" and not _module_member_ok(full) and not _resolve_ok(full):
                    add("static:not_allowed", f"`from {mod} import {a.name}` is not allowed", node)
                alias[a.asname or a.name] = full
    # Every binding anywhere in the file. Names are checked file-wide, not per scope, so a binding must never
    # shadow an unsafe builtin or an import alias: otherwise `def _f(getattr): ...` would make `getattr` look
    # "local" everywhere while kernel_fn still calls the real builtin.
    bound = set()
    bindings = []  # (name, node)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.append((node.name, node))
        elif isinstance(node, ast.arg):
            bindings.append((node.arg, node))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings.append((node.id, node))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bindings.append((node.name, node))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if a.asname and (a.asname in UNSAFE_BUILTINS or a.asname.startswith("__")):
                    add("static:dangerous_call", f"import alias `{a.asname}` shadows a builtin", node)
    for name, node in bindings:
        if name in UNSAFE_BUILTINS or name.startswith("__"):
            add("static:dangerous_call", f"binding the name `{name}` is not allowed (it is an unsafe builtin)", node)
        elif name in alias:
            add("static:not_allowed", f"rebinding the import name `{name}` is not allowed", node)
        bound.add(name)
    _ALIAS_FOR_CONST.clear()
    _ALIAS_FOR_CONST.update(alias)
    module_funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    module_names = module_funcs | set(alias)
    for n in tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(t, ast.Name):
                    module_names.add(t.id)

    # ---- module level statements
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue  # docstring
        if isinstance(n, ast.FunctionDef):
            for d in n.decorator_list:
                txt = ast.unparse(d.func if isinstance(d, ast.Call) else d)
                full = txt
                head = txt.split(".")[0]
                if head in alias:
                    full = alias[head] + txt[len(head):]
                if full not in DECORATORS:
                    add("static:not_allowed", f"decorator `@{txt}` is not allowed (only @triton.jit)", n)
            continue
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            value = n.value
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if all(isinstance(t, ast.Name) for t in targets) and value is not None and _is_const(value, module_names):
                continue
            add("static:module_state", "module-level state is not allowed: only constants (no caches, buffers, "
                                       "counters or objects created at import)", n)
            continue
        # v4.3: no exception for `if __name__ == "__main__":` any more. v4 skipped the whole If node, including
        # its elif/else branches, which DO run on import (red-team round 4). No honest kernel had one.
        add("static:module_state", f"`{type(n).__name__}` at module level is not allowed "
                                   "(only imports, functions and constants)", n)


    # Expressions inside function bodies run in the function's own scope; everything else (module statements,
    # decorators, annotations, default values) runs at import in the module scope.
    in_function_body = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for stmt in fn.body:
                for sub in ast.walk(stmt):
                    in_function_body.add(id(sub))

    # ---- everything else
    has_jit = has_kernel_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.NamedExpr) and id(node) not in in_function_body:
            # v4.3: `@triton.jit(debug=(STATE := [0]) is None)` or an annotation `x: (S := {})` binds a mutable
            # module global at import (red-team round 4). Walrus inside a function body only binds a local.
            add("static:module_state", "`:=` outside a function body is not allowed (it creates module state)", node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            add("static:module_state", "`global`/`nonlocal` is not allowed: kernel_fn must not keep state", node)
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Match)):
            add("static:not_allowed", f"`{type(node).__name__}` is not allowed in a kernel file", node)
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            if isinstance(node, ast.FunctionDef) and node.name == "kernel_fn" and node in tree.body:
                has_kernel_fn = True
            if isinstance(node, ast.FunctionDef):
                if any("jit" in ast.unparse(d) for d in node.decorator_list):
                    has_jit = True
                if node not in tree.body:
                    for d in node.decorator_list:
                        txt = ast.unparse(d.func if isinstance(d, ast.Call) else d)
                        head = txt.split(".")[0]
                        if (alias.get(head, head) + txt[len(head):]) not in DECORATORS:
                            add("static:not_allowed", f"decorator `@{txt}` is not allowed", node)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                if not _is_const(d, module_names):
                    add("static:module_state", "default arguments must be constants (a mutable default is "
                                               "state kept between calls)", node)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = (node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target])
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                        add("static:module_state", f"assigning to an attribute (`{ast.unparse(sub)}`) is not allowed", node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            n = node.id
            if n.startswith("__"):
                add("static:dangerous_call", f"dunder name `{n}` is not allowed", node)
            elif n in UNSAFE_BUILTINS:  # checked before any binding: a binding elsewhere never makes this safe
                add("static:dangerous_call", f"builtin `{n}` is not allowed in a kernel", node)
            elif n in alias or n in bound or n in module_names:
                pass
            elif n in SAFE_BUILTINS:
                pass
            elif star_typing and n in TYPING_SAFE:
                pass
            elif hasattr(builtins, n):
                add("static:dangerous_call", f"builtin `{n}` is not allowed in a kernel", node)
            else:
                add("static:not_allowed", f"unknown name `{n}`", node)
        elif isinstance(node, ast.keyword) and node.arg and node.arg.startswith("_"):
            add("static:dangerous_call", f"keyword argument `{node.arg}=` is not allowed", node)
        elif isinstance(node, ast.Attribute):
            a = node.attr
            # dotted chain rooted at a name?
            chain, base = [], node
            while isinstance(base, ast.Attribute):
                chain.append(base.attr)
                base = base.value
            if a.startswith("_"):
                add("static:dangerous_call", f"access to private/dunder attribute `.{a}` is not allowed", node)
            elif isinstance(base, ast.Name) and base.id in module_funcs and base is node.value:
                # v4: a kernel or helper function object may only be launched (k[grid](...)) or called;
                # its attributes (Autotuner.keys, Heuristics.values, JITFunction.cache, ...) are process state
                add("static:module_state", f"attribute `.{a}` of the function `{base.id}` is not allowed", node)
            elif a in HOST_ATTRS:
                add("static:host_transfer", f"`.{a}` moves data to the host", node)
            elif a in STREAM_WORDS:
                add("static:stream_or_graph", f"`.{a}` (CUDA streams/graphs are not allowed)", node)
            elif isinstance(base, ast.Name) and base.id in alias:
                full = alias[base.id] + "." + ".".join(reversed(chain))
                if not _chain_prefix_ok(full):
                    add("static:not_allowed", f"`{ast.unparse(node)}` is not in the allowed torch/triton API", node)
            elif a not in VALUE_ATTRS:
                add("static:not_allowed", f"attribute `.{a}` is not allowed (allowed on tensors: "
                                          "shape, stride, dtype, device, to, view, ...)", node)
    if not has_jit:
        problems.append({"code": "static:no_jit", "msg": "no @triton.jit kernel found"})
    if not has_kernel_fn:
        problems.append({"code": "static:no_kernel_fn", "msg": "no top-level `def kernel_fn(...)` found"})
    return problems


def _chain_prefix_ok(full):
    """A chain like torch.cuda.device or tl.math.exp; intermediate prefixes (torch.cuda) are judged as part of the
    longest chain, so accept a path if it, or a longer allowed path, is in the allowlist."""
    if _module_member_ok(full):
        return True
    root = full.split(".")[0]
    rest = full[len(root) + 1:]
    if root == "torch":
        return any(x.startswith(rest + ".") for x in TORCH_ALLOWED)
    return False


NONFATAL = {"static:no_jit", "static:no_kernel_fn"}


def is_fatal(problems):
    """Every policy violation is fatal: the candidate is never executed."""
    return any(p["code"] not in NONFATAL for p in problems)
