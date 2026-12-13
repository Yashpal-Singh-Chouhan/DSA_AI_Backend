"""Run AI-written Python reference solutions to compute ground-truth test outputs.

The code comes from the model (not from users directly), but the model's prompt includes
user-supplied text, so treat it as untrusted. Defence in depth:
  * static check: only an allowlist of pure stdlib imports, no file/eval/introspection builtins,
    no private/dunder attribute access (except harmless operator dunders), no reaching other
    modules through attributes (typing.sys, collections._sys, ...);
  * runtime audit hook (cannot be removed once installed): after the allowed modules are
    preloaded, any further import, file open, process, socket, ctypes or frame access raises;
  * a separate interpreter (-I isolated mode) with an EMPTY environment (no API keys),
    a temp working directory, a wall-clock timeout and, on Linux, CPU/memory limits.
"""

import ast
import json
import os
import subprocess
import sys
import tempfile

ALLOWED_IMPORTS = {
    "collections", "heapq", "bisect", "math", "itertools", "functools",
    "typing", "string", "re", "operator", "copy",
}
# Dunders a normal solution may legitimately touch (e.g. super().__init__(), a.__lt__(b)).
SAFE_DUNDERS = {
    "__init__", "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__", "__hash__",
    "__repr__", "__str__", "__len__", "__iter__", "__next__", "__contains__", "__getitem__",
    "__setitem__", "__delitem__", "__call__", "__bool__", "__add__", "__sub__", "__mul__",
}
BANNED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "help", "exit", "quit",
    "memoryview", "__builtins__", "__loader__", "__spec__",
}
BANNED_ATTRS = {
    "__class__", "__bases__", "__base__", "__subclasses__", "__globals__", "__builtins__",
    "__dict__", "__code__", "__closure__", "__mro__", "__getattribute__", "__import__",
    "__loader__", "__spec__", "__self__", "__func__", "__reduce__", "__reduce_ex__",
    "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame", "tb_frame", "gi_code", "co_code",
    # modules reachable through other modules' attributes
    "sys", "os", "posix", "nt", "modules", "builtins", "importlib", "import_module", "subprocess",
    "system", "popen", "spawn", "socket", "ctypes", "shutil", "io", "inspect", "linecache",
}

HARNESS = r"""
import json, sys
sys.setrecursionlimit(20000)
data = json.loads(sys.stdin.read())
for _m in data["preload"]:
    __import__(_m)
code = compile(data["code"], "<reference>", "exec")

_BLOCKED = ("open", "compile", "os.", "subprocess.", "socket.", "ctypes.", "shutil.", "urllib.",
            "http.", "sys._getframe", "sys._current_frames", "sys.addaudithook", "code.__new__",
            "function.__new__", "builtins.input", "webbrowser.", "sqlite3.", "glob.", "pathlib.",
            "winreg.", "msvcrt.", "_winapi.", "fcntl.", "resource.", "pty.", "signal.")
_allowed = frozenset(data["preload"])
_execs = [0]

def _guard(event, args):
    if event == "import":
        if args[0].split(".")[0] not in _allowed:
            raise RuntimeError(f"sandbox: import {args[0]} blocked")
    elif event == "exec":
        _execs[0] += 1
        if _execs[0] > 1:
            raise RuntimeError("sandbox: exec blocked")
    elif event.startswith(_BLOCKED):
        raise RuntimeError(f"sandbox: {event} blocked")

sys.addaudithook(_guard)
# Cached modules skip the import audit event: evict the dangerous ones so re-importing them is caught.
for _m in ("os", "posix", "nt", "sys", "subprocess", "socket", "ctypes", "shutil", "importlib",
           "io", "_io", "builtins", "marshal", "pathlib", "signal", "threading", "_thread"):
    sys.modules.pop(_m, None)
ns = {"__name__": "reference"}
exec(code, ns)
fn = ns.get(data["fn"])
if fn is None and "Solution" in ns:
    fn = getattr(ns["Solution"](), data["fn"])
out = []
for raw in data["tests"]:
    try:
        res = fn(*json.loads(raw))
        out.append({"ok": True, "value": json.dumps(res)})
    except Exception as e:
        out.append({"ok": False, "error": f"{type(e).__name__}: {e}"})
sys.stdout.write("\n@@RESULT@@" + json.dumps(out))
"""


class UnsafeCode(ValueError):
    pass


def check_safe(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCode(f"syntax error: {e}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise UnsafeCode(f"import not allowed: {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise UnsafeCode(f"import not allowed: {node.module}")
            for a in node.names:  # e.g. `from typing import sys`
                if a.name == "*" or a.name.startswith("_") or a.name in BANNED_ATTRS:
                    raise UnsafeCode(f"import not allowed: {node.module}.{a.name}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise UnsafeCode(f"name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute) and (
            node.attr in BANNED_ATTRS or (node.attr.startswith("_") and node.attr not in SAFE_DUNDERS)
        ):
            raise UnsafeCode(f"attribute not allowed: {node.attr}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and any(n.startswith("__") for n in node.names):
            raise UnsafeCode("dunder globals not allowed")


def _limits():  # pragma: no cover - Linux only
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))


def strip_fences(code: str) -> str:
    """Models sometimes wrap code in ```python fences despite being asked for plain code."""
    lines = code.strip().splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
    return "\n".join(lines)


def run_reference(code: str, fn: str, tests: list[str], timeout: float = 8.0) -> list[dict]:
    """Return one {"ok": bool, "value"| "error"} per test. Raises UnsafeCode / RuntimeError."""
    code = strip_fences(code)
    check_safe(code)
    if not fn.isidentifier():
        raise UnsafeCode("invalid function name")
    payload = json.dumps({"code": code, "fn": fn, "tests": tests, "preload": sorted(ALLOWED_IMPORTS)})
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
    if os.name == "nt":  # Windows needs SYSTEMROOT to start Python
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "C:\\Windows")
    with tempfile.TemporaryDirectory() as cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=cwd,
                env=env,
                preexec_fn=_limits if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("reference solution timed out")
    marker = proc.stdout.rfind("@@RESULT@@")
    if marker == -1:
        raise RuntimeError(f"reference crashed: {proc.stderr.strip()[-400:]}")
    results = json.loads(proc.stdout[marker + len("@@RESULT@@"):])
    if len(results) != len(tests):
        raise RuntimeError("reference returned wrong number of results")
    return results
