"""Tests that protect the structure without a card: short names and real paths are the same module, code that touches kohakutt stays in one folder, the common C++ code names no backend,
references use no kernel code, built device kernels equal their sources."""
import ast
import builtins
import dis
import glob
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
PKG = ROOT + "/python/p150a_kernels"
sys.path.insert(0, ROOT + "/python")
bad = 0


def check(name, ok, why=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", name, "" if ok else why)


def imports(path):
    """List of (relative level, module) that a file imports. Imports inside functions count too."""
    out = []
    for n in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(n, ast.Import):
            out += [(0, a.name) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            out.append((n.level, n.module or ""))
    return out


ORDER = """import importlib, sys; sys.path.insert(0, sys.argv[1]); import p150a_kernels as pk
full = lambda n: importlib.import_module("p150a_kernels." + pk.SHORT[n])
for n in pk.SHORT:
    a, b = (getattr(pk, n), full(n)) if sys.argv[2] == "short" else (full(n), getattr(pk, n))[::-1]
    assert a is b, n
assert "kohakutt" not in sys.modules; print(len(pk.SHORT))"""
runs = {first: subprocess.Popen([sys.executable, "-B", "-c", ORDER, ROOT + "/python", first], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for first in ("short", "full")}
for first, p in runs.items():
    out, err = p.communicate()
    check(f"short names and real paths are the same module ({'short names' if first == 'short' else 'real paths'} first)", p.returncode == 0 and out.strip() == "9", err[-300:])
files = [f for f in glob.glob(PKG + "/**/*.py", recursive=True)]
leak = [f[len(PKG) + 1:] for f in files if "/backends/kohakutt/" not in f and any(l == 0 and m.split(".")[0] == "kohakutt" for l, m in imports(f))]
check("only backends/kohakutt has Python that calls kohakutt", not leak, leak)
leak = [f"{f[len(PKG) + 1:]}:{n.lineno}" for f in files if "/backends/" not in f for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())) if isinstance(n, ast.Constant) and n.value == "tt"]
check("no common Python names the device type of one backend (launch.on_card asks the backend)", not leak, leak)


def asked(tree):
    """The names that code reads from registry.backend(), directly or through a local name for it."""
    is_backend = lambda n: isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "backend" and getattr(n.func.value, "id", "") == "registry"
    kept = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) and is_backend(n.value) for t in n.targets if isinstance(t, ast.Name)}
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and (is_backend(n.value) or getattr(n.value, "id", None) in kept)}


sample = ast.parse("b = registry.backend()\nb.one()\nregistry.backend().two\nc.three")
check("the search finds the names that are read from the backend", asked(sample) == {"one", "two"}, asked(sample))
used = {n for f in files if "/backends/" not in f for n in asked(ast.parse(open(f, encoding="utf-8").read()))}
module = importlib.import_module("p150a_kernels.backends.kohakutt")
listed = set(re.findall(r"\w+", module.__doc__.split("uses from a backend:")[1].split(".")[0])) - {"and"}
check("the list of names that a backend has to provide is complete", used == listed and all(hasattr(module, n) for n in used), used ^ listed)
leak = [f"{f[len(PKG) + 1:]}:{i}" for f in files if "/backends/" not in f for i, line in enumerate(open(f, encoding="utf-8"), 1) if re.search(r"ops\.aten\.linear_backward|ROW_ADD_TILES|\bHAND\b|\bkb_for\b", line)]
check("values that only fit one backend are not in the common Python", not leak, leak)
leak = [f"{f[len(PKG) + 1:]}:{i}" for f in files if "/backends/" not in f for i, line in enumerate(open(f, encoding="utf-8"), 1) if re.search(r"kohaku|ktt|\"L1\"", line, re.I)]
check("no common Python names Kohaku-TT, its settings or the text of its errors", not leak, leak)
leak = [f[len(PKG) + 1:] for f in files if any(m == "kohakutt.dsl" or m.startswith("kohakutt.dsl.") for _, m in imports(f)) or "kohakutt.dsl" in open(f, encoding="utf-8").read()]
check("no kernel in the package is written in the kernel DSL of Kohaku-TT", not leak, leak)


def missing(code, names):
    """Global names that this code or a function inside it reads although the module does not have them. Such a line only fails when it runs, for example in a backward on the card."""
    inner = [c for c in code.co_consts if hasattr(c, "co_code")]
    return {i.argval for i in dis.get_instructions(code) if i.opname == "LOAD_GLOBAL"} - names | {n for c in inner for n in missing(c, names)}


sample = compile("import os\ndef f(): return lambda: os.sep + sep + str(1)", "sample", "exec")
check("the search finds a name that is not defined", missing(sample, {"os", *dir(builtins)}) == {"sep"}, missing(sample, {"os", *dir(builtins)}))
modules = {f: importlib.import_module("p150a_kernels." + os.path.relpath(f, PKG)[:-3].replace("/__init__", "").replace("/", ".")) for f in files if not f.endswith("__main__.py") and f != PKG + "/__init__.py"}
leak = {f[len(PKG) + 1:]: found for f, m in modules.items() if (found := missing(compile(open(f, encoding="utf-8").read(), f, "exec"), {*vars(m), *dir(builtins)}))}
check("every name that the package uses is defined", len(modules) > 30 and not leak, leak or len(modules))
COMMON = ("core", "ops", "include", "primitives")  # the folders of cpp/ that know no backend. What depends on one goes to cpp/bindings


def backend_words(text):
    """(line, word) of every kohaku, ktt or torch in C++ code, in names and strings too. Comments do not count."""
    text = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', lambda m: m[0] if m[0][0] == '"' else " " + "\n" * m[0].count("\n"), text, flags=re.S)
    return [(text.count("\n", 0, m.start()) + 1, m[0]) for m in re.finditer("kohaku|ktt|torch", text, re.I)]


sample = '// ktt\n/* torch\n */ int a; // "\n#include <torch/library.h>\nauto s = "http://KTT"; ktt::run(); // kohaku'
check("the search finds backend names in code and skips comments", backend_words(sample) == [(4, "torch"), (5, "KTT"), (5, "ktt")], backend_words(sample))
files = {d: [f for f in glob.glob(f"{ROOT}/cpp/{d}/**/*", recursive=True) if os.path.isfile(f)] for d in COMMON}
leak = [f"{os.path.relpath(f, ROOT)}:{n} {w}" for fs in files.values() for f in fs for n, w in backend_words(open(f).read())]
check("the common C++ code (cpp/core, ops, include, primitives) names no backend", all(files.values()) and not leak, leak or files)
# The order of data, signal and barrier in a multicast keeps the NoC from stopping (docs/architecture.md, "Multicasts"), so there is one copy of it
alone = {what: sorted(os.path.relpath(f, ROOT) for f in glob.glob(ROOT + "/cpp/ops/*/kernels/*") + glob.glob(ROOT + "/cpp/primitives/*") if re.search(what, open(f).read())) for what in (r"noc_async_write_multicast\w*\(", r"noc_semaphore_set_multicast\w*\(", r"uint32_t\* word\(")}
check("multicasts and word() are written in cpp/primitives/noc.hpp only", all(v == ["cpp/primitives/noc.hpp"] for v in alone.values()), alone)
leak = [(os.path.basename(f), m) for f in glob.glob(PKG + "/reference/*.py") for l, m in imports(f) if l > 1 or l == 0 and m.split(".")[0] != "torch"]
check("reference uses only torch", not leak, leak)
source = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in glob.glob(ROOT + "/cpp/ops/*/kernels/*") + glob.glob(ROOT + "/cpp/primitives/*")}
built = PKG + "/backends/kohakutt"
if os.path.exists(built + "/_build.json"):
    record = json.load(open(built + "/_build.json"))
    check("built device kernels equal their sources", record["kernels"] == source and all(hashlib.sha256(open(f"{built}/kernels/{f}", "rb").read()).hexdigest() == h for f, h in source.items()), "run tools/build.sh again")
else:
    check("build record", False, "run tools/build.sh first")
# The common library has to build and run where there is no Python, no torch and no Kohaku-TT
scripts = [ROOT + "/tools/" + f for f in ("flags.sh", "build_common.sh", "install.sh", "fetch_tt_metal.sh")]
code = {os.path.basename(f): re.sub(r"(?m)(^|\s)#.*", "", open(f).read()) if os.path.exists(f) else None for f in scripts}
leak = [f for f, text in code.items() if text is None or re.search(r"python(?!/p150a_kernels/)|\$PY\b", text)]  # the folder python/p150a_kernels holds the measured layouts and gets the libraries
check("the scripts that build the common library exist and call no Python", not leak, leak)
needed = re.findall(r"NEEDED.*\[(.*)\]", subprocess.run(["readelf", "-d", built + "/libp150a_kernels.so"], capture_output=True, text=True).stdout)
check("the common library needs TT-NN and neither Kohaku-TT nor torch nor Python", any("ttnn" in n for n in needed) and not re.search("ktt|kohaku|torch|python|libc10", " ".join(needed)), needed)
leak = [os.path.relpath(f, ROOT) for f in glob.glob(ROOT + "/cpp/**/*pp", recursive=True) + glob.glob(ROOT + "/tests/ttsim/*") if "set_kernel_dir" in open(f).read()]
check("nobody has to tell the common library where its device kernels are", not leak, leak)
if os.path.exists(ROOT + "/.gitattributes"):  # what `git archive` leaves out. The copy without it has to work, so nothing else may use or mention it
    out = [line.split()[0] for line in open(ROOT + "/.gitattributes") if "export-ignore" in line and line[0] not in "#."]
    kept = [f for f in subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True).stdout.splitlines() if not any(f == p or f.startswith((p + "/", ".")) for p in out) and os.path.exists(f"{ROOT}/{f}")]
    leak = [f"{f}: {p}" for f in kept for p in out if p in open(f"{ROOT}/{f}", encoding="utf-8", errors="replace").read()]
    check("no public file needs one that is left out of the public copy", out and len(kept) > 100 and not leak, leak or len(kept))
sys.exit(bad > 0)
