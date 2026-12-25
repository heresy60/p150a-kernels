"""Tests the verdicts of feature 27 and the combination table of feature 28 without a card: does each injected defect get the right verdict?"""
import copy
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../python"))
from p150a_kernels.benchmarking import matrix as mx
from p150a_kernels.precision import regression as rg

bad, count = [], 0


def ok(name, good, note=""):
    global count
    count += 1
    if not good:
        bad.append(name)
        print("DIFF", name, note)


bits = lambda s, dtype="torch.float32", shape=(4, 8): [dtype, list(shape), s]
context = {"grid": [11, 10], "dispatch": "plain", "backend": "kohakutt", "device": "p150a", "protect": ["part.a."], "execution": "eager"}
A = {"context": dict(context), "cases": {f"step {s} parameter {i}": {"out": [bits(f"{s}{i}{k}") for k in ("value", "grad")], "error": {"dW": 1e-3}} for s in (1, 8) for i in range(3)},
     "routes": {"used": [["3", "768->768", 40]], "fallback": [["3", "768->768", "protected", 2]]}}
B = copy.deepcopy(A)
B["routes"]["used"] += [["21", "768->768", 40]]
B["routes"]["fallback"] += [["21", "768->768", "protected", 2]]
spec = {"name": "21", "scope": "model", "workload": {"task": "lokr", "steps": 8}, "context": context, "a": {"features": ["3"]}, "b": {"features": ["3", "21"]},
        "required": [["21", "768->768", 40]], "allowed_fallback": ["protected"], "may_change": [], "criteria": {"out": "bits"}}


def changed(record, f):
    r = copy.deepcopy(record)
    f(r)
    return r


def route(kind, rows):
    return lambda r: r["routes"].__setitem__(kind, rows)


first = "step 1 parameter 0"
cases = {
    "same record": (B, "PASS"),
    "one bit": (changed(B, lambda r: r["cases"][first]["out"].__setitem__(1, bits("wrong"))), "FAIL"),
    "dtype": (changed(B, lambda r: r["cases"][first]["out"].__setitem__(0, bits("10value", "torch.bfloat16"))), "FAIL"),
    "shape": (changed(B, lambda r: r["cases"][first]["out"].__setitem__(0, bits("10value", shape=(8, 4)))), "FAIL"),
    "one gradient missing": (changed(B, lambda r: r["cases"][first]["out"].pop()), "FAIL"),
    "one case missing": (changed(B, lambda r: r["cases"].pop(first)), "FAIL"),
    "left out of a few backward passes": (changed(B, route("used", [["3", "768->768", 40], ["21", "768->768", 39]])), "FAIL"),
    "never ran": (changed(B, route("used", [["3", "768->768", 40]])), "NO_COVERAGE"),
    "same values but silently the stock version": (changed(B, lambda r: (route("used", [["3", "768->768", 40], ["21", "768->768", 38]])(r), r["routes"]["fallback"].append(["21", "768->768", "not enough L1", 2]))), "FAIL"),
    "ran in another layer instead": (changed(B, route("used", [["3", "768->768", 40], ["21", "768->768", 38], ["21", "768->192", 2]])), "FAIL"),
    "path of another feature changed": (changed(B, route("used", [["3", "768->768", 39], ["21", "768->768", 40]])), "FAIL"),
    "protection setting changed": (changed(B, lambda r: r["context"].__setitem__("protect", [])), "FAIL"),
    "another grid": (changed(B, lambda r: r["context"].__setitem__("grid", [12, 10])), "INCONCLUSIVE"),
    "no record": (None, "INCONCLUSIVE"),
}
for name, (record, want) in cases.items():
    v = rg.judge(spec, A, record)
    ok(name, v["verdict"] == want and v["exit"] == rg.EXIT[want] and (want == "PASS" or v["reasons"]), v)
v = rg.judge(spec, A, B, repeat=changed(A, lambda r: r["cases"][first]["out"].__setitem__(1, bits("flicker"))))
ok("known-good version is not stable", v["verdict"] == "INCONCLUSIVE", v)
ok("failure comes before missing observations", rg.judge(spec, A, cases["one bit"][0], repeat=changed(A, lambda r: r["cases"].pop(first)))["verdict"] == "FAIL")
ratio = {**spec, "criteria": {"error_ratio": 1.02}}
ok("error criterion passes", rg.judge(ratio, A, B)["verdict"] == "PASS")
for name, e in (("larger", 1.1e-3), ("NaN", float("nan")), ("missing", None)):
    ok(f"error {name}", rg.judge(ratio, A, changed(B, lambda r: r["cases"][first]["error"].__setitem__("dW", e)))["verdict"] == "FAIL")
ok("incomplete specification", rg.judge({"name": "x"}, A, B)["verdict"] == "INCONCLUSIVE")

# verdicts that feature 28 accepts
good = rg.judge(spec, A, B)
ok("passing verdict", rg.accepted(good, spec) is None)
for name, v in (("missing", None), ("FAIL", rg.judge(spec, A, cases["one bit"][0])), ("only the exit code is 0", {**rg.judge(spec, A, cases["one bit"][0]), "exit": 0}), ("only the verdict is PASS", {**rg.judge(spec, A, cases["one bit"][0]), "verdict": "PASS"}),
                ("another mode", {**good, "mode": "audit"}), ("no evidence", {**good, "applied": 0}), ("old format", {**good, "format": 0})):
    ok(f"verdict that must be blocked: {name}", rg.accepted(v, spec) is not None)
for key, value in (("grid", [12, 10]), ("backend", "ttnn"), ("execution", "compile"), ("dispatch", "eth")):
    ok(f"a verdict for another {key} cannot be used", rg.accepted(good, {**spec, "context": {**context, key: value}}) is not None)
ok("a verdict for another candidate cannot be used", rg.accepted(good, {**spec, "b": {"features": ["3", "13", "21"]}}) is not None)
ok("the fingerprint does not depend on the order", rg.fingerprint(spec) == rg.fingerprint(dict(reversed(spec.items()))))

# combinations of feature 28
c = mx.combos(["13", "21"])
ok("prerequisites", c["C 13"] == ("3", "13") and c["F"] == ("3", "13", "21") and c["F-3"] == () and c["F-13"] == ("3", "21"), c)
for ids in (["13"], ["21"], ["22", "13"]):
    try:
        mx.check(ids)
        ok(f"refuses {ids}", False)
    except ValueError:
        ok(f"refuses {ids}", True)
for n in (2, 3, 4, 5):
    keys = [str(i) for i in range(n)]
    order = mx.schedule(keys)
    ok(f"{n} combinations: once per round, 6 blocks each", all(sorted(k for r, k in order if r == t) == keys for t in range(6)) and len(order) == 6 * n)
ok("ABBA x 3 for two", "".join(k for _, k in mx.schedule(["A", "B"])) == "ABBA" * 3)

specs = {k: {**spec, "b": {"features": k.split(",")}} for k in ("3", "3,13", "3,21", "3,13,21")}
passed = {k: {**good, "fingerprint": rg.fingerprint(s)} for k, s in specs.items()}
passed["3,21"] = rg.judge(specs["3,21"], A, cases["one bit"][0])
p = mx.plan(["13", "21"], specs, passed)
ok("a failed combination is not measured", "3,21" in p["excluded"] and "3,21" not in p["combos"] and all(o["combo"] != "3,21" for o in p["order"]), p["excluded"])
ok("30 steps per combination + one warm-up", all(sum(o["combo"] == k and o["round"] >= 0 for o in p["order"]) == 30 and sum(o["combo"] == k and o["round"] < 0 for o in p["order"]) == 1 for k in p["combos"]))
speed = {"": 5400.0, "3": 5300.0, "3,13": 5200.0, "3,13,21": 5200.0}
with tempfile.TemporaryDirectory() as d:
    json.dump(p, open(d + "/plan.json", "w"))
    with open(d + "/raw.jsonl", "w") as f:
        for i, o in enumerate(p["order"]):
            f.write(json.dumps({**o, "ms": speed[o["combo"]] + (7 * i) % 5}) + "\n")
    text = mx.report(d)
    s = {x["name"]: x for x in json.load(open(d + "/summary.json"))["comparisons"]}
    ok("combination that got faster", s["O -> C 3"]["verdict"] == "faster" and 95 < s["O -> C 3"]["saved_ms"] < 105, s["O -> C 3"])
    ok("no difference gives a number near 0 and no clear difference", s["O -> F"]["verdict"] == "faster" and abs(s["O -> F"]["saved_ms"] - 200) < 5)
    ok("not measured gives None and a reason", s["F-13 -> F"]["saved_ms"] is None and s["F-13 -> F"]["verdict"] == "FAIL" and "| 3,21 | 0 | — |" in text, s["F-13 -> F"])
    ok("leaving 21 out of F shows no clear difference", s["F-21 -> F"]["verdict"] == "no clear difference" and abs(s["F-21 -> F"]["saved_ms"]) < 5, s["F-21 -> F"])
    ok("rebuilding the table gives the same result", mx.report(d) == text)
    slow = mx.compare([{**o, "ms": speed[o["combo"]]} for o in p["order"]], "3,13", "3")
    ok("slower is reported as slower", slow["verdict"] == "slower" and slow["saved_ms"] < 0, slow)
    json.dump({k: v for k, v in (("spec", spec), ("a", A), ("b", B))}, open(d + "/x.json", "w"))
    for n, v in (("spec", spec), ("a", A), ("b", B)):
        json.dump(v, open(f"{d}/{n}.json", "w"))
    code = rg.run(d + "/spec.json", d + "/a.json", d + "/b.json", None, d + "/run1")
    ok("verdict from files", code == 0 and json.load(open(d + "/run1/verdict.json"))["verdict"] == "PASS")
    ok("INCONCLUSIVE if a file is missing", rg.run(d + "/spec.json", d + "/a.json", d + "/nothing.json", None, d + "/run2") == 2)
    try:
        rg.run(d + "/spec.json", d + "/a.json", d + "/b.json", None, d + "/run1")
        ok("does not overwrite", False)
    except FileExistsError:
        ok("does not overwrite", True)
print(f"checks {count} failed {len(bad)}")
sys.exit(bool(bad))
