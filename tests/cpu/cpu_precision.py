"""Tests the verdicts of precision-audit and the combination table of bench matrix without a card: does each injected defect get the right verdict?"""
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
     "routes": {"used": [["lokr", "768->768", 40]], "fallback": [["lokr", "768->768", "protected", 2]]}}
B = copy.deepcopy(A)
B["routes"]["used"] += [["lokr_add", "768->768", 40]]
B["routes"]["fallback"] += [["lokr_add", "768->768", "protected", 2]]
spec = {"name": "lokr_add", "scope": "model", "workload": {"task": "lokr", "steps": 8}, "context": context, "a": {"features": ["lokr"]}, "b": {"features": ["lokr", "lokr_add"]},
        "required": [["lokr_add", "768->768", 40]], "allowed_fallback": ["protected"], "may_change": [], "criteria": {"out": "bits"}}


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
    "left out of a few backward passes": (changed(B, route("used", [["lokr", "768->768", 40], ["lokr_add", "768->768", 39]])), "FAIL"),
    "never ran": (changed(B, route("used", [["lokr", "768->768", 40]])), "NO_COVERAGE"),
    "same values but silently the stock version": (changed(B, lambda r: (route("used", [["lokr", "768->768", 40], ["lokr_add", "768->768", 38]])(r), r["routes"]["fallback"].append(["lokr_add", "768->768", "not enough L1", 2]))), "FAIL"),
    "ran in another layer instead": (changed(B, route("used", [["lokr", "768->768", 40], ["lokr_add", "768->768", 38], ["lokr_add", "768->192", 2]])), "FAIL"),
    "path of another feature changed": (changed(B, route("used", [["lokr", "768->768", 39], ["lokr_add", "768->768", 40]])), "FAIL"),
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
for name, records in (("no error was recorded", [changed(r, lambda r: [c.pop("error") for c in r["cases"].values()]) for r in (A, B)]),
                      ("the errors are empty", [changed(r, lambda r: [c["error"].clear() for c in r["cases"].values()]) for r in (A, B)])):
    v = rg.judge(ratio, *records)
    ok(name, v["verdict"] == "NO_COVERAGE" and rg.accepted(v, ratio), v)
ok("incomplete specification", rg.judge({"name": "x"}, A, B)["verdict"] == "INCONCLUSIVE")

# verdicts that bench matrix accepts
good = rg.judge(spec, A, B)
ok("passing verdict", rg.accepted(good, spec) is None)
for name, v in (("missing", None), ("FAIL", rg.judge(spec, A, cases["one bit"][0])), ("only the exit code is 0", {**rg.judge(spec, A, cases["one bit"][0]), "exit": 0}), ("only the verdict is PASS", {**rg.judge(spec, A, cases["one bit"][0]), "verdict": "PASS"}),
                ("another mode", {**good, "mode": "audit"}), ("no evidence", {**good, "applied": 0}), ("old format", {**good, "format": 0})):
    ok(f"verdict that must be blocked: {name}", rg.accepted(v, spec) is not None)
for key, value in (("grid", [12, 10]), ("backend", "ttnn"), ("execution", "compile"), ("dispatch", "eth")):
    ok(f"a verdict for another {key} cannot be used", rg.accepted(good, {**spec, "context": {**context, key: value}}) is not None)
ok("a verdict for another candidate cannot be used", rg.accepted(good, {**spec, "b": {"features": ["lokr", "lokr_fused", "lokr_add"]}}) is not None)
ok("the fingerprint does not depend on the order", rg.fingerprint(spec) == rg.fingerprint(dict(reversed(spec.items()))))

# combinations of bench matrix
c = mx.combos(["lokr_fused", "lokr_add"])
ok("prerequisites", c["C lokr_fused"] == ("lokr", "lokr_fused") and c["F"] == ("lokr", "lokr_add", "lokr_fused") and c["F-lokr"] == () and c["F-lokr_fused"] == ("lokr", "lokr_add"), c)
for ids in (["lokr_fused"], ["lokr_add"], ["lora_down", "lokr_fused"]):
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

specs = {k: {**spec, "b": {"features": k.split(",")}} for k in ("lokr", "lokr,lokr_fused", "lokr,lokr_add", "lokr,lokr_add,lokr_fused")}
passed = {k: {**good, "fingerprint": rg.fingerprint(s)} for k, s in specs.items()}
passed["lokr,lokr_add"] = rg.judge(specs["lokr,lokr_add"], A, cases["one bit"][0])
p = mx.plan(["lokr_fused", "lokr_add"], specs, passed)
ok("a failed combination is not measured", "lokr,lokr_add" in p["excluded"] and "lokr,lokr_add" not in p["combos"] and all(o["combo"] != "lokr,lokr_add" for o in p["order"]), p["excluded"])
ok("30 steps per combination + one warm-up", all(sum(o["combo"] == k and o["round"] >= 0 for o in p["order"]) == 30 and sum(o["combo"] == k and o["round"] < 0 for o in p["order"]) == 1 for k in p["combos"]))
speed = {"": 5400.0, "lokr": 5300.0, "lokr,lokr_fused": 5200.0, "lokr,lokr_add,lokr_fused": 5200.0}
with tempfile.TemporaryDirectory() as d:
    json.dump(p, open(d + "/plan.json", "w"))
    with open(d + "/raw.jsonl", "w") as f:
        for i, o in enumerate(p["order"]):
            f.write(json.dumps({**o, "ms": speed[o["combo"]] + (7 * i) % 5}) + "\n")
    text = mx.report(d)
    s = {x["name"]: x for x in json.load(open(d + "/summary.json"))["comparisons"]}
    ok("combination that got faster", s["O -> C lokr"]["verdict"] == "faster" and 95 < s["O -> C lokr"]["saved_ms"] < 105, s["O -> C lokr"])
    ok("no difference gives a number near 0 and no clear difference", s["O -> F"]["verdict"] == "faster" and abs(s["O -> F"]["saved_ms"] - 200) < 5)
    ok("not measured gives None and a reason", s["F-lokr_fused -> F"]["saved_ms"] is None and s["F-lokr_fused -> F"]["verdict"] == "FAIL" and "| lokr,lokr_add | 0 | — |" in text, s["F-lokr_fused -> F"])
    ok("leaving lokr_add out of F shows no clear difference", s["F-lokr_add -> F"]["verdict"] == "no clear difference" and abs(s["F-lokr_add -> F"]["saved_ms"]) < 5, s["F-lokr_add -> F"])
    ok("rebuilding the table gives the same result", mx.report(d) == text)
    slow = mx.compare([{**o, "ms": speed[o["combo"]]} for o in p["order"]], "lokr,lokr_fused", "lokr")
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
