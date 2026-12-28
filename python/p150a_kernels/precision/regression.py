"""Judges the run records of the known-good version A and candidate B against a specification. Needs neither the card nor torch. It never corrects or retries a failure.

Record  {"context": {grid, dispatch, protection, ...}, "cases": {name: {"out": [bit hash ...], "error": {tensor: error against the reference}}},
       "routes": {"used": [[feature, layer, count]], "fallback": [[feature, layer, reason, count]]}}
Specification  {"name", "scope": model | block | op_only, "workload", "context", "a": {"features": [..]}, "b": {"features": [..]},
       "required": [[feature, layer, count]], "allowed_fallback": [reason], "may_change": [other features whose count may differ], "criteria": {"out": "bits"} or {"error_ratio": 1.02}}"""
import hashlib
import json
import os
import time

FORMAT = 1
EXIT = {"PASS": 0, "FAIL": 1, "NO_COVERAGE": 2, "INCONCLUSIVE": 2}
SPEC = ("name", "scope", "workload", "context", "a", "b", "required", "allowed_fallback", "may_change", "criteria")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(spec):
    """Identifier made from the specification before the run. Run number, time and temporary paths are not part of it. `bench matrix` uses this function too."""
    return hashlib.sha256(canonical([FORMAT, {k: spec.get(k) for k in SPEC}]).encode()).hexdigest()[:24]


def differences(a, b):
    """Differences in "out" of two sets of cases, in order. [(case, tensor index, value in A, value in B)]"""
    bad = []
    for name in list(a) + [k for k in b if k not in a]:
        x, y = (c.get(name, {}).get("out") for c in (a, b))
        if x is None or y is None or len(x) != len(y):
            bad.append((name, None, "none" if x is None else f"{len(x)} tensors", "none" if y is None else f"{len(y)} tensors"))
        else:
            bad += [(name, i, p, q) for i, (p, q) in enumerate(zip(x, y)) if p != q]
    return bad


def worse(a, b, ratio):
    """Tensors whose error against the reference exceeds ratio times that of A."""
    bad = []
    for name, case in a.items():
        for tensor, e in case.get("error", {}).items():
            now = b.get(name, {}).get("error", {}).get(tensor)
            if now is None or not now <= e * ratio:  # NaN is caught here too
                bad.append((name, tensor, e, now))
    return bad


def judge(spec, a, b, repeat=None):
    """Verdict and reasons. Any failure gives FAIL, which takes precedence over missing observations."""
    fail, unsure, uncovered = [], [], []
    missing = [k for k in ("name", "scope", "context", "required", "criteria") if k not in spec]
    if missing:
        return result(spec, "INCONCLUSIVE", [f"missing from the specification: {missing}"])
    for name, record in (("A", a), ("B", b), *((("A repeat", repeat),) if repeat else ())):
        if not record or not record.get("cases"):
            unsure.append(f"the record of {name} is missing or empty")
            continue
        seen = record.get("context", {})
        for key, want in spec["context"].items():
            if seen.get(key) != want:
                (fail if key == "protect" and name == "B" else unsure).append(f"{key} of {name} differs from the specification: {seen.get(key)!r} != {want!r}")
    if unsure:
        return result(spec, "FAIL" if fail else "INCONCLUSIVE", fail + unsure)
    if repeat and differences(a["cases"], repeat["cases"]):
        unsure.append(f"two runs of the known-good version differ: {differences(a['cases'], repeat['cases'])[0]}")

    used, back = ({(str(r[0]), r[1], *r[2:-1]): r[-1] for r in b.get("routes", {}).get(k, ())} for k in ("used", "fallback"))
    targets = {str(r[0]) for r in spec["required"]}
    if not spec["required"] or not any(n for (kernel, *_), n in used.items() if kernel in targets):
        uncovered.append("the feature under test never ran")
    else:
        for kernel, layer, want in spec["required"]:
            if used.get((str(kernel), layer), 0) != want:
                fail.append(f"{kernel} {layer}: {used.get((str(kernel), layer), 0)} calls, the specification says {want}")
        listed = {(str(k), layer) for k, layer, _ in spec["required"]}
        fail += [f"{k[0]} ran in a layer that is not in the specification: {k[1]} {n} calls" for k, n in used.items() if k[0] in targets and k not in listed]
    fail += [f"{k[0]} {k[1]} used the stock version: {k[2]} {n} calls" for k, n in back.items() if k[0] in targets and k[2] not in spec.get("allowed_fallback", ())]
    free = targets | {str(v) for v in spec.get("may_change", ())}
    for kind in ("used", "fallback"):  # the paths of features that are not under test must stay the same
        x, y = ({canonical(r[:-1]): r[-1] for r in rec.get("routes", {}).get(kind, ()) if str(r[0]) not in free} for rec in (a, b))
        fail += [f"the path of another feature changed ({kind}): {k} {x.get(k, 0)} -> {y.get(k, 0)}" for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]

    by_bits = spec["criteria"].get("out") == "bits"
    tensors = sum(len(c.get("out" if by_bits else "error") or ()) for c in a["cases"].values())  # only what the criterion compares
    if by_bits:
        diff = differences(a["cases"], b["cases"])
        fail += [f"bits differ in {len(diff)} places, first {diff[0]}"] if diff else []
    elif "error_ratio" in spec["criteria"]:
        diff = worse(a["cases"], b["cases"], spec["criteria"]["error_ratio"])
        fail += [f"error grew in {len(diff)} places, first {diff[0]}"] if diff else []
    else:
        diff = []
        unsure.append(f"unknown numeric criterion {spec['criteria']}")
    if not tensors:
        uncovered.append("no tensors were compared")
    verdict = "FAIL" if fail else "NO_COVERAGE" if uncovered else "INCONCLUSIVE" if unsure else "PASS"
    return result(spec, verdict, fail + uncovered + unsure, tensors=tensors, different=len(diff), first_difference=diff[0] if diff else None,
                  applied=sum(n for k, n in used.items() if k[0] in targets), fallback=[[*k, n] for k, n in back.items() if k[0] in targets])


def result(spec, verdict, reasons, **more):
    return {"format": FORMAT, "mode": "regression", "verdict": verdict, "exit": EXIT[verdict], "scope": spec.get("scope"), "name": spec.get("name"),
            "fingerprint": fingerprint(spec), "reasons": reasons, **more}


def accepted(verdict, spec):
    """May this combination be timed after this verdict? Returns the reason if not (None if it may)."""
    if not verdict:
        return "no verdict from precision-audit"
    if verdict.get("format") != FORMAT or verdict.get("mode") != "regression":
        return "result of another format or mode"
    if verdict.get("exit") != EXIT.get(verdict.get("verdict")):
        return "verdict and exit code do not match (corrupted)"
    if verdict["verdict"] != "PASS":
        return verdict["verdict"]
    if verdict.get("fingerprint") != fingerprint(spec):
        return "verdict for another specification"
    if not verdict.get("applied") or not verdict.get("tensors"):
        return "no evidence that it ran"
    return None


def run(spec_path, a_path, b_path, repeat_path, out):
    """Judges records read from files and writes out/verdict.json. Never overwrites an existing one."""
    def load(path):
        try:
            return json.load(open(path)) if path else None
        except (OSError, ValueError):
            return None

    os.makedirs(out, exist_ok=False)
    spec = load(spec_path) or {}
    v = judge(spec, load(a_path), load(b_path), load(repeat_path))
    v |= {"run_id": os.path.basename(os.path.abspath(out)), "time": time.strftime("%F %T"), "records": {k: os.path.abspath(p) for k, p in (("a", a_path), ("b", b_path), ("repeat", repeat_path)) if p}}
    json.dump(spec, open(out + "/regression_spec.json", "w"), ensure_ascii=False, indent=1)
    json.dump(v, open(out + "/verdict.json", "w"), ensure_ascii=False, indent=1)
    print(f"{v['verdict']} {v['name']} | dedicated calls {v.get('applied', 0)}, tensors {v.get('tensors', 0)}, differences {v.get('different', 'not checked')} | {out}/verdict.json")
    for r in v["reasons"][:8]:
        print("  " + r[:400])
    return v["exit"]
