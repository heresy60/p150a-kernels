"""Turns a folder of regression runs (A1, A2, B1 ...) into tables: summary.py <folder> <baseline run> <runs to compare...>

Files it writes (precision-audit and bench matrix use the same format):
  coverage.jsonl  what really ran: dedicated programs with call counts, reasons for using the stock version
  numerics.jsonl  bit comparison: number of tensors, number of differences, first difference, error against the CPU reference
  timings.csv     raw samples of step and generation times (dropped samples with the reason)
  memory.csv      card memory after each step"""
import ast
import collections
import csv
import json
import os
import re
import statistics as st
import sys

from bitcompare import compare

HASHED = "step that hashes the state"


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def routes(log):
    """The line 'used {...} | stock {...} | auto {...}' printed at the end of a run."""
    if not os.path.exists(log):
        return None
    m = re.search(r"p150a_kernels used (\{.*?\}) \| stock (\{.*?\}) \| auto (\{.*\})", open(log, encoding="utf-8").read())
    return m and [ast.literal_eval(g) for g in m.groups()]


def steps(folder, name):
    path = f"{folder}/{name}_run/log.jsonl"
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return [r for r in rows if "step_s" in r]


def outputs(d, case):
    """{number: (most common output, how often, runs)} of one generation case. Old records without a list of hashes only know the first output."""
    r, first = d["results"][case], [t[2][:8] for t in d["cases"][f"gen {case}"]["out"]]
    names = r.get("digests") or {v: [h] * (len(r["samples"][v]) if r["bit_equal"] else 1) for v, h in zip(r["samples"], first)}
    return {v: (*collections.Counter(L).most_common(1)[0], len(L)) for v, L in names.items()}


def judge_gen(a, b):
    """Generation sometimes flips its output even within one run (the stock path too). Compares the most common outputs and counts the flips separately."""
    rows, status = {}, "PASS"
    for case in a["results"]:
        x, y = outputs(a, case), outputs(b, case)
        steady = a["results"][case]["bit_equal"] and b["results"][case]["bit_equal"]
        same = {v: x[v][0] == y[v][0] for v in x}
        rows[case] = {"common_output_same": same, "common_of_measured_a": {v: f"{n}/{m}" for v, (_, n, m) in x.items()}, "common_of_measured_b": {v: f"{n}/{m}" for v, (_, n, m) in y.items()}, "steady_within_run": [a["results"][case]["bit_equal"], b["results"][case]["bit_equal"]]}
        if not steady:
            status = "INCONCLUSIVE" if status == "PASS" else status
        elif not all(same.values()):
            status = "FAIL"
    return rows, status


def main(root, base, others):
    cover, numer = open(root + "/coverage.jsonl", "w"), open(root + "/numerics.jsonl", "w")
    times, mem = csv.writer(open(root + "/timings.csv", "w")), csv.writer(open(root + "/memory.csv", "w"))
    times.writerow(["run", "scope", "sample", "seconds", "asic_c", "used", "reason_if_not_used"])
    mem.writerow(["run", "scope", "step", "allocated_gib", "in_use_gib"])
    put = lambda f, **k: f.write(json.dumps(k, ensure_ascii=False) + "\n")
    bad = 0
    for other in others:
        for scope in ("ops", "lokr", "lora", "gen"):
            a, b = load(f"{root}/{base}/{scope}.json"), load(f"{root}/{other}/{scope}.json")
            if not a or not b:  # a test that was not run there
                continue
            diff = compare(a["cases"], b["cases"])
            tensors = sum(len([t for t in c.get("out", ()) if isinstance(t, list)]) for c in a["cases"].values())
            row = dict(a=base, b=other, scope=scope, cases=len(a["cases"]), tensors=tensors, different=len(diff), first_difference=diff[0] if diff else None, status="FAIL" if diff else "PASS")
            if scope == "gen":
                row["outputs"], row["status"] = judge_gen(a, b)
                row["same_programs_and_plans"] = all(a["cases"][c]["programs"] == b["cases"][c]["programs"] for c in a["cases"])
                row["error_vs_cpu"] = {c: {v: [a["results"][c]["error_vs_cpu"][v], b["results"][c]["error_vs_cpu"][v]] for v in r["error_vs_cpu"]} for c, r in a["results"].items()}
            put(numer, **row)
            bad += row["status"] == "FAIL"
            print(f"{base} vs {other} {scope}: cases {row['cases']}, tensors {tensors}, differences {len(diff)} {row['status']}")
            if scope == "gen":
                for c, o in row["outputs"].items():
                    print(f"  {c}: same common output {o['common_output_same']} | common output/runs {o['common_of_measured_a']} -> {o['common_of_measured_b']}")
            for name, c in a["cases"].items():
                if "programs" in c:
                    pa, pb = c["programs"], b["cases"].get(name, {}).get("programs")
                    put(cover, a=base, b=other, scope=scope, case=name, expected="dedicated" if c.get("must_run") else "open", calls_a=sum(v[0] for v in pa.values()), calls_b=pb and sum(v[0] for v in pb.values()),
                        programs=[[k, *v] for k, v in pa.items()] if scope == "ops" else len(pa), same_programs_and_plans=pa == pb, status="PASS" if pa == pb and (pa or not c.get("must_run")) else "FAIL")
            ra, rb = routes(f"{root}/{base}/{scope}.log"), routes(f"{root}/{other}/{scope}.log")
            if ra and rb:
                for kind, x, y in zip(("used", "stock"), ra, rb):
                    for k in sorted(set(x) | set(y), key=str):
                        put(cover, a=base, b=other, scope=scope, route=kind, kernel=k[0], layer=k[1], reason=k[2] if len(k) > 2 else None, calls_a=x.get(k, 0), calls_b=y.get(k, 0), status="PASS" if x.get(k) == y.get(k) else "FAIL")
                bad += ra != rb
                print(f"  calls per layer, reasons and auto choices {'same' if ra == rb else 'DIFFERENT'}: dedicated {sum(rb[0].values())}, stock {sum(rb[1].values())}")
    med = {}
    for run in [base, *others]:
        for scope in ("lokr", "lora"):
            L = steps(f"{root}/{run}", scope)
            for i, r in enumerate(L):
                why = "first step (compilation)" if i == 0 else HASHED if i == len(L) - 1 else ""
                times.writerow([run, scope, r["step"], r["step_s"], r.get("temp_c"), int(not why), why])
                mem.writerow([run, scope, r["step"], r.get("card_gib"), r.get("card_used_gib")])
                if not why:
                    med.setdefault(scope, {}).setdefault(run, []).append(r["step_s"])
        g = load(f"{root}/{run}/gen.json")
        for case, r in (g or {"results": {}})["results"].items():
            for v, S in r["samples"].items():
                for i, s in enumerate(S):
                    times.writerow([run, f"gen {case} [{v}]", i + 1, round(s, 4), "", 1, ""])
                med.setdefault(f"gen {case} [{v}]", {})[run] = S
    for scope, runs in med.items():
        m = {r: st.median(s) for r, s in runs.items()}
        print(f"{scope}: " + " | ".join(f"{r} {m[r]:.4f}±{st.median(abs(x - m[r]) for x in runs[r]):.4f}s ({100 * (m[r] / m[base] - 1):+.2f}%)" for r in m if base in m))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3:]))
