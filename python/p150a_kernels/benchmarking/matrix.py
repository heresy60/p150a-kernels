"""Build combinations -> measuring order -> result table. Needs neither the card nor torch. The model-side runner does the measuring, following `order` in plan.json.

Combinations  O all off, C k one kernel plus what it depends on, F all on, F-k F without k and whatever depends on k. The same combination is measured once.
Times  all in milliseconds, direction baseline L -> target H. Saving = median(L) - median(H); positive means faster."""
import csv
import json
import os
import statistics as st

from ..precision.regression import accepted

REQUIRES = {"lokr_fused": ("lokr",), "lokr_add": ("lokr",)}  # lokr_add: adding the base output inside the kernel
ROUNDS, STEPS = 6, 5  # six blocks of 5 steps per combination = 30 steps


def closure(ids):
    """Combination including prerequisites (short names first)."""
    out, todo = set(), [str(v) for v in ids]
    while todo:
        k = todo.pop()
        if k not in out:
            out.add(k)
            todo += REQUIRES.get(k, ())
    return tuple(sorted(out, key=lambda v: (len(v), v)))


def check(ids):
    """Refuses combinations that lack a prerequisite."""
    lost = sorted(set(closure(ids)) - {str(v) for v in ids})
    if lost:
        raise ValueError(f"{','.join(map(str, ids))} needs {','.join(lost)}")
    return tuple(str(v) for v in ids)


def combos(features):
    """{name: combination}. Several names with the same combination share one measurement."""
    full = closure(features)
    out = {"O": ()}
    out |= {f"C {k}": closure([k]) for k in full}
    out["F"] = full
    out |= {f"F-{k}": tuple(v for v in full if k not in closure([v])) for k in full}
    return out


def schedule(keys, rounds=ROUNDS):
    """Block order [(round, combination)]. ABBA for two; for three or more, the start rotates every two rounds and the next round is reversed."""
    order = []
    for r in range(rounds):
        k = 0 if len(keys) == 2 else (r // 2) % len(keys)
        turn = list(keys[k:]) + list(keys[:k])
        order += [(r, v) for v in (turn if r % 2 == 0 else turn[::-1])]
    return order


def plan(features, specs, verdicts):
    """Combinations to measure and their order. specs / verdicts are {"lokr,lokr_fused": ...}. Combinations that did not pass precision-audit are left out with a reason. O is the baseline and is measured without a verdict."""
    names = combos(features)
    keys = list(dict.fromkeys(",".join(v) for v in names.values()))
    excluded = {k: why for k in keys if k and (why := accepted(verdicts.get(k), specs.get(k, {})))}
    live = [k for k in keys if k not in excluded]
    order = [{"round": -1, "combo": k, "step": 0} for k in live] + [{"round": r, "combo": k, "step": s} for r, k in schedule(live) for s in range(STEPS)]
    return {"names": {n: ",".join(v) for n, v in names.items()}, "combos": live, "excluded": excluded, "order": order}


def percentile(values, q):
    v = sorted(values)
    at = (len(v) - 1) * q
    low = int(at)
    return v[low] + (v[min(low + 1, len(v) - 1)] - v[low]) * (at - low)


def spread(values):
    m = st.median(values)
    return {"n": len(values), "median": m, "mad": st.median(abs(v - m) for v in values), "p90": percentile(values, 0.9)}


def segments(rows, combo):
    """Block means per round."""
    by = {}
    for r in rows:
        if r["combo"] == combo and r["round"] >= 0:
            by.setdefault(r["round"], []).append(r["ms"])
    return {k: st.mean(v) for k, v in sorted(by.items())}


def compare(rows, low, high):
    """Baseline low -> target high. None if it was never measured (distinct from 0)."""
    a, b = segments(rows, low), segments(rows, high)
    both = [r for r in a if r in b]
    if not both:
        return {"from": low, "to": high, "saved_ms": None, "percent": None, "speedup": None, "pairs": [], "verdict": "not measured"}
    x, y = (spread([r["ms"] for r in rows if r["combo"] == k and r["round"] in both]) for k in (low, high))
    pairs = [a[r] - b[r] for r in both]
    base = list(a.values())
    noise = percentile([abs(p - q) for p, q in zip(base, base[1:])], 0.9) if len(base) > 1 else None  # difference between baselines in neighbouring rounds
    mid = st.median(pairs)
    same = max(sum(p > 0 for p in pairs), sum(p < 0 for p in pairs))
    clear = len(pairs) >= 6 and same * 6 >= len(pairs) * 5 and noise is not None and abs(mid) > max(noise, st.median(abs(p - mid) for p in pairs))
    return {"from": low, "to": high, "saved_ms": x["median"] - y["median"], "percent": 100 * (x["median"] - y["median"]) / x["median"], "speedup": x["median"] / y["median"],
            "pairs": pairs, "noise_ms": noise, "verdict": ("faster" if mid > 0 else "slower") if clear else "no clear difference"}


def report(folder):
    """Rebuilds the table from plan.json and raw.jsonl alone."""
    p = json.load(open(folder + "/plan.json"))
    rows = [json.loads(l) for l in open(folder + "/raw.jsonl")] if os.path.exists(folder + "/raw.jsonl") else []
    names = p["names"]
    cases = {k: spread([r["ms"] for r in rows if r["combo"] == k and r["round"] >= 0]) for k in p["combos"] if any(r["combo"] == k and r["round"] >= 0 for r in rows)}
    wanted = [("O", n) for n in names if n.startswith("C ")] + [("O", "F")] + [(n, "F") for n in names if n.startswith("F-")]
    seen, pairs = set(), []
    for low, high in wanted:
        key = (names[low], names[high])
        if key[0] == key[1] or key in seen:
            continue
        seen.add(key)
        gone = [p["excluded"][k] for k in key if k in p["excluded"]]
        c = compare(rows, *key)
        pairs.append({**c, "name": f"{low} -> {high}", "verdict": gone[0] if gone else c["verdict"]})
    json.dump({"cases": cases, "comparisons": pairs, "excluded": p["excluded"]}, open(folder + "/summary.json", "w"), ensure_ascii=False, indent=1)
    show = lambda v, f: "—" if v is None else format(v, f)
    with open(folder + "/cases.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["combo", "n", "median_ms", "mad_ms", "p90_ms"])
        w.writerows([k or "O", c["n"], c["median"], c["mad"], c["p90"]] for k, c in cases.items())
    with open(folder + "/comparisons.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["name", "from", "to", "saved_ms", "percent", "speedup", "noise_ms", "verdict", "pairs_ms"])
        w.writerows([c["name"], c["from"], c["to"], c["saved_ms"], c["percent"], c["speedup"], c.get("noise_ms"), c["verdict"], " ".join(f"{v:.1f}" for v in c["pairs"])] for c in pairs)
    with open(folder + "/excluded.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["combo", "reason"])
        w.writerows(p["excluded"].items())
    text = ["| Combination | Samples | Median ms | MAD | p90 |", "|---|---:|---:|---:|---:|"]
    text += [f"| {k or 'all off'} | {c['n']} | {c['median']:.1f} | {c['mad']:.1f} | {c['p90']:.1f} |" for k, c in cases.items()]
    text += [f"| {k} | 0 | — | — | — |" for k in p["excluded"]]
    text += ["", "| Comparison | Saved ms | Time reduction % | Speedup | Baseline noise ms | Verdict |", "|---|---:|---:|---:|---:|---|"]
    text += [f"| {c['name']} ({c['from'] or 'all off'} -> {c['to']}) | {show(c['saved_ms'], '+.1f')} | {show(c['percent'], '+.2f')} | {show(c['speedup'], '.4f')} | {show(c.get('noise_ms'), '.1f')} | {c['verdict']} |" for c in pairs]
    open(folder + "/REPORT.md", "w").write("\n".join(text) + "\n")
    return "\n".join(text)
