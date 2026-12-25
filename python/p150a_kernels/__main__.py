"""python -m p150a_kernels doctor | selftest | bench | bench matrix | precision-audit   (usage in README.md)"""
import argparse, csv, json, os, statistics as st, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
CARD = "tests/card/"
SCRIPTS = {**{n: f"{CARD}card_gemm.py {n}" for n in ("tile_map_gemm", "sum_gemm", "multi_gemm")}, "lokr": CARD + "card_lokr_add.py 1120", "lokr_fused": CARD + "card_fused.py 1088", "lora_up_bwd": CARD + "card_lora.py 1088"}
CPU = ("tests/cpu/reference_numpy.py", "tests/cpu/cpu_topology.py", "tests/cpu/cpu_layout.py", "tests/backends/cpu_registry.py", "tests/cpu/cpu_precision.py", "tests/cpu/cpu_elementwise.py", "tests/cpu/cpu_attention.py")


def telemetry():
    try:
        d = json.load(open("/run/fan-guard/status.json"))
        return {k: d.get(k) for k in ("time_iso", "asic_c", "gddr_c", "aiclk_mhz", "aiclk", "board_power_w", "fan_pct") if k in d}
    except (OSError, ValueError):
        return {}


def environment():
    import hashlib

    import torch

    from .backends import registry
    from .config import BUDGET
    from .runtime import tune

    b = registry.backend()
    dev = b.device()
    torch.zeros(1).to(dev)
    gx, gy = b.grid()
    return dev, {"backend": registry.name(), "requested_dispatch": os.environ.get("KTT_DISPATCH", "default (Tensix)"), "grid": [gx, gy], "available_workers": gx * gy,
                 "confirmed_dispatch": "probably ETH (12 columns)" if gx == 12 else "probably Tensix (11 columns)" if gx == 11 else "not checked", "active_workers": "not checked (all 120 were confirmed one by one in the ETH test)",
                 "physical_coords": "not checked", "library": hashlib.sha256(open(b.LIBRARY, "rb").read()).hexdigest()[:12], "source": b.build()["commit"], "torch": torch.__version__,
                 "kohakutt": b.version(), "KTT_GEMM": os.environ.get("KTT_GEMM"), "tuned": os.environ.get("P150A_TUNED", "1") != "0",
                 "tuned_plans": sum(k.startswith(f"{gx}x{gy}|") for k in tune.TABLE),
                 "budget_bytes": BUDGET, "telemetry": telemetry()}


def record(out, env):
    run = time.strftime("%Y%m%d_%H%M%S")
    d = os.path.join(out, run)
    os.makedirs(os.path.join(d, "failures"))
    json.dump(env, open(d + "/env.json", "w"), ensure_ascii=False, indent=1)
    open(d + "/commands.txt", "w").write("python -m p150a_kernels " + " ".join(sys.argv[1:]) + "\n")
    return run, d


def load(path):
    from .reference.cases import DEFAULT

    spec = json.load(open(path)) if path else DEFAULT
    return spec, {c["name"]: c for c in spec["cases"] if "name" in c}


def run_cases(a, dev, mode, d):
    """Small cases in strict or auto mode. Returns the kernels that failed."""
    from . import selftest as cases
    from .runtime import auto
    from .runtime import launch as core

    spec, bases = load(a.spec)
    failed = []
    log = open(d + "/correctness.jsonl", "a")
    for case in spec["cases"]:
        if case["op"] not in a.ops:
            continue
        core.reset_stats()
        try:
            ref, strict, by_auto, check = cases.build(case, dev, spec["seed"], bases)
            base = ref()
            before = sum(s["calls"] for s in core.stats())
            good, text = check(base, (strict if mode == "strict" else by_auto)())
            ran = sum(s["calls"] for s in core.stats()) - before
            if mode == "strict" and not ran:
                good, text = False, "no dedicated program ran"
        except (core.Unsupported, ValueError, RuntimeError) as e:
            good, text, ran = False, f"{type(e).__name__}: {str(e).splitlines()[0][:200]}", 0
        rec = {"op": case["op"], "mode": mode, "ok": bool(good), "text": text, "case": case, "programs": core.stats()}
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{case['op']:<13} {mode} {'PASS' if good else 'FAIL'} {text}", flush=True)
        if not good:
            failed.append(case["op"])
            json.dump(rec, open(f"{d}/failures/{case['op']}_{mode}.json", "w"), ensure_ascii=False, indent=1)
    if mode == "auto":
        print("auto choices", {str(k): v for k, v in auto.CHOICE.items()})
    return failed


def selftest(a):
    if a.backend == "cpu":
        bad = [t for t in CPU if subprocess.run([sys.executable, "-B", f"{ROOT}/{t}"]).returncode]
        print("CPU tests", "FAIL " + str(bad) if bad else "PASS (not a card test)")
        return bool(bad)
    dev, env = environment()
    run, d = record(a.out, env)
    failed = run_cases(a, dev, a.mode, d)
    print(f"records {d} | failed {failed or 'none'}\nfull card tests: " + "; ".join(f"tools/card_run.sh plain 90 LOG {SCRIPTS[i]}" for i in a.ops))
    return bool(failed)


def bench(a):
    """ABBA of reference (A) and strict (B). 2 x repeats samples per condition."""
    from . import selftest as cases
    from .backends import registry
    from .runtime import launch as core

    synchronize = registry.backend().synchronize

    dev, env = environment()
    run, d = record(a.out, env)
    spec, bases = load(a.spec)
    json.dump(spec, open(d + "/cases.json", "w"), ensure_ascii=False, indent=1)
    names, failed = a.compare.split(","), []
    rows, tele = csv.writer(open(d + "/timings.csv", "w")), csv.writer(open(d + "/telemetry.csv", "w"))
    rows.writerow(["run_id", "case", "variant", "round", "position", "repeats", "wall_ms", "device_ms"])
    for i, case in enumerate(spec["cases"]):
        if case["op"] not in a.ops:
            continue
        try:
            ref, strict, by_auto, check = cases.build(case, dev, spec["seed"], bases)
            fs = {"reference": ref, "strict": strict, "auto": by_auto}
            good, text = check(ref(), strict())
        except (core.Unsupported, ValueError, RuntimeError) as e:
            print(f"{case['op']:<13} unsupported {str(e).splitlines()[0][:160]}")
            failed.append(case["op"])
            continue
        n = {}
        for v in names:  # warm-up and choice of the repeat count (about 100 ms per sample)
            for k in (3, 10):
                synchronize(); s = time.perf_counter()
                for _ in range(k): fs[v]()
                synchronize(); one = (time.perf_counter() - s) / k
            n[v] = max(3, int(0.1 / one))
        S = {v: [] for v in names}
        for rnd in range(a.repeats):
            for pos, v in enumerate(names + names[::-1]):
                synchronize(); s = time.perf_counter()
                for _ in range(n[v]): fs[v]()
                synchronize(); ms = (time.perf_counter() - s) * 1e3 / n[v]
                S[v].append(ms); rows.writerow([run, i, v, rnd, pos, n[v], f"{ms:.5f}", "not checked"]); tele.writerow([time.time(), f"{i}:{v}", *telemetry().values()])
        med = {v: st.median(x) for v, x in S.items()}
        print(f"{case['op']:<13} {'PASS' if good else 'FAIL'} " + " | ".join(f"{v} {med[v]:.4f}±{st.median(abs(x - med[v]) for x in S[v]):.4f} ms" for v in names) + f" ({100 * (med[names[1]] / med[names[0]] - 1):+.1f}%) {text}", flush=True)
        failed += [] if good else [case["op"]]
    json.dump(core.stats(), open(d + "/plans.json", "w"), ensure_ascii=False, indent=1)
    print("records", d, "| failed", failed or "none")
    return bool(failed)


def precision_audit(argv):
    """Judges two run records against a specification (no card needed)."""
    from .precision.regression import run

    p = argparse.ArgumentParser(prog="p150a_kernels precision-audit")
    p.add_argument("--mode", choices=("regression",), required=True)
    p.add_argument("--spec", required=True)
    p.add_argument("--a", required=True, help="record of the known-good version")
    p.add_argument("--b", required=True, help="record of the candidate")
    p.add_argument("--repeat", help="record of a second run of the known-good version")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return run(a.spec, a.a, a.b, a.repeat, a.out)


def bench_matrix(argv):
    """Builds the combinations and their order and prints the table (no card needed). The model-side runner does the measuring from plan.json."""
    from .benchmarking import matrix

    p = argparse.ArgumentParser(prog="p150a_kernels bench matrix")
    p.add_argument("action", choices=("plan", "report"))
    p.add_argument("--features", help="kernels to measure, e.g. lokr,lokr_fused,lokr_add")
    p.add_argument("--checks", help="folder with the results of precision-audit: <folder>/<combination>/verdict.json and regression_spec.json for each combination")
    p.add_argument("--run", required=True)
    a = p.parse_args(argv)
    if a.action == "plan":
        read = lambda k, name: json.load(open(f"{a.checks}/{k}/{name}")) if os.path.exists(f"{a.checks}/{k}/{name}") else None
        keys = {",".join(v) for v in matrix.combos(a.features.split(",")).values()} - {""}
        made = matrix.plan(a.features.split(","), {k: read(k, "regression_spec.json") or {} for k in keys}, {k: read(k, "verdict.json") for k in keys})
        os.makedirs(a.run, exist_ok=True)
        json.dump(made, open(a.run + "/plan.json", "w"), ensure_ascii=False, indent=1)
        print(f"combinations {[k or 'all off' for k in made['combos']]}, steps {len(made['order'])}, left out {made['excluded'] or 'none'}")
        return 0 if len(made["combos"]) > 1 else 2
    print(matrix.report(a.run))
    return 0


def main():
    if sys.argv[1:2] == ["precision-audit"]:
        return precision_audit(sys.argv[2:])
    if sys.argv[1:3] == ["bench", "matrix"]:
        return bench_matrix(sys.argv[3:])
    p = argparse.ArgumentParser(prog="p150a_kernels", description=__doc__)
    p.add_argument("command", choices=("doctor", "selftest", "bench"))
    p.add_argument("--backend", choices=("cpu", "p150a"), default="p150a")
    p.add_argument("--ops", default=",".join(SCRIPTS), help="kernels to run, separated by commas (default: all)")
    p.add_argument("--mode", choices=("strict", "auto"), default="strict")
    p.add_argument("--spec")
    p.add_argument("--compare", default="reference,strict")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default=ROOT + "/runs/cli")
    a = p.parse_args()
    a.ops = a.ops.split(",")
    if unknown := sorted(set(a.ops) - set(SCRIPTS)):
        p.error(f"unknown kernels {unknown}, choose from {list(SCRIPTS)}")
    os.environ.setdefault("KTT_GEMM", "1")
    os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
    if a.command == "doctor":
        print(json.dumps(environment()[1], ensure_ascii=False, indent=1))
        return 0
    return selftest(a) if a.command == "selftest" else bench(a)


if __name__ == "__main__":
    sys.exit(main())
