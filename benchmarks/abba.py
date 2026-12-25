"""Shared measuring code: after a warm-up, ABBA for `rounds` rounds (2*rounds samples per condition), median and MAD, temperature. One sample = reps runs, then a sync."""
import json, statistics as st, time
import kohakutt
def temps():
    try: s = json.load(open("/run/fan-guard/status.json")); return [s["asic_c"], s["gddr_c"], s["board_power_w"]]
    except OSError: return None
def sample(f, reps):
    kohakutt.synchronize(); t = time.perf_counter()
    for _ in range(reps): f()
    kohakutt.synchronize(); return (time.perf_counter() - t) * 1e3 / reps
def abba(a, b, reps=10, rounds=3):
    for f in (a, b): sample(f, 2)
    A, B, t0 = [], [], temps()
    for _ in range(rounds):
        for f, l in ((a, A), (b, B), (b, B), (a, A)): l.append(sample(f, reps))
    med = lambda v: st.median(v); mad = lambda v: st.median(abs(x - med(v)) for x in v)
    return dict(a=[round(x, 4) for x in A], b=[round(x, 4) for x in B], a_med=round(med(A), 4), b_med=round(med(B), 4), a_mad=round(mad(A), 4), b_mad=round(mad(B), 4), cut=round(100 * (1 - med(B) / med(A)), 1), temps=[t0, temps()])
