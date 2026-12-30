"""Without a card: the checks that moved from Python to C++ accept, plan and refuse the same calls as before (requests_*.json, made by record_requests.py)."""
import json, os, re, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); sys.path.insert(0, R + "/python")
from p150a_kernels import core
from p150a_kernels.config import BUDGET, HARDWARE
o, n, bad = core.ops(), 0, []
def ok(name, c, *note):
    global n; n += 1
    if not c: bad.append(name); print("DIFF", name, *note)
def error(f):
    try: f()
    except Exception as e: return e
ok("the budget is written down twice, in config.py and in types.hpp", f'"{HARDWARE}") {{\n            return {BUDGET};' in open(R + "/cpp/include/p150a/types.hpp").read())
t = json.load(open(R + "/tests/cpu/requests_retile.json")); card = (HARDWARE, 11, 10, BUDGET); seen = 0
ask = lambda i, j, a, b, card=card: o.plan_retile(t["shapes"][i], a, t["shapes"][j], b, *card)
for i, j, a, b, spec in t["accepted"]:
    text, refused = ask(i, j, a, b); key = ",".join(map(str, spec)); seen += 1
    ok(("accepted", i, j, a, b), not refused and text == f"p150a::retile,{key}: " + t["plans"][key]["11x10"], text, refused)
    ok(("accepted, 12x10", i, j, a, b), ask(i, j, a, b, (HARDWARE, 12, 10, BUDGET))[0] == f"p150a::retile,{key}: " + t["plans"][key]["12x10"])
for kind, calls in t["refused"].items():
    for i, j, a, b in calls:
        if "int32" in (a, b): continue  # refused while the tensor is translated, which tests/card/card_tiles.py calls
        text, refused = ask(i, j, a, b); seen += 1
        ok(("refused", i, j, a, b), kind == "Unsupported" and refused.startswith("p150a_kernels: ") and not text, text, refused)
ok("the table is whole", seen == 12 * 12 * 3 * 2, seen)
# The kind of a refusal does not hang on its words: Unsupported comes back as a value, a wrong call as a ValueError
e = error(lambda: o.plan_retile([64, 64], "bf17", [64, 64], "bf16", *card)); ok("an unknown format is a wrong call", type(e) is ValueError and "bf17" in str(e), repr(e))
e = error(lambda: core.call("plan_retile", [64, 64], "bfp8", [64, 64], "bf16", *card)); ok("core.call turns a refusal into Unsupported", type(e) is core.Unsupported and "bf16 and fp32" in str(e), repr(e))
ok("core.call hands back the value", core.call("plan_retile", [64, 64], "bf16", [64, 64], "bf16", *card).startswith("p150a::retile,4,0,0: "))
ok("another chip needs a budget and then works", not o.plan_retile([64, 64], "bf16", [64, 64], "bf16", "next", 14, 10, 1000000)[1])
ok("sizes below 0", o.plan_retile([64, 64], "bf16", [-64, -64], "bf16", *card)[1])
print(f"checks {n} failed {len(bad)}"); sys.exit(bool(bad))
