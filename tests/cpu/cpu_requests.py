"""Without a card: what the C++ library decides. For a sample of the calls in requests.py the program with its layout and outputs, or the kind of the refusal, has to be the one in requests.json.
Another layout can change the last digits of a value without any error. The table was made when the checks moved from Python to C++, after all calls (about 260,000) had been compared with the old ones.
cpu_requests.py --write   makes the table again, after a change that is meant"""
import json
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/../../python")
import torch

import p150a_kernels as pk
import requests as req  # the file next to this one
from p150a_kernels import core, ops
from p150a_kernels.ops import elementwise, lokr
from p150a_kernels.ops.retile import retile

n, bad, crc = 0, [], lambda s: zlib.crc32(s.encode())


def check(name, good, *note):
    global n
    n += 1
    if not good:
        bad.append(name)
        print("DIFF", name, *note)


def answer(call, grid):
    got = req.decide(call, grid)
    return got if isinstance(got, str) else f"{len(got)} {crc(json.dumps(got)):08x}"


now = {}
for family, (function, _, _) in req.FAMILY.items():
    now[family] = table = {}
    for label, args in req.calls(family):
        if crc(family + label) % (1, 12, 400)[label.count(" + ")] == 0:
            table[label] = " | ".join(dict.fromkeys(answer(lambda: function(**req.copy.deepcopy(args)), grid) for grid in req.GRIDS))
if "--write" in sys.argv:
    with open(HERE + "/requests.json", "w") as f:
        f.write("{" + ",\n".join(f"{json.dumps(k)}: " + json.dumps(v, indent=0) for k, v in now.items()) + "}\n")
before = json.load(open(HERE + "/requests.json"))
for family in before | now:
    for label in before.get(family, {}) | now.get(family, {}):
        a, b = (t.get(family, {}).get(label) for t in (before, now))
        check(f"{family}: {label}", a == b, a, "->", b)
kinds = {k: sum(v.startswith(k) for t in now.values() for v in t.values()) for k in ("1 ", "Unsupported", "ValueError")}
check("the sample has plans and both kinds of refusal", min(kinds.values()) > 50, kinds)
check("every refusal is one of the two kinds", not (other := {k for t in now.values() for v in t.values() for k in v.split(" | ") if not k[0].isdigit()} - {"Unsupported", "ValueError"}), other)

T, card, f32 = req.T, ("blackhole", 11, 10, 1343488), torch.float32


def error(f):
    try:
        f()
    except Exception as e:  # noqa: BLE001
        return e


plan, = core.describe(retile, T([64, 64]), [1, 64, 64], f32, card=card)
check("a plan says what it would start and gives outputs without values", plan.name == "p150a::retile,4,0,1" and "device 11x10" in plan.text and plan.outputs[0].is_meta and plan.outputs[0].shape == (1, 64, 64) and plan.outputs[0].dtype == f32, plan)
check("a function that calls several kernels has several plans", len(core.describe(lambda: [retile(T([64, 64]), [64, 64], f32) for _ in "ab"], card=card)) == 2)
check("another chip with a budget of its own", "device 14x10" in core.describe(retile, T([64, 64]), [64, 64], f32, card=("next", 14, 10, 1000000))[0].text)
e = error(lambda: core.describe(retile, T([64, 64]), [64, 64], f32, card=("blackhole", 11)))
check("a card without a grid is a wrong call", type(e) is ValueError and "budget" in str(e), repr(e))
e = error(lambda: retile(torch.zeros(64, 64), [64, 64], f32))
check("a tensor on the CPU is refused", isinstance(e, pk.Unsupported) and "not on the card" in str(e), repr(e))
e = error(lambda: core.describe(ops.tile_map_gemm, T([64, 64]), T([96, 32]), card=card))
check("a wrong call is no refusal that a caller may take for one", type(e) is ValueError and "K 64" in str(e), repr(e))
e = error(lambda: core.describe(ops.tile_map_gemm, T([64, 64]), T([64, 32]), kb=1 << 40, card=card))
check("a number that does not fit into 32 bits", isinstance(e, ValueError), repr(e))
e = error(lambda: core.refused_in("other", "HiFi2"))
check("an unknown group of kernels", type(e) is ValueError and "other" in str(e), repr(e))
check("the fidelities in which nothing runs", all(core.refused_in(k, "LoFi") for k in ("gemm", "lora", "lokr", "attention", "precise attention")) and not core.refused_in("gemm", "HiFi3") and "not tested in HiFi3" in core.refused_in("lora", "HiFi3"))
x, w = T([1, 64, 128]), T([128, 64])
q, lse = T([1, 96, 64]), T([2, 96], req.FP)
side = lambda heads, tokens, *rings: core.call("ordinary_attention_bwd", q, q, q, q, q, lse, None, None, "HiFi2", heads, tokens, *(rings or ([], [])), 1)  # noqa: E731
for name, f, part in (("describe() without a card", lambda: core.describe(ops.tile_map_gemm, x, w, card=None), "needs a card"), ("five numbers for the blocks and three for the grid", lambda: ops.tile_map_gemm(x, w, plan=(1, 1, 1, 1, 1), grid=(1, 2, 3)), "plan is"),
                      ("one K block for two products", lambda: ops.sum_gemm([(x, w), (x, w)], kbs=[4]), "as many"), ("three K blocks for two products", lambda: ops.sum_gemm([(x, w), (x, w)], kbs=[4, 4, 4]), "as many"),
                      ("a K block for the mode that looks for one", lambda: ops.tile_map_gemm(x, w, mode="auto", kb=4), "auto"), ("heads without a number of tokens", lambda: side(2, None), "number of tokens"),
                      ("more coordinates than cores", lambda: side(2, 90, [3], [0, 0, 1, 0, 1, 1, 2, 2]), "fewer cores"), ("a ring of -1 cores", lambda: side(2, 90, [-1], []), "ring of -1")):
    with core.watch(card):
        e = error(f)
    check(f"a wrong call: {name}", type(e) is ValueError and part in str(e), repr(e))
check("the same call with everything right", core.describe(lambda: side(2, 90, [3], [0, 0, 1, 0, 1, 1]), card=card)[0].text.find("rings 1 of 3") > 0)
for grid in req.GRIDS:  # sizes at which the stock operations of Kohaku-TT give other bits. The library calculates them, the backend decides (backends/kohakutt/stock.py)
    row = lambda c: T([1, 1, c])  # noqa: E731
    for name, f in {"scale_bwd with 1 column": lambda: core.call("scale_bwd", T([1, 4160, 32]), T([1, 4160, 32]), row(32), True, 0), "modulate of one tile": lambda: core.call("elementwise", "modulate", [T([1, 32, 32])], [row(32), row(32)], True, False, 1, 0)}.items():
        check(f"{name} on {grid} is planned by the library", "cores" in core.describe(f, card=("blackhole", *grid, 1343488))[0].text)
    for name, f in {"scale_bwd with 1 column": lambda: elementwise.scale_bwd(T([1, 4160, 32]), T([1, 4160, 32]), row(32)), "modulate of one tile": lambda: elementwise.modulate(T([1, 32, 32]), row(32), row(32))}.items():
        check(f"{name} on {grid} is refused by the backend", isinstance(error(lambda: core.describe(f, card=("blackhole", *grid, 1343488))), pk.Unsupported))
stack, w1 = T([2, 64, 64], req.FP), T([2, 2], req.FP)  # as a flat tensor: 2 x 64 rows of 2 slices with 32 values
check("mix takes a stack for a stack only if it is told so", [tuple(core.describe(lokr.mix, stack, w1, stacked=s, card=card)[0].outputs[0].shape) for s in (True, False)] == [(2, 64, 64), (4, 64, 32)])
print("checks", n, "failed", len(bad))
sys.exit(bool(bad))
