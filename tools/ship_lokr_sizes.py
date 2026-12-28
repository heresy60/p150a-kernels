"""Copies the LoKr sizes found by tools/choose_lokr_sizes.py or tests/card/card_lokr_sizes.py into the package: ship_lokr_sizes.py FOUND.json. Existing entries of other sizes stay."""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE + "/python")
from p150a_kernels import config  # noqa: E402

path = f"{HERE}/python/p150a_kernels/configs/lokr/{config.HARDWARE}.json"
found = json.load(open(sys.argv[1]))
made = {"kohakutt": found["made with"]["kohakutt"]}  # the package is tested together with its kernels, so only the TT-NN side can differ
old = json.load(open(path)) if os.path.exists(path) else {"made with": made, "sizes": {}}
if old["made with"] != made:
    sys.exit(f"the package file was made with {old['made with']}, the new results with {made}: check all sizes again and remove the old file")


def order(key):
    grid, w1, w2, stored, tokens = key.split("|")
    return grid, [int(v) for v in w1.split("x")], [int(v) for v in w2.split("x")], stored, int(tokens)


sizes = {k: v for k, v in (old["sizes"] | found["sizes"]).items()}
with open(path, "w") as f:
    f.write('{"made with": ' + json.dumps(made) + ', "sizes": {\n' + ",\n".join(f"{json.dumps(k)}: {json.dumps(sizes[k])}" for k in sorted(sizes, key=order)) + "\n}}\n")
print(f"{len(sizes)} sizes in {path}, refused {[k for k, v in sizes.items() if not v['ours']]}")
