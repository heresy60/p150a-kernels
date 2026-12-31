"""Copies the LoKr sizes found by tools/choose_lokr_sizes.py or tests/card/card_lokr_sizes.py into the package: ship_lokr_sizes.py FOUND.json. Existing entries of other sizes stay.
The file also names the kernel sources its sizes were last confirmed with. A user's computer does not compare them, but tests/run.sh cpu fails if they have changed since.
tests/card/card_lokr_sizes.py shipped --stamp confirms every size on the card and writes the new name."""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKED = "checked with kernels"


def sources():
    """What decides the values of the LoKr kernels: their host code (layouts) and their device code."""
    return sorted(os.path.join(d, f) for d, _, names in os.walk(f"{ROOT}/cpp/ops/lokr") for f in names) + [f"{ROOT}/cpp/primitives/{f}" for f in sorted(os.listdir(f"{ROOT}/cpp/primitives"))]


def kernels():
    """Hash of these sources."""
    h = hashlib.sha256()
    for path in sources():
        with open(path, "rb") as f:
            text = f.read()
        h.update(f"{os.path.relpath(path, ROOT)} {len(text)}\n".encode() + text)
    return h.hexdigest()[:16]


def read(path):
    with open(path) as f:
        return json.load(f)


def write(path, data):
    def order(key):
        grid, w1, w2, stored, tokens = key.split("|")
        return grid, [int(v) for v in w1.split("x")], [int(v) for v in w2.split("x")], stored, int(tokens)

    sizes = data["sizes"]
    head = "".join(f"{json.dumps(k)}: {json.dumps(v)}, " for k, v in data.items() if k != "sizes")
    text = "{" + head + '"sizes": {\n' + ",\n".join(f"{json.dumps(k)}: {json.dumps(sizes[k])}" for k in sorted(sizes, key=order)) + "\n}}\n"
    with open(path, "w") as f:  # opened last, so that a key it cannot read does not leave an empty file
        f.write(text)


if __name__ == "__main__":
    found = read(sys.argv[1])
    path = f"{ROOT}/python/p150a_kernels/configs/lokr/{found['made with']['chip']}.json"
    made = {k: v for k, v in found["made with"].items() if k != "kernels"}  # the kernels are named by CHECKED, for all sizes together
    old = read(path) if os.path.exists(path) else {"made with": made, "sizes": {}}
    if old["made with"] != made:
        sys.exit(f"the package file was made with {old['made with']}, the new results with {made}: check all sizes again and remove the old file")
    sizes = {k: v for k, v in (old["sizes"] | found["sizes"]).items() if not k.startswith("stock|")}  # stock|: only how many tokens the stock version takes, found again quickly
    write(path, old | {"sizes": sizes})
    print(f"{len(sizes)} sizes in {path}, refused {[k for k, v in sizes.items() if not v['ours']]}")
    if old.get(CHECKED) != kernels():
        print("the kernels have changed since these sizes were confirmed: run tests/card/card_lokr_sizes.py shipped --stamp")
