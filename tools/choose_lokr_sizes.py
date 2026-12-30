"""Chooses the plans of LoKr sizes in the package file again, on the card: choose_lokr_sizes.py OUT.json [KEY...]   without keys: all sizes of this core grid.
A stored choice only changes if another one was faster in every round. Afterwards ship_lokr_sizes.py OUT.json copies the result into the package, and tests/card/card_lokr_sizes.py confirms it with other values."""
import json
import os
import sys

os.environ["KTT_GEMM"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
import kohakutt  # noqa: E402

from p150a_kernels.autograd import lokr_sizes as L  # noqa: E402
from p150a_kernels.runtime import launch  # noqa: E402

L.Measure.ROUNDS, L.Measure.CALLS = 7, 6
dev, found = kohakutt.device(0), {}
with open(L.shipped()) as f:
    stored = {k: L.Plan(**v) for k, v in json.load(f)["sizes"].items()}  # read whatever they were made with: after a change of version this tool measures them again
for key in sys.argv[2:] or [k for k in stored if k.startswith("%dx%d|" % launch.grid_key())]:
    _, w1, w2, layout, tokens = key.split("|")
    if layout not in ("rs", "sr"):
        sys.exit(f"{key}: only bf16 inputs in HiFi2")
    (p, q), (r, s) = (map(int, v.split("x")) for v in (w1, w2))
    old = stored[key]
    new = L.Measure(p, q, s, r, layout == "sr", int(tokens), dev).decide(keep=old)
    found[key] = new._asdict()
    print("CHOICE", key, "same" if new == old else {f: (a, b) for f, a, b in zip(L.Plan._fields, old, new) if a != b}, flush=True)
    with open(sys.argv[1], "w") as f:
        json.dump({"made with": L._version(True), "sizes": found}, f, indent=0)
