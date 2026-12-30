"""Writes down what a kernel function of the Python package does with many calls: the configuration of numbers and the plans, or the kind of the exception.
Run it with the package as it was before the checks of that kernel moved to C++. cpu_requests.py then asks the C++ side the same.   record_requests.py PACKAGE-FOLDER KERNEL OUT.json"""
import json
import sys

sys.path.insert(0, sys.argv[1])
import torch

from p150a_kernels.backends import registry
from p150a_kernels.config import BUDGET
from p150a_kernels.runtime import launch as core

GRIDS = ((11, 10), (12, 10))
SHAPES = ([1, 64, 256], [2, 64, 128], [64, 256], [4, 32, 128], [1, 1, 512, 32], [16384], [1, 63, 256], [1, 1024, 16], [0, 64], [1, 4160, 6144], [130, 32, 6144], [1 << 25, 1 << 25])
real, stored, started = registry.backend().library(), [""], []


class Backend:
    """Shapes only: tensors on the meta device, the planning of the library, and nothing is started."""
    DEVICE_TYPE = "meta"
    library = staticmethod(lambda: Library)
    grid = staticmethod(lambda: GRIDS[0])
    storage_format = staticmethod(lambda t: stored[0])


class Library:
    explain = staticmethod(lambda *a: real.explain(*a))
    launch = staticmethod(lambda op, tensors, spec, sizes, scalars: started.append((op, list(spec))) or [None])


registry.backend = lambda: Backend


def retile():
    from p150a_kernels.ops.retile import retile as f

    types = {"bf16": torch.bfloat16, "fp32": torch.float32, "bfp8": torch.bfloat16, "int32": torch.int32}
    table = {"shapes": SHAPES, "accepted": [], "refused": {}, "plans": {}}
    for i, shape in enumerate(SHAPES):
        for j, sizes in enumerate(SHAPES):
            for a in types:
                for b in ("bf16", "fp32", "int32"):
                    stored[0] = a
                    started.clear()
                    try:
                        f(torch.empty(shape, dtype=types[a], device="meta"), sizes, types[b])
                    except Exception as e:
                        table["refused"].setdefault(type(e).__name__, []).append([i, j, a, b])
                        continue
                    (op, spec), = started
                    table["accepted"].append([i, j, a, b, spec])
                    table["plans"][",".join(map(str, spec))] = {f"{x}x{y}": real.explain(op, spec, x, y, BUDGET) for x, y in GRIDS}
    return table


table = {"retile": retile}[sys.argv[2]]()
lines = lambda rows: "[\n  " + ",\n  ".join(json.dumps(r) for r in rows) + "]"
with open(sys.argv[3], "w") as out:
    out.write("{" + ",\n".join(f'"{k}": ' + (lines(v) if k == "accepted" else json.dumps(v)) for k, v in table.items()) + "}\n")
print("accepted", len(table["accepted"]), "refused", {k: len(v) for k, v in table["refused"].items()}, "programs", len(table["plans"]))
