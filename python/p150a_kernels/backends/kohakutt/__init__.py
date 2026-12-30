"""All Python that touches Kohaku-TT stays in this folder. Its C++ counterpart is cpp/bindings/kohakutt/ (torch operation registration, bfp8 input passing).

What the shared code uses from a backend: DEVICE_TYPE, library, device, grid, fidelity, numerics, synchronize, storage_format, version, metal_version and build_id."""
import hashlib
import json
import os

import torch

from ...autograd import retile, rotate  # noqa: F401  # their old place: training scripts outside this repository still ask the backend for them
from ...config import BUDGET

HERE = os.path.dirname(os.path.abspath(__file__))
# All four are made by tools/build.sh. LIBRARY is the binding and loads COMMON, the library without Kohaku-TT, from the same folder.
LIBRARY, COMMON, BUILD, KERNELS = (os.path.join(HERE, f) for f in ("_p150a.so", "libp150a_kernels.so", "_build.json", "kernels"))
DEVICE_TYPE = "tt"  # torch.device.type of a tensor on the card
_loaded = False


def library():
    """torch.ops.p150a. On the first call, checks that all built files are there and loads them."""
    global _loaded
    if not _loaded:
        missing = [p for p in (LIBRARY, COMMON, BUILD) if not os.path.exists(p)]
        missing = missing or [p for p in (os.path.join(KERNELS, f) for f in build()["kernels"]) if not os.path.exists(p)]
        if missing:
            raise RuntimeError(f"built files are missing: {', '.join(missing)}. Build them with tools/build.sh")
        import kohakutt.extension

        kohakutt.extension.load(LIBRARY)
        torch.ops.p150a.set_budget(BUDGET)
        _loaded = True
    return torch.ops.p150a


def build():
    """The record left by tools/build.sh: sha256 of the two libraries and the device kernels, source commit."""
    with open(BUILD) as f:
        return json.load(f)


def build_id():
    """Short name of what was built. Stored results that depend on the kernels are only reused with the same one."""
    made = build()
    return hashlib.sha256(json.dumps([made["common"], made["library"], made["kernels"]], sort_keys=True).encode()).hexdigest()[:16]


def device():
    import kohakutt

    return kohakutt.device(0)


def grid():
    """Usable (columns, rows) of the open device."""
    import kohakutt.kernels as kk

    return tuple(kk.grid())


def fidelity():
    """Name of the fidelity in which a stock operation would be queued now (KTT_FIDELITY, kohakutt.numerics)."""
    import kohakutt

    return kohakutt.current_numerics().fidelity


def numerics(fidelity):
    """Context in which the stock operations are queued in this fidelity."""
    import kohakutt

    return kohakutt.numerics(fidelity=fidelity)


def synchronize():
    import kohakutt

    kohakutt.synchronize()


def storage_format(t):
    """The format stored on the card. A bfp8 weight shows up as bf16 in its torch dtype."""
    from kohakutt.block_float import storage_format as fmt

    return fmt(t)


def version():
    import kohakutt

    return getattr(kohakutt, "__version__", "not checked")


def metal_version():
    """The TT-Metal version that the wheel carries. A Kohaku-TT built from a clone has no such file."""
    import kohakutt_native

    path = kohakutt_native.BUNDLE / "tt-metal-version"
    return path.read_text().strip() if path.exists() else "not checked"
