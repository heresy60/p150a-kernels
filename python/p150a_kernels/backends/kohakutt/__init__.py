"""All Python that touches Kohaku-TT stays in this folder. Its C++ counterpart is cpp/bindings/kohakutt/ (torch operation registration, bfp8 input passing).

What the shared code uses from a backend: DEVICE_TYPE, library, device, card, grid, fidelity, numerics, synchronize, may_fail, no_room, settings, storage_format, version, metal_version, build, build_id,
linear_backward, ELEMENTWISE_WAY, other_bits and lokr_by_hand. The last three are about the stock operations of this backend, see stock.py."""
import functools
import hashlib
import json
import os

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ...autograd import retile, rotate  # noqa: F401  # their old place: training scripts outside this repository still ask the backend for them
from . import stock
from .stock import ELEMENTWISE_WAY  # noqa: F401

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


def card():
    """(chip, columns, rows, bytes of L1 per core for the buffers of one program) of the open device. An error for a chip whose budget was not measured."""
    return library().card()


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


class may_fail(TorchDispatchMode):
    """Context for stock operations that may not fit in L1. It waits for the card after every operation, forward and backward, because the error only shows up later in the queue.
    If more operations are queued by then, they run without their input once the error has been raised, and the process can crash: a bug in the queue of Kohaku-TT 0.1.0, fixed in its 0.1.1 development builds."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        synchronize()
        return out


def no_room(error):
    """Whether this RuntimeError says that an operation does not fit in L1."""
    return "L1" in str(error)


def settings():
    """Sets what the command line (python -m p150a_kernels) assumes for the stock operations, unless the user has set it. Call it before device(). Returns the settings and the version for the records."""
    os.environ.setdefault("KTT_GEMM", "1")
    return {"requested_dispatch": os.environ.get("KTT_DISPATCH", "default (Tensix)"), "kohakutt": version(), "KTT_GEMM": os.environ["KTT_GEMM"]}


def storage_format(t):
    """The format stored on the card. A bfp8 weight shows up as bf16 in its torch dtype."""
    from kohakutt.block_float import storage_format as fmt

    return fmt(t)


def linear_backward(x, g, weight, need):
    """(dX, dW, dB) of F.linear(x, weight) as the stock autograd computes them. need: which of the three, the others are None. PyTorch leaves this operation to the backend, there is none for the CPU."""
    return torch.ops.aten.linear_backward(x, g, weight, need)


def other_bits(op, rows, columns, grid):
    """Why the kernel op (modulate, scale_bwd) gives other bits than the stock operations for this size in tiles, or None if it gives the same. grid: a function that returns the columns and rows of the card."""
    return stock.other_bits(op, rows, columns, lambda: (library(), grid())[1])  # the library first: if it is broken that is the error, and not a refusal


@functools.cache  # none of the three changes while a process runs
def _as_checked():
    return {"version": version(), "tt-metal": metal_version(), "chip": card()[0]} == stock.CHECKED


def lokr_by_hand(p, q, s, r, turned, tokens, fidelity):
    """The plan (fields of autograd/lokr_sizes.Plan) of a LoKr size that was checked by hand with this Kohaku-TT, TT-Metal and chip, or None: then the size is checked like any other."""
    if (s, r) not in stock.HAND or not _as_checked():  # the size first: it answers most calls
        return None
    return stock.lokr_by_hand(p, q, s, r, turned, tokens, fidelity, grid())


def version():
    import kohakutt

    return getattr(kohakutt, "__version__", "not checked")


def metal_version():
    """The TT-Metal version that the wheel carries. A Kohaku-TT built from a clone has no such file and writes the same version for different states of its code: there the libraries themselves are the name."""
    import kohakutt_native

    path = kohakutt_native.BUNDLE / "tt-metal-version"
    return path.read_text().strip() if path.exists() else libraries_id()


def loaded_libraries():
    """Paths of the Kohaku-TT, TT-NN and TT-Metal libraries that this process has loaded, sorted by name."""
    import kohakutt  # noqa: F401  # loads them

    with open("/proc/self/maps") as f:
        found = {line.split(maxsplit=5)[5].strip() for line in f if line.strip().endswith(("/_ktt_native.so", "/_ttnncpp.so", "/libtt_metal.so"))}
    return sorted(found, key=os.path.basename)


@functools.cache
def libraries_id():
    """Short name of the contents of these libraries."""
    h = hashlib.sha256()
    for path in loaded_libraries():
        with open(path, "rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return "libraries " + h.hexdigest()[:16]
