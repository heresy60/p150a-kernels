"""Runs dedicated programs, plus small helpers that inspect tensors beforehand. Whatever touches the device is left to the chosen backend."""
import torch

from ..backends import registry
from ..config import BFP8_BYTES, BUDGET, BYTES, FIDELITY, SCALAR, TESTED, Unsupported  # noqa: F401
from .stats import reset_stats, stats  # noqa: F401


def ops():
    """torch.ops.p150a. The backend loads the extension library on the first call."""
    return registry.backend().library()


def grid_key():
    return registry.backend().grid()


def on_card(t):
    """Is this a tensor of the chosen backend. For a CPU tensor no backend is loaded."""
    return t.device.type != "cpu" and t.device.type == registry.backend().DEVICE_TYPE


def fidelity(given=None, kernel=None):
    """Name of the fidelity to run in: `given`, or without it the one a stock operation would be queued in now (KTT_FIDELITY, kohakutt.numerics).
    Ask when the program is queued, as the stock operations do. A backward, and the recomputation of a checkpoint inside it, then take the setting that holds where backward() was called;
    that of the forward does not carry over (tests/card/card_fidelity.py). kernel: a key of TESTED, to refuse a fidelity it was not tested in."""
    name = given or registry.backend().fidelity()
    if name not in FIDELITY:
        raise ValueError(f"unknown fidelity {name}")
    if kernel and name not in TESTED[kernel]:
        raise Unsupported(f"{kernel} is not tested in {name}, only in {' and '.join(TESTED[kernel])}")
    return name


def rectangle(workers):
    """Usable logical worker coordinates -> (columns, rows). The layouts of this library only use a full rectangle starting at (0, 0). Holes are refused."""
    w = {tuple(v) for v in workers}
    gx, gy = max(x for x, _ in w) + 1, max(y for _, y in w) + 1
    if len(w) != len(list(workers)) or w != {(x, y) for x in range(gx) for y in range(gy)}:
        raise Unsupported(f"worker coordinates have holes or duplicates ({len(w)} of them, rectangle {gx}x{gy})")
    return gx, gy


class Refused(str):
    """Reason why a configuration does not fit."""


_FITS = {}  # configuration -> plan text or Refused


def launch(op, tensors, spec, sizes, scalars):
    """Plans with the same configuration before running. If it does not fit, nothing is queued and Unsupported is raised (an error inside the queue only shows up when a value is read)."""
    library, grid = ops(), grid_key()  # A broken library or backend raises right here. Caught by the except below, it would be hidden as Unsupported
    key = (op, *spec, *grid)
    if key not in _FITS:
        try:
            _FITS[key] = library.explain(op, spec, *grid, BUDGET)
        except (RuntimeError, ValueError) as e:
            _FITS[key] = Refused(str(e).splitlines()[0][-160:])
    if isinstance(_FITS[key], Refused):
        raise Unsupported(str(_FITS[key]))  # a new exception each time: a stored one would keep the frames it passed through, and with them their card tensors, alive
    return library.launch(op, tensors, spec, sizes, scalars)


def call(name, *args):
    """An operation that checks, plans and queues in C++. A call that the kernel cannot take comes back with the reason, and nothing was queued. A wrong call raises ValueError by itself."""
    out, refused = getattr(ops(), name)(*args)
    if refused:
        raise Unsupported(refused)
    return out


def tiles(n):
    return (n + 31) // 32


def tile_bytes(t):
    """Tile bytes of the stored format. A bfp8 weight shows up as bf16 in its torch dtype, so ask for the device format."""
    fmt = storage_format(t)
    if fmt == "bfp8":
        return BFP8_BYTES
    if t.dtype not in BYTES:
        raise Unsupported(f"format {t.dtype} is not accepted")
    return BYTES[t.dtype]


def storage_format(t):
    return registry.backend().storage_format(t) if on_card(t) else str(t.dtype)


def plain(t):
    """The kernels read stored tiles from number 0, so sliced views, transposed views and expanded tensors are copied first."""
    return t if t.is_contiguous() and t.storage_offset() == 0 else t.clone(memory_format=torch.contiguous_format)


def rows(shape):
    """Tile rows of [..., M, K] (each leading index padded separately)."""
    n = tiles(shape[-2]) if len(shape) > 1 else 1
    for v in shape[:-2]:
        n *= v
    return n
