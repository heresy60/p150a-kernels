"""Runs dedicated programs, plus small helpers that inspect tensors beforehand. Whatever touches the device is left to the chosen backend."""
import contextlib
import threading
from typing import NamedTuple

import torch

from ..backends import registry
from ..config import BFP8_BYTES, BYTES, FIDELITY, Unsupported
from .stats import reset_stats, stats  # noqa: F401


def ops():
    """torch.ops.p150a. The backend loads the extension library on the first call."""
    return registry.backend().library()


class Plan(NamedTuple):
    """What a call of a kernel started, or would start."""
    name: str  # of the program, as in stats()
    text: str  # how the work is laid out
    tuning: str  # matrix products: the key of this product in the table of measured layouts, whatever its layout is. Otherwise empty
    outputs: list


class _Watch(threading.local):
    card, plans = None, None  # the card that describe() plans for in this thread, and the list of the plans made in it


_watch = _Watch()


@contextlib.contextmanager
def watch(card=None):
    """The list of Plan of all kernels that are called inside, in this thread. With a card, see describe(), they are only planned. The outputs in it have no values, so that the list keeps no memory of the card."""
    before = _watch.card, _watch.plans
    _watch.card, _watch.plans = card and tuple(card), []
    try:
        yield _watch.plans
    finally:
        _watch.card, _watch.plans = before


def _planning():
    return _watch.card


def card():
    """(chip, columns, rows, bytes of L1 per core for the buffers of one program) of the open card, or of the one that describe() plans for."""
    return _planning() or registry.backend().card()


def grid_key():
    there = _planning()
    return there[1:3] if there else registry.backend().grid()


def on_card(t):
    """Is this a tensor of the chosen backend. For a CPU tensor no backend is loaded. Inside describe() the tensors on the meta device count as such."""
    if _planning():
        return t.is_meta
    return t.device.type != "cpu" and t.device.type == registry.backend().DEVICE_TYPE


def fidelity(given=None, kernel=None):
    """Name of the fidelity to run in: `given`, or without it the one a stock operation would be queued in now (KTT_FIDELITY, kohakutt.numerics).
    Ask when the program is queued, as the stock operations do. A backward, and the recomputation of a checkpoint inside it, then take the setting that holds where backward() was called;
    that of the forward does not carry over (tests/card/card_fidelity.py). kernel: refuse a fidelity in which this group of kernels was not tested, see refused_in()."""
    name = given or registry.backend().fidelity()
    if name not in FIDELITY:
        raise ValueError(f"unknown fidelity {name}")
    why = kernel and refused_in(kernel, name)
    if why:
        raise Unsupported(why)
    return name


def refused_in(kernel, name):
    """Why this group of kernels (gemm, lora, lokr, attention, precise attention) does not run in a fidelity, or "". Every kernel checks its own. This is for code that computes a part with stock operations and has to know before."""
    return ops().refused_fidelity(kernel, name)


def rectangle(workers):
    """Usable logical worker coordinates -> (columns, rows). The layouts of this library only use a full rectangle starting at (0, 0). Holes are refused."""
    w = {tuple(v) for v in workers}
    gx, gy = max(x for x, _ in w) + 1, max(y for _, y in w) + 1
    if len(w) != len(list(workers)) or w != {(x, y) for x in range(gx) for y in range(gy)}:
        raise Unsupported(f"worker coordinates have holes or duplicates ({len(w)} of them, rectangle {gx}x{gy})")
    return gx, gy


def call(name, *args):
    """An operation that checks, plans and queues in C++. A call that the kernel cannot take comes back with the reason, and nothing was queued. A wrong call raises ValueError by itself."""
    there = _planning()
    out, plan, refused = getattr(ops(), name)(*args, " ".join(map(str, there)) if there else "")
    if refused:
        raise Unsupported(refused)
    if _watch.plans is not None:
        _watch.plans.append(Plan(*plan, [torch.empty(t.shape, dtype=t.dtype, device="meta") for t in out]))
    return out


def describe(kernel, *args, card, **options):
    """What kernel(*args, **options) would start, a list of Plan, or the exception it would raise. Needs no card and starts nothing.
    card: as in card(), any chip and grid. The tensors are on the meta device, those stored as bfp8 with the dtype torch.float8_e4m3fn."""
    if not card:
        raise ValueError("describe() needs a card: chip, columns, rows and budget. Without one the kernel would run")
    with watch(card) as plans:
        kernel(*args, **options)
    return plans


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
    if _planning() and t.dtype == torch.float8_e4m3fn:
        return "bfp8"
    return registry.backend().storage_format(t) if on_card(t) and not t.is_meta else str(t.dtype)


def rows(shape):
    """Tile rows of [..., M, K] (each leading index padded separately)."""
    n = tiles(shape[-2]) if len(shape) > 1 else 1
    for v in shape[:-2]:
        n *= v
    return n
