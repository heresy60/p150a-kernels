"""Shared p150a kernels. C++ (host) and device kernels do the computing; this side only passes tensors, checks inputs and hooks up autograd.

mode: "reference" = device operations with the same meaning, "strict" = dedicated kernel only (raises if it cannot), "auto" = dedicated kernel only for shapes that passed the check.
The short names (p150a_kernels.lokr and so on) point to the modules in the table below. They are loaded on first use."""
import importlib

from .ops import Unsupported, explain, multi_gemm, reset_stats, stats, sum_gemm, tile_map_gemm  # noqa: F401

__version__ = "0.4.1"

SHORT = {"lokr": "autograd.lokr", "lora": "autograd.lora", "retile": "backends.kohakutt.tiles.retile", "addcast": "backends.kohakutt.tiles.addcast",
         "rotate": "backends.kohakutt.tiles.rotate", "core": "runtime.launch", "auto": "runtime.auto", "tune": "runtime.tune", "cases": "selftest"}


def __getattr__(name):
    if name in SHORT:
        return importlib.import_module("." + SHORT[name], __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
