"""Backend selection. The environment variable P150A_KERNELS_BACKEND decides, and the default is kohakutt, which is also the only backend that exists today.

The choice is made on first use and holds until the process ends. Only the chosen backend is loaded. Nothing falls back to another backend or the CPU.
Errors are BackendError (RuntimeError), not Unsupported: in auto mode Unsupported means 'use the stock operation', which would hide a configuration mistake."""
import importlib
import os

ENV, DEFAULT = "P150A_KERNELS_BACKEND", "kohakutt"
KNOWN = {"kohakutt": __package__ + ".kohakutt"}  # name -> module
PLANNED = {"tt_crank": "not supported yet. See backends/tt_crank/README.md"}
_active = None  # (name, module)


class BackendError(RuntimeError):
    """The backend setting is wrong or the chosen backend cannot be used."""


def backend():
    """The chosen backend module."""
    global _active
    want = os.environ.get(ENV) or DEFAULT
    if _active is None:
        if want not in KNOWN:
            raise BackendError(f"{ENV}={want}: {PLANNED.get(want, 'unknown backend')} (available: {', '.join(KNOWN)})")
        _active = want, importlib.import_module(KNOWN[want])
    elif want != _active[0]:
        raise BackendError(f"{ENV}={want}: this process already started with {_active[0]}. Change it in a new process")
    return _active[1]


def name():
    backend()
    return _active[0]


def require(want):
    """Called by code that exists only in the `want` backend, at the place where it runs."""
    if name() != want:
        raise BackendError(f"this code is only for {want}, but the chosen backend is {name()}")
