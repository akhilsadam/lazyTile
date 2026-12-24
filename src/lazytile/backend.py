"""Backends: how a kernel body turns into device code.

`torch` runs the body as written, which is also where a failed compile lands. `inductor`
hands it to `torch.compile`, which fuses a pointwise chain into one Triton kernel, keeps
the intermediates in registers, and differentiates the result. `helion` expects a body
written with `hl.tile` and compiles it through Helion, whose own backends reach Triton,
CuTe DSL, TileIR and Gluon, so the deep end stays reachable without lazytile pinning a
Triton version.

A body written in Warp or in hand-written CUDA arrives as a plain python function that
calls it; lazytile sweeps and slices around that body and never translates between
dialects.

`LAZYTILE_BACKEND` overrides the default for a whole process.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

COMPILERS: dict[str, Callable] = {}


def compiler(name: str):
    def deco(fn):
        COMPILERS[name] = fn
        return fn

    return deco


@compiler("torch")
def _torch(fn, **opts):
    return fn


@compiler("inductor")
def _inductor(fn, **opts):
    # dynamic=False: a field sweep runs one fixed tile shape many times, so specializing
    # beats recompiling on the ragged last tile.
    return torch.compile(fn, dynamic=opts.pop("dynamic", False), **opts)


@compiler("helion")
def _helion(fn, **opts):
    import helion

    return helion.kernel(fn, **opts)


def default() -> str:
    env = os.environ.get("LAZYTILE_BACKEND")
    if env:
        return env
    return "inductor" if torch.cuda.is_available() else "torch"


_cache: dict[tuple, Callable] = {}


def build(fn: Callable, name: str, opts: dict) -> Callable:
    """Compiled `fn`, memoized, so a decorated body compiles once per process."""
    key = (fn, name, tuple(sorted(opts.items())))
    if key not in _cache:
        _cache[key] = COMPILERS[name](fn, **opts)
    return _cache[key]
