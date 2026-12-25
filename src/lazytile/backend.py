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

import logging
import os
from collections.abc import Callable
from functools import partial

import torch

from lazytile import conv, dot

log = logging.getLogger(__name__)

COMPILERS: dict[str, Callable] = {}

# How a contraction inside a tile body lowers. `extern` is stock torch.compile: cuDNN or
# cuBLAS takes it and the fusion ends there. `unroll` rewrites it as a shifted sum, which
# fuses but drops the reuse, so it only pays on a narrow one. `dot` sends it to inductor's
# Triton template, which keeps the accumulator in registers and takes the epilogue.
# `auto` unrolls below `taps` and templates the rest, falling back to `extern` on a card
# with no template.
CONTRACT = ("auto", "extern", "dot", "unroll")
ALL = 1 << 30  # a tap limit no convolution reaches


def compiler(name: str):
    def deco(fn):
        COMPILERS[name] = fn
        return fn

    return deco


@compiler("torch")
def _torch(fn, **opts):
    return fn


def _fused_conv(gm, inputs, limit: int):
    """Inductor, after `conv.rewrite` takes the narrow convolutions away from cuDNN."""
    from torch._inductor.compile_fx import compile_fx

    conv.rewrite(gm, limit)
    return compile_fx(gm, inputs)


@compiler("inductor")
def _inductor(fn, **opts):
    # Every tile body compiles through the same `kernel.into` wrapper, so dynamo counts
    # every kernel in the process against one code object. At the stock limit of 8 the
    # ninth kernel drops to eager with a warning and no error, which reads as a 10x
    # slowdown in a benchmark rather than as a failure.
    from torch._dynamo import config as dc

    dc.cache_size_limit = max(dc.cache_size_limit, 64)
    dc.accumulated_cache_size_limit = max(dc.accumulated_cache_size_limit, 512)

    # dynamic=False: a field sweep runs one fixed tile shape many times, so specializing
    # beats recompiling on the ragged last tile.
    dynamic = opts.pop("dynamic", False)
    how = opts.pop("contract", "auto")
    arch = opts.pop("arch", None)
    taps = opts.pop("taps", conv.TAPS)
    if how not in CONTRACT:
        raise ValueError(f"contract={how!r}, expected one of {CONTRACT}")

    limit = {"extern": 0, "dot": 0, "unroll": ALL, "auto": taps}[how]
    if limit:
        opts.setdefault("backend", partial(_fused_conv, limit=limit))
    run = torch.compile(fn, dynamic=dynamic, **opts)

    if how in ("dot", "auto"):
        from torch._inductor import config as ic

        try:
            # patch rather than set: the config applies while this body compiles and
            # runs, so a process mixing kernels keeps one contract per kernel.
            run = ic.patch(dot.settings(arch=arch))(run)
        except NotImplementedError:
            if how == "dot":
                raise
            log.debug("no triton contraction template here, leaving contractions extern")
    return run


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
