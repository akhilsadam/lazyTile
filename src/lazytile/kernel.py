"""`@tile_kernel`: run a body over a field in tiles, on a chosen backend.

The body takes the object holding the fields and returns one tensor, or a tuple of them
where one pass computes several. `tile_kernel` sweeps the grid and hands each tile's
crop to the compiled body, which writes into that tile's slice of each output: peak
memory holds the outputs alone rather than every intermediate field. A lazy field the
body reads runs inline on the same crop and never reaches HBM.

The crop happens outside the traced body, so the compiled graph sees plain tensors of
one shape and compiles once for the sweep, plus once for a ragged last tile, rather
than once per tile.

`tile=` takes either a budget in elements or a side per axis; see `steps`.
`halo=` sweeps the interior and crops each tile wide, for a body that reads neighbours.
`out=` writes into buffers the caller owns, which a time loop ping-pongs between.
`region=` runs one tile and returns it, for a caller that works a patch at a time.
`graph=` captures the sweep as a CUDA graph, which pays once the tiles are many.
`grad=` forces autograd on or off; left alone, the body follows the ambient mode.
`contract=` picks how a matmul or convolution in the body lowers; see `backend.CONTRACT`.
A backend that raises falls back to plain torch and logs once.
"""

from __future__ import annotations

import logging
from functools import wraps
from itertools import product

import torch

from lazytile.backend import build, default
from lazytile.bind import crop, grid, take
from lazytile.replay import Replay, addrs

log = logging.getLogger(__name__)

TILE = 1 << 22  # elements per tile: 16 MiB of fp32, so a few live fields stay in L2

Tile = int | tuple[int, ...]  # elements per tile, or elements per side


def rows(shape: tuple[int, ...], tile: int) -> int:
    """Leading-axis rows that fit in `tile` elements, at least one."""
    row = 1
    for d in shape[1:]:
        row *= d
    return max(1, tile // max(row, 1))


def steps(shape: tuple[int, ...], tile: Tile) -> tuple[int, ...]:
    """Tile side per axis, and with it the rank of the sweep.

    An `int` is a budget in elements and cuts the leading axis alone: the rest of a row
    is contiguous, so splitting it buys no locality and costs a strided store. A tuple
    gives a side per axis and sets the rank -- `(256, 256)` sweeps a 2D grid in squares,
    `(64, 64, 64)` a 3D one in cubes, `(256,)` is an explicit 1D sweep. Fewer entries
    than the grid has axes leaves the trailing axes whole, which is what a stencil over
    a field of vectors wants.
    """
    if isinstance(tile, int):
        return (rows(shape, tile),)
    if len(tile) > len(shape):
        raise ValueError(f"tile {tile} has more axes than the grid {shape}")
    return tuple(tile)


def tiles(n: int, step: int):
    for i in range(0, n, step):
        yield slice(i, min(i + step, n))


def blocks(shape: tuple[int, ...], side: tuple[int, ...]):
    """One index tuple per tile, covering the grid."""
    # strict=False: `side` stops at the swept axes, and the trailing ones stay whole.
    return product(*(tiles(n, s) for n, s in zip(shape, side, strict=False)))


def _call(fn, obj, args, kw, grad):
    if grad is None:
        return fn(obj, *args, **kw)
    with torch.set_grad_enabled(grad):
        return fn(obj, *args, **kw)


def many(p) -> tuple[torch.Tensor, ...]:
    """A body's return as a tuple, whether it returned one tensor or several."""
    return p if isinstance(p, tuple) else (p,)


def into(body):
    """`body` writing into destinations rather than returning fresh tensors.

    Inductor fuses the `copy_` into the kernel's own store, so a tile allocates nothing:
    the sweep writes each tile once, where assembling returned tiles writes them twice.
    """

    @wraps(body)
    def write(obj, dest, *args, **kw):
        for d, v in zip(dest, many(body(obj, *args, **kw)), strict=True):
            d.copy_(v)
        return dest

    return write


def shift(idx, by: int):
    """`idx` moved `by` cells along every axis."""
    return tuple(slice(s.start + by, s.stop + by) for s in idx)


def grown(idx, halo: int):
    """`idx` widened by `halo` cells on both sides.

    A tile reads a ring of `halo` cells around what it writes, so the crop the body sees
    spans `2*halo` more cells per axis than the tile. The sweep covers the interior
    alone, so a widened crop never runs off the field and no tile takes a boundary case.
    """
    return tuple(slice(s.start, s.stop + 2 * halo) for s in idx)


def whole(t: torch.Tensor, shape: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """The whole-field shape behind a tile the body returned.

    A tile aligns to the grid from the right, the way a stored field does, so the dims
    the sweep scales start at `t.ndim - len(shape)`. The probe ran one grid cell per
    swept axis, so each of those dims counts the output's cells per grid cell: a body
    that holds the resolution returns 1 and the field is the grid. Batch and channel
    axes lead the grid's and carry through.
    """
    off = t.ndim - len(shape)
    out = list(t.shape)
    for i in range(rank):
        if 0 <= off + i < t.ndim:
            out[off + i] *= shape[i]
    return tuple(out)


def shell(body, obj, args, kw, shape: tuple[int, ...], rank: int, halo: int = 0):
    """The output buffers, sized from a one-cell probe through the uncompiled body, and
    whether the body returned a bare tensor.

    The probe beats compiling a second variant of the body just to learn what it
    returns. A halo sweep leaves the ring untouched, so the buffer starts at zero and
    the ring reads as a Dirichlet boundary.
    """
    with torch.no_grad():
        p = body(crop(obj, (slice(0, 1 + 2 * halo),) * rank, shape), *args, **kw)
    out = many(p)
    if not all(isinstance(t, torch.Tensor) for t in out):
        name = getattr(body, "__name__", body)
        raise TypeError(f"{name} must return a tensor per tile, or a tuple of them")
    make = torch.zeros if halo else torch.empty
    buf = tuple(make(whole(t, shape, rank), dtype=t.dtype, device=t.device) for t in out)
    return buf, not isinstance(p, tuple)


def sweep(fn, body, obj, args=(), kw=None, grad=None, tile: Tile = TILE, halo=0, out=None):
    """Run `fn`, the destination form of `body`, over every tile of `obj`'s grid."""
    kw = kw or {}
    shape = grid(obj)
    side = steps(shape, tile)
    rank = len(side)
    if out is None:
        out, bare = shell(body, obj, args, kw, shape, rank, halo)
    else:
        out, bare = many(out), not isinstance(out, tuple)
    for idx in blocks(tuple(n - 2 * halo for n in shape[:rank]), side):
        dest = tuple(take(o, shift(idx, halo), shape) for o in out)
        _call(fn, crop(obj, grown(idx, halo), shape), (dest, *args), kw, grad)
    return out[0] if bare else out


def tiled(obj, tile: Tile = TILE):
    """Each tile of `obj`'s grid as a `Bound`, for a caller that reduces rather than
    assembles.

    A reduction has no tile-shaped output for `sweep` to write into, so it accumulates its
    own partials: `for b in tiled(g): acc += b.energy.sum()` costs one tile, where
    `g.energy.tensor().sum()` costs the whole field first.
    """
    shape = grid(obj)
    for idx in blocks(shape, steps(shape, tile)):
        yield crop(obj, idx, shape)


def tile_kernel(
    fn=None,
    *,
    backend: str | None = None,
    tile: Tile = TILE,
    halo=0,
    grad=None,
    graph: bool = False,
    **opts,
):
    """Decorate a body `fn(obj, *args)` returning a tensor over the grid, or a tuple of
    them; the call hands back whichever shape the body returned.

    A call takes `out=` to write into buffers it already holds, which skips both the
    probe and the allocation -- what a time loop wants, stepping between two fields.

    `graph=True` captures the sweep and replays it, which pays where the tile count is
    high enough for the per-tile CPU to show; it needs `out=`, because a capture fixes
    the addresses it writes. See `replay.Replay`.
    """

    def deco(body):
        name = backend or default()

        @wraps(body)
        def run(obj, *args, region=None, out=None, **kw):
            fn_ = run.compiled
            # A region indexes the grid, so it crops like a tile: a field stored at
            # another resolution follows it, and the crop reports the extent as its own
            # grid rather than letting the sweep run off the end of it.
            target = crop(obj, region, grid(obj)) if region is not None else obj
            if run.replay is not None and out is None:
                raise ValueError(f"{body.__name__}: graph=True needs out=, to capture against")
            try:
                if run.replay is None:
                    return sweep(fn_, body, target, args, kw, grad, tile, halo, out)
                run.replay(
                    lambda: sweep(fn_, body, target, args, kw, grad, tile, halo, out),
                    addrs(target, many(out)),
                )
                return out
            except Exception:
                if fn_ is run.plain:
                    raise
                log.warning(
                    "%s: %s backend failed, running torch", body.__name__, name, exc_info=True
                )
                run.compiled = run.plain
                return run(obj, *args, region=region, out=out, **kw)

        run.plain = into(body)
        run.compiled = build(run.plain, name, opts)
        run.replay = Replay() if graph else None
        run.backend = name
        run.body = body
        return run

    return deco(fn) if callable(fn) else deco


def device_fn(fn):
    """A helper a kernel body calls. Python inlines it, so every backend sees one graph;
    the marker exists so a backend that needs its own decorator can find it."""
    fn.__lazytile_device__ = True
    return fn
