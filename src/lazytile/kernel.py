"""`@tile_kernel`: run a body over a field in tiles, on a chosen backend.

The body takes the object holding the fields and returns one tensor. `tile_kernel`
sweeps the grid and hands each tile's crop to the compiled body, which writes into that
tile's slice of the output: peak memory holds the output alone rather than every
intermediate field. A lazy field the body reads runs inline on the same crop and never
reaches HBM.

The crop happens outside the traced body, so the compiled graph sees plain tensors of
one shape and compiles once for the sweep, plus once for a ragged last tile, rather
than once per tile.

`tile=` takes either a budget in elements or a side per axis; see `steps`.
`region=` runs one tile and returns it, for a caller that works a patch at a time.
`grad=` forces autograd on or off; left alone, the body follows the ambient mode.
A backend that raises falls back to plain torch and logs once.
"""

from __future__ import annotations

import logging
from functools import wraps
from itertools import product

import torch

from lazytile.backend import build, default
from lazytile.bind import crop, grid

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
    return product(*(tiles(n, s) for n, s in zip(shape, side)))


def _call(fn, obj, args, kw, grad):
    if grad is None:
        return fn(obj, *args, **kw)
    with torch.set_grad_enabled(grad):
        return fn(obj, *args, **kw)


def into(body):
    """`body` writing into a destination rather than returning a fresh tensor.

    Inductor fuses the `copy_` into the kernel's own store, so a tile allocates nothing:
    the sweep writes each tile once, where assembling returned tiles writes them twice.
    """

    @wraps(body)
    def write(obj, dest, *args, **kw):
        dest.copy_(body(obj, *args, **kw))
        return dest

    return write


def shell(body, obj, args, kw, shape: tuple[int, ...], rank: int) -> torch.Tensor:
    """The output buffer, sized from a one-cell probe through the uncompiled body.

    The probe beats compiling a second variant of the body just to learn what it
    returns. The grid sizes the swept axes and the body sizes the rest, so a body that
    maps each cell to a vector still gets a buffer that fits.
    """
    with torch.no_grad():
        p = body(crop(obj, (slice(0, 1),) * rank), *args, **kw)
    if not isinstance(p, torch.Tensor):
        raise TypeError(f"{getattr(body, '__name__', body)} must return one tensor per tile")
    return torch.empty((*shape[:rank], *p.shape[rank:]), dtype=p.dtype, device=p.device)


def sweep(fn, body, obj, args=(), kw=None, grad=None, tile: Tile = TILE):
    """Run `fn`, the destination form of `body`, over every tile of `obj`'s grid."""
    kw = kw or {}
    shape = grid(obj)
    side = steps(shape, tile)
    out = shell(body, obj, args, kw, shape, len(side))
    for idx in blocks(shape, side):
        _call(fn, crop(obj, idx), (out[idx], *args), kw, grad)
    return out


def tiled(obj, tile: Tile = TILE):
    """Each tile of `obj`'s grid as a `Bound`, for a caller that reduces rather than
    assembles.

    A reduction has no tile-shaped output for `sweep` to write into, so it accumulates its
    own partials: `for b in tiled(g): acc += b.energy.sum()` costs one tile, where
    `g.energy.tensor().sum()` costs the whole field first.
    """
    shape = grid(obj)
    for idx in blocks(shape, steps(shape, tile)):
        yield crop(obj, idx)


def tile_kernel(fn=None, *, backend: str | None = None, tile: Tile = TILE, grad=None, **opts):
    """Decorate a body `fn(obj, *args)` that returns one tensor over the grid."""

    def deco(body):
        name = backend or default()

        @wraps(body)
        def run(obj, *args, region=None, **kw):
            fn_ = run.compiled
            try:
                target = crop(obj, region) if region is not None else obj
                return sweep(fn_, body, target, args, kw, grad, tile)
            except Exception:
                if fn_ is run.plain:
                    raise
                log.warning(
                    "%s: %s backend failed, running torch", body.__name__, name, exc_info=True
                )
                run.compiled = run.plain
                return run(obj, *args, region=region, **kw)

        run.plain = into(body)
        run.compiled = build(run.plain, name, opts)
        run.backend = name
        run.body = body
        return run

    return deco(fn) if callable(fn) else deco


def device_fn(fn):
    """A helper a kernel body calls. Python inlines it, so every backend sees one graph;
    the marker exists so a backend that needs its own decorator can find it."""
    fn.__lazytile_device__ = True
    return fn
