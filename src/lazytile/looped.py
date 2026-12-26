"""`@tile_looped`: several steps of a time loop inside one tile.

A `@tile_kernel` sweep crosses HBM once per step. The field does not fit in cache, so
every step reads the state and writes it back, and the step is bandwidth-bound whatever
the arithmetic costs: a 3072x3072 leapfrog moves 113 MB per step and a Quadro T2000
gives 98 GB/s, which is the 1.15 ms it takes. Tiling alone cannot change that number,
because the tile still enters and leaves HBM once per step.

`tile_looped` runs `loops` steps before the tile leaves the kernel. The state between
steps is tile-sized, so it stays in cache, and the field crosses HBM once per `loops`
steps rather than once per step.

The tile pays for it in halo. A `halo`-cell stencil run `loops` times reads
`loops * halo` cells beyond what it writes, so the crop grows by that much per side and
the cone shrinks by `halo` each step. Bytes per step come to
`(2*(T + 2*loops*halo)**2 + 2*T**2) / loops` against `3*T**2` for a single-step sweep,
in cells of a square tile of side `T`; `traffic` spells it. Raising `loops` cuts the
first term and widens the halo, so the ratio bottoms out and climbs again.

`buf` names the ping-pong. Each key is a state field the body returns, each value the
HBM array the sweep writes it into, and the two swap after the pass so the next one
reads what this one wrote. `buf={"u": "u"}` writes in place, which holds only where the
body reads no neighbour of `u` -- otherwise one tile overwrites the halo another is
about to read.

The body maps the whole state to the next state: it returns one tensor per `buf` key, in
order, each `halo` cells smaller per side than what it read. Every other field the tile
holds shrinks alongside, so a spatially varying coefficient follows the cone without the
body saying anything about it.

The field has to carry a `loops * halo` ghost frame rather than a one-cell one. The
sweep never writes the frame, so it keeps the value it was built with and the fused loop
meets the same Dirichlet wall a single-step sweep does. A one-cell frame would leave the
next `loops - 1` rings unwritten and frozen.

Two paths run that loop. `smem` emits one Triton kernel for the whole pass, which holds
the state between steps in the SM where the tile was always meant to sit; `smem.fuse`
builds it and `trace` records the body it runs. The unrolled path hands the body to
inductor `loops` times over, which emits a kernel per step: a kernel boundary
invalidates L1 and shared memory, so the state lands in HBM and L2 carries the reuse.
It also launches `tiles * loops` kernels a pass, and that fixed cost floors the step
near 0.4 ms whatever `loops` is.

On a 3072x3072 fp32 leapfrog, Quadro T2000: 1.154 ms a step for `torch.compile` writing
into the buffer, 0.822 unrolled at its best tile, 0.381 fused. `smem=True` takes the
fused path where the body records and falls back to the unrolled one where it does not,
so a body the record cannot spell keeps running at the old speed.
"""

from __future__ import annotations

import logging
from functools import wraps

from lazytile.bind import HELD, grid, rebind, take
from lazytile.kernel import TILE, Tile, many, tile_kernel
from lazytile.smem import WARPS, fuse
from lazytile.trace import Unsupported

log = logging.getLogger(__name__)


def traffic(tile: int, loops: int, halo: int = 1, rank: int = 2) -> float:
    """HBM bytes per step per written cell, against `3` for a single-step sweep.

    The sweep reads two state fields over the grown crop and writes two over the tile,
    so the count is per state field pair rather than per field.
    """
    grown = (tile + 2 * loops * halo) ** rank
    return (2 * grown + 2 * tile**rank) / (loops * tile**rank)


def best(loops: range, tile: int, halo: int = 1, rank: int = 2) -> int:
    """The `loops` that moves the fewest bytes for a given tile, where the halo starts
    costing more than the step it saves."""
    return min(loops, key=lambda n: traffic(tile, n, halo, rank))


def unrolled(body, loops: int, halo: int, keys: tuple[str, ...], drop: tuple[str, ...], rank: int):
    """`body` run `loops` times over one tile, the state carried in the tile.

    Each pass rebinds the state, so the body reads `g.u` and gets the step it is on.
    What the body did not return shrinks by `halo` to stay aligned with what it did.
    """
    cut = (slice(halo, -halo),) * rank

    @wraps(body)
    def run(obj):
        # The scratch the sweep writes aliases its own destination, and the body never
        # reads it, so it leaves the tile before the first step rather than entering the
        # graph as an input that overlaps an output.
        b = rebind(obj, {}, drop)
        for _ in range(loops):
            new = dict(zip(keys, many(body(b)), strict=True))
            shape = grid(b)
            held = {
                k: take(v, cut, shape)
                for k, v in b.__dict__.items()
                if k not in HELD and k not in new
            }
            b = rebind(b, held | new)
        return tuple(b.__dict__[k] for k in keys)

    return run


def tile_looped(
    *,
    buf: dict[str, str],
    loops: int,
    halo: int = 1,
    tile: Tile = TILE,
    graph: bool = True,
    grad=None,
    smem: bool = True,
    block: int | None = None,
    warps: int = WARPS,
    **opts,
):
    """Decorate a step body `fn(obj)` returning the next value of every field in `buf`.

    A call advances the state `loops` steps and swaps each `buf` pair, so a time loop
    runs `steps // loops` calls.

    `smem=True` runs the pass as one Triton kernel holding the state in shared memory,
    and `block=` sets the side of the block it loads, which shared memory caps and
    `smem.side` picks by default. A body the record cannot spell falls back to the
    unrolled path, where `tile=` sets the tile and `graph=True` captures the sweep --
    without the capture the per-tile CPU costs more than the traffic the loop saves.
    """
    keys = tuple(buf)
    scratch = tuple(v for v in buf.values() if v not in buf)
    rank = 1 if isinstance(tile, int) else len(tile)
    # `tile` sizes the unrolled sweep, and an int there means a budget rather than one
    # axis, so it says nothing about how many axes the fused block spans. A tuple does.
    span = len(tile) if isinstance(tile, tuple) else None

    def deco(body):
        step = unrolled(body, loops, halo, keys, scratch, rank)
        k = tile_kernel(tile=tile, halo=loops * halo, graph=graph, grad=grad, **opts)(step)

        def unroll(obj, **kw):
            k(obj, out=tuple(getattr(obj, buf[name]) for name in keys), **kw)
            for a, z in buf.items():
                va, vz = getattr(obj, a), getattr(obj, z)
                setattr(obj, a, vz)
                setattr(obj, z, va)
            return tuple(getattr(obj, name) for name in keys)

        @wraps(body)
        def run(obj, **kw):
            # The record reads the state's shape, stride and dtype, so the kernel lowers
            # on the first pass rather than at decoration. Triton compiles it on the
            # launch after that, which is where a body that records but will not compile
            # fails -- before the kernel writes anything, so the fallback pass is the
            # first one the caller gets either way.
            if not run.smem or kw:
                return unroll(obj, **kw)
            if run.fused is not None:
                return run.fused(obj)
            try:
                run.fused = fuse(body, obj, buf, loops, halo, span, block, warps)
                return run.fused(obj)
            except Unsupported as e:
                log.info("%s: %s; running the unrolled loop", body.__name__, e)
            except Exception:
                log.warning("%s: the fused kernel failed, unrolling", body.__name__, exc_info=True)
            run.smem, run.fused = False, None
            return unroll(obj, **kw)

        run.kernel = k
        run.body = body
        run.loops = loops
        run.smem = smem
        run.fused = None
        return run

    return deco


__all__ = ["TILE", "best", "tile_looped", "traffic", "unrolled"]
