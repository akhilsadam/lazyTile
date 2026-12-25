"""`@tile_looped`: several steps of a time loop inside one tile.

A `@tile_kernel` sweep crosses HBM once per step. The field does not fit in cache, so
every step reads the state and writes it back, and the step is bandwidth-bound whatever
the arithmetic costs: a 3072x3072 leapfrog moves 113 MB per step and a Quadro T2000
gives 96 GB/s, which is the 1.18 ms it takes. Tiling alone cannot change that number,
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

What this reaches, on that card: 0.84 ms against 1.18 at `tile=(256, 256), loops=8`, so
1.4x on 5.6x fewer bytes. The two disagree because the pass stops being bandwidth-bound.
Inductor emits a kernel per step, so a pass launches `tiles * loops` of them and the
per-kernel fixed cost floors the step near 0.4 ms whatever `loops` is. One kernel per
pass, holding the tile in SMEM across every step, is what would collect the rest; that
is a Triton or Gluon body behind this decorator, not a change to this path.
"""

from __future__ import annotations

from functools import wraps

from lazytile.bind import HELD, grid, rebind, take
from lazytile.kernel import TILE, Tile, many, tile_kernel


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
    **opts,
):
    """Decorate a step body `fn(obj)` returning the next value of every field in `buf`.

    A call advances the state `loops` steps and swaps each `buf` pair, so a time loop
    runs `steps // loops` calls. `graph=True` captures the sweep, which a tile small
    enough to stay in cache needs: without it the per-tile CPU costs more than the HBM
    traffic the loop saves.
    """
    keys = tuple(buf)
    scratch = tuple(v for v in buf.values() if v not in buf)
    rank = 1 if isinstance(tile, int) else len(tile)

    def deco(body):
        step = unrolled(body, loops, halo, keys, scratch, rank)
        k = tile_kernel(tile=tile, halo=loops * halo, graph=graph, grad=grad, **opts)(step)

        @wraps(body)
        def run(obj, **kw):
            k(obj, out=tuple(getattr(obj, buf[name]) for name in keys), **kw)
            for a, z in buf.items():
                va, vz = getattr(obj, a), getattr(obj, z)
                setattr(obj, a, vz)
                setattr(obj, z, va)
            return tuple(getattr(obj, name) for name in keys)

        run.kernel = k
        run.body = body
        run.loops = loops
        return run

    return deco


__all__ = ["TILE", "best", "tile_looped", "traffic", "unrolled"]
