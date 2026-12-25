"""lazyTile: fields that carry a recipe instead of a tensor, swept in tiles.

    from lazytile import field, tile_kernel

    class Grid:
        @field(lazy=True)
        def speed(g):
            return torch.sqrt(g.u * g.u + g.v * g.v)

        @field(lazy=True)
        def energy(g):
            return 0.5 * g.rho * g.speed**2

    g.energy[0:256]      # that strip only
    g.energy.tensor()    # the whole grid, in tiles

A lazy field never occupies HBM: reading one runs its recipe on the crop in hand, and a
recipe that reads another lazy field runs that one inline. `@tile_kernel` sweeps a body
over the grid and picks the backend that turns it into device code -- `torch`,
`inductor` (the default on CUDA, which fuses the chain into one Triton kernel and
differentiates it), or `helion`. Autograd rides through every backend that supports it;
`grad=False` turns it off for a sweep.
"""

from lazytile.backend import COMPILERS, compiler, default
from lazytile.bind import Bound, crop, grid, tensors
from lazytile.field import LazyField, field
from lazytile.kernel import TILE, Tile, device_fn, steps, sweep, tile_kernel, tiled
from lazytile.looped import tile_looped

__all__ = [
    "COMPILERS",
    "TILE",
    "Bound",
    "LazyField",
    "Tile",
    "compiler",
    "crop",
    "default",
    "device_fn",
    "field",
    "grid",
    "steps",
    "sweep",
    "tensors",
    "tile_kernel",
    "tile_looped",
    "tiled",
]
