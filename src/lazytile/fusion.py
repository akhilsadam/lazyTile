"""Counting what a compiled body moves through HBM.

A chain of lazy fields stays in registers only where the backend fuses the whole chain into
one kernel. `traffic` reads the Triton the `inductor` backend emits and counts the loads,
the stores and the buffers it allocates, so a body asserts the property rather than assumes
it: `loads` equals the stored tensors the recipe touches and `stores` equals 1 where every
intermediate stayed in a register.

A non-pointwise op ends a fusion. An FFT, a matmul, a sort or a cross-tile reduction reads a
whole tensor, so whatever feeds it materializes and `stores` climbs. `externs` counts the ops
that leave Triton altogether for cuDNN or cuBLAS, which end a fusion whatever they cost.
Backward adds nothing: inductor recomputes a pointwise chain from the inputs instead of
saving it.

`run_and_get_triton_code` is a torch internal. It moves between releases, and this module is
the only thing lazyTile builds on it -- a sweep never calls it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from torch._inductor.utils import run_and_get_triton_code

from lazytile.backend import build
from lazytile.bind import crop, grid, take
from lazytile.kernel import TILE, Tile, blocks, grown, into, shell, shift, steps

KERNEL = re.compile(r"^def (triton_\w+)", re.M)


@dataclass(frozen=True)
class Traffic:
    """What one compiled body costs in memory ops, and the Triton it came from."""

    kernels: tuple[str, ...]
    loads: int
    stores: int
    buffers: int
    externs: int
    code: str

    def __repr__(self) -> str:
        return (
            f"Traffic(kernels={len(self.kernels)}, loads={self.loads}, "
            f"stores={self.stores}, buffers={self.buffers}, externs={self.externs})"
        )


def traffic(kernel, obj, *args, region=slice(None), tile: Tile = TILE, halo=0, **kw) -> Traffic:
    """One tile of `kernel` over `region` of `obj`, reported as memory traffic.

    Pass a `@tile_kernel` or a plain body; a body compiles here on the `inductor` backend.
    `tile` and `halo` have to match the sweep being measured, since they set the shapes
    the body sees and with them the code it compiles to.
    """
    body = getattr(kernel, "body", kernel)
    fn = getattr(kernel, "compiled", None)
    if fn is None or fn is getattr(kernel, "plain", None):
        fn = build(into(body), "inductor", {})
    b = crop(obj, region, grid(obj))
    shape = grid(b)
    side = steps(shape, tile)
    out, _ = shell(body, b, args, kw, shape, len(side), halo)
    idx = next(iter(blocks(tuple(n - 2 * halo for n in shape[: len(side)]), side)))
    dest = tuple(take(o, shift(idx, halo), shape) for o in out)
    code = run_and_get_triton_code(fn, crop(b, grown(idx, halo), shape), dest, *args, **kw)
    return Traffic(
        kernels=tuple(KERNEL.findall(code)),
        loads=code.count("tl.load("),
        stores=code.count("tl.store("),
        buffers=code.count("empty_strided_cuda("),
        externs=code.count("extern_kernels."),
        code=code,
    )
