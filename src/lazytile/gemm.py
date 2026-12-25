"""The tile size below which a convolution stops being worth a GEMM.

A convolution over a tile is an implicit GEMM of `batch * cells` rows against the
weights. Below one SM-resident tile of rows per SM the card runs half empty and the
sweep pays a launch per layer per tile for work that does not fill it; above it the
curve flattens and the tile size becomes a memory question, which `tile_kernel`'s
element budget already answers. `tile` reports that floor in grid cells:

    tile_kernel(tile=max(gemm.tile(batch), budget))

Measured on tests/test_mnist.py, batch 512, Quadro T2000, where the floor is 4 cells: a
1-cell tile runs the stack in 19.4 ms, a 7-cell tile in 3.16, a 14-cell tile in 1.77 and
the whole 49-cell grid in 1.04. The cliff is below the floor; past it each doubling buys
back launch overhead alone.
"""

from __future__ import annotations

import torch

ROWS = 128  # rows of one SM-resident GEMM tile, the step cuDNN and cuBLAS schedule in


def rows(dev=None) -> int:
    """GEMM rows that fill the card once, one SM-resident tile per SM."""
    if not torch.cuda.is_available():
        return 1 << 14  # no GEMM scheduler to match; keep tiles cache-sized
    return torch.cuda.get_device_properties(dev).multi_processor_count * ROWS


def tile(batch: int, dev=None) -> int:
    """Grid cells per tile at which one tile's convolution fills the card."""
    return max(1, rows(dev) // max(batch, 1))
