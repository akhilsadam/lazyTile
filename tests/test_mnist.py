"""A three-layer classifier swept in tiles of the coarsest feature map.

`PixelUnshuffle` changes the shape of the data without moving any of it across the
image: a 2x2 block of pixels becomes four channels of one cell. A tile of the 7x7 grid
the stack ends on therefore owns a 4x4 patch of the 28x28 input, and `net.grid` plus the
crop's rescaling is all lazyTile needs to follow the stack down -- the body reads
`net.x` at 28x28 and gets the patch belonging to the tile it writes. The body is the
stock `nn.Sequential`, so the sweep is a drop-in.

`contract=` picks how the convolutions lower and the table reports each. `extern`
hands every one to cuDNN, which runs a real GEMM and ends the fusion at each layer.
`unroll` rewrites each as a sum over its receptive field, which fuses the whole stack
into one kernel and pays `Cout` times the input traffic to do it. `dot` sends them to a
Triton template, which keeps both. `auto` unrolls below `conv.TAPS` and templates the
rest. The two widths the table runs sit either side of that gate, and `gemm.tile` marks
the tile below which the GEMM stops filling the card.

The weights live in submodules, so they sit in `_parameters` rather than in the instance
dict and the crop never sees them. The image is a plain attribute, so it is the one
tensor that crops.

`python tests/test_mnist.py` prints the table; pytest checks both paths against eager
and asserts what each one lowers to.
"""

from __future__ import annotations

import torch
from bench import DEV, peak, timed
from torch import nn

from lazytile import gemm, tile_kernel
from lazytile.fusion import traffic

B = 512
GRID = (7, 7)
TILES = ((1, 1), (1, 7), (7, 7))  # cells per tile: 1, 7, 49
NARROW, WIDE = 16, 64  # first-layer channels; the second layer sees 4x that in
MODES = ("extern", "auto", "dot", "unroll")


class Net(nn.Module):
    """28x28 -> 7x7 features -> 10 logits, with the feature stack as a tile body.

    `c` sets the first layer's output channels, so the second layer contracts `4*c`:
    narrow enough and the contraction unrolls into the surrounding pointwise ops, wide
    enough and it is a GEMM worth handing to cuDNN.
    """

    def __init__(self, batch: int = B, c: int = WIDE, bias: bool = True, dev=DEV):
        super().__init__()
        self.grid = GRID  # the resolution the sweep runs at: the stack's coarsest
        self.stack = nn.Sequential(
            nn.PixelUnshuffle(2),  # (B, 4, 14, 14)
            nn.Conv2d(4, c, 1, bias=bias),
            nn.ReLU(),
            nn.PixelUnshuffle(2),  # (B, 4c, 7, 7)
            nn.Conv2d(4 * c, 2 * c, 1, bias=bias),
            nn.ReLU(),
        ).to(dev)
        self.head = nn.Linear(2 * c * 49, 10, device=dev)
        self.x = torch.randn(batch, 1, 28, 28, device=dev)


def features(net):
    return net.stack(net.x)


def logits(net, feat):
    """The head contracts the whole image, so it sits outside the sweep: no tile holds
    the rows it reduces."""
    return net.head(feat.flatten(1))


def kernel(tile, contract):
    return tile_kernel(tile=tile, contract=contract)(features)


def row(name: str, rows: int, run, t=None):
    tail = f"{len(t.kernels):>9}{t.externs:>8}{t.buffers:>6}" if t else ""
    print(f"{name:<22}{rows:>8}{timed(run):>9.3f}{peak(run):>10.1f}{tail}")


@torch.no_grad()
def table(net, batch: int, pick):
    head = f"{'run':<22}{'rows':>8}{'ms':>9}{'peak MB':>10}{'kernels':>9}{'extern':>8}{'buf':>6}"
    print(head)
    comp = torch.compile(features, dynamic=False)
    row("eager", batch * 49, lambda: features(net))
    row("compile", batch * 49, lambda: comp(net))
    for mode in MODES:
        for tile in TILES:
            k = kernel(tile, mode)
            name = mode + f" {tile}" + (" *" if tile == pick else "")
            row(name, batch * tile[0] * tile[1], lambda k=k: k(net), traffic(k, net, tile=tile))


def report(batch: int = B):
    want = gemm.tile(batch)
    # The marked tile is the one the sizer asks for: the fewest cells whose GEMM still
    # fills the card.
    pick = min(TILES, key=lambda t: (t[0] * t[1] < want, t[0] * t[1]))
    print(f"batch {batch}, 28x28 -> 7x7, one forward pass")
    print(f"a GEMM fills this card at {gemm.rows()} rows, so {want} cells per tile")
    for c in (NARROW, WIDE):
        torch.manual_seed(0)
        print(f"\nchannels 4 -> {c}, {4 * c} -> {2 * c}\n")
        table(Net(batch, c), batch, pick)


@torch.no_grad()
def test_a_sweep_matches_eager_through_pixel_unshuffle():
    """A 1x1 tile reads a 4x4 patch of the image, so the crop has to rescale by the
    ratio the two shuffles introduce. The unrolled convolution has to match cuDNN as
    well, which is the tighter check of the two."""
    torch.manual_seed(0)
    net = Net(8)
    want = features(net)
    for mode in MODES:
        for tile in TILES:
            got = kernel(tile, mode)(net)
            assert got.shape == want.shape, (mode, tile, got.shape)
            assert torch.allclose(got, want, atol=1e-5), (mode, tile)
    assert logits(net, want).shape == (8, 10)


@torch.no_grad()
def test_only_the_extern_contract_lets_the_tile_reach_hbm():
    """Unrolled and bias-free, the stack is two shuffles, two reductions and two relus
    with nothing reaching HBM: one kernel, one store, and the tile writes straight into
    the output.

    A bias costs one more kernel and one buffer. The second layer re-reads the first
    layer's output cell by cell, and the extra add pushes recomputing it past inductor's
    threshold, so inductor realizes it -- a scheduling call, not a barrier, since no
    convolution leaves Triton either way.

    `unroll`, `dot` and `auto` differ in how they spend the tile, never in whether they
    leave it: only `extern` hands a convolution to cuDNN, and cuDNN can only take a
    tensor that has an address.
    """
    if DEV != "cuda":
        return
    torch.manual_seed(0)
    bare = traffic(kernel((1, 1), "unroll"), Net(8, 4, bias=False), tile=(1, 1))
    assert len(bare.kernels) == 1, bare
    assert bare.stores == 1, bare
    assert bare.buffers == 0, bare
    biased = traffic(kernel((1, 1), "unroll"), Net(8, 4), tile=(1, 1))
    assert biased.buffers == 1, biased

    for mode in ("unroll", "dot", "auto"):
        for c in (4, WIDE):  # 64 and 32768 taps, either side of the gate
            t = traffic(kernel((1, 1), mode), Net(8, c), tile=(1, 1))
            assert t.externs == 0, (mode, c, t)
    off = traffic(kernel((1, 1), "extern"), Net(8, 4), tile=(1, 1))
    assert off.externs == 2, off


def test_the_gemm_tile_tracks_the_card():
    """More SMs means a wider GEMM before the card is full, and a bigger batch means
    fewer cells to reach it."""
    assert gemm.tile(1) == gemm.rows()
    assert gemm.tile(gemm.rows()) == 1
    assert gemm.tile(1 << 20) == 1  # never below one cell


if __name__ == "__main__":
    report()
