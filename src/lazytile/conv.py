"""Convolution written as arithmetic a tile can hold.

`nn.Conv2d` lowers to a cuDNN call. An extern kernel takes whole tensors, so a tile body
holding one breaks at every layer: the shuffles and activations around each convolution
fuse, the convolution itself does not, and each intermediate lands in HBM. The receptive
field of a tile is small, so the convolution over it is a sum of a few terms per output
cell -- `unrolled` writes it that way, inductor codegens it, and the stack lowers as one
kernel rather than as a chain of calls around buffers.

The sum has no data reuse, which is why `TAPS` bounds what the rewrite takes. A GEMM
reads each input once per block of output channels and holds it in registers; `unrolled`
gives every output channel its own reduction, so the input is re-read `Cout*kh*kw`
times. The amplification is the weight count, not the per-cell work, and it grows with
the output width the naive reading of "taps" leaves out. Above the gate, `dot` sends the
contraction to a Triton template, which keeps both the reuse and the fusion.

`rewrite` also leaves a strided, dilated, grouped or padded convolution alone: padding a
tile pads the seam between tiles rather than the edge of the field, which is what `halo`
is for, and the rest is arithmetic this module does not cover.

`rewrite` swaps the calls in a Dynamo graph, so a body keeps using the stock modules.
`@tile_kernel(contract=...)` chooses between this rewrite, the template and the extern.
"""

from __future__ import annotations

import logging

import torch

log = logging.getLogger(__name__)

CONV = (torch.conv2d, torch.nn.functional.conv2d)
DEFAULTS = (None, (1, 1), (0, 0), (1, 1), 1)  # bias, stride, padding, dilation, groups
# Filter taps, `Cin*Cout*kh*kw`, the rewrite will take. This counts the weights because
# the input re-read factor is `Cout*kh*kw`, so a convolution narrow in `Cin` and wide in
# `Cout` costs as much as the reverse. Measured on a Quadro T2000: 64 taps unroll to
# 0.59 ms against cuDNN's 0.76 (tests/test_mnist.py, batch 512), 2048 taps to 1.81
# against 0.72, 32768 taps to 7.50 against 2.83, and 12288 taps over a 512x512 field to
# 131 ms against 9.9 -- the 13x is the re-read, and it predicts from 64*67 MB per layer
# at 95 GB/s. The gate sits above the only measured win and well below the rest;
# `taps=<n>` moves it for a body that wants to.
TAPS = 256


def unrolled(x, w, bias=None):  # x (B, Cin, H, W), w (Cout, Cin, kh, kw)
    """`conv2d` as a sum of `kh*kw` shifted broadcast reductions.

    A shifted slice is a view and the product with `w` is a broadcast, so inductor reads
    the whole sum out of registers. `unfold` spells the same thing in one expression but
    codegens a materialized patch tensor, which costs a kernel and a buffer.

    Eager would materialize the (B, Cout, Cin, H', W') product per tap, so only the
    compiled path calls this.
    """
    kh, kw = w.shape[-2:]
    oh, ow = x.shape[-2] - kh + 1, x.shape[-1] - kw + 1
    y = sum(
        (x[:, None, :, i : i + oh, j : j + ow] * w[None, :, :, i, j, None, None]).sum(2)
        for i in range(kh)
        for j in range(kw)
    )
    return y if bias is None else y + bias[:, None, None]


def seq(v):
    """`v` as a tuple, since conv2d takes stride and padding as either an int or a pair."""
    return tuple(v) if isinstance(v, list | tuple) else (v,)


def plain(args) -> bool:
    """Whether a conv call is the stride-1, unpadded, undilated, ungrouped case."""
    _, _, _, stride, padding, dilation, groups = (*args, *DEFAULTS[len(args) - 2 :])
    step = (*seq(stride), *seq(dilation))
    return all(v == 1 for v in step) and not any(seq(padding)) and groups == 1


def taps(weight) -> int:
    """A convolution's filter taps, `Cin*Cout*kh*kw`.

    `Cout` belongs in the count because the unrolled form re-reads its input once per
    output channel: a `Cin=8, Cout=512` convolution contracts 8 values per output cell
    and still moves 512 times the minimum traffic.

    The shape comes off the fake tensor Dynamo left on the node. A graph without one
    reads as unbounded, so the rewrite declines rather than guesses.
    """
    v = getattr(weight, "meta", {}).get("example_value")
    if v is None:
        return 1 << 30
    cout, cin, kh, kw = v.shape
    return int(cout) * int(cin) * int(kh) * int(kw)


def rewrite(gm: torch.fx.GraphModule, limit: int = TAPS) -> int:
    """Replace every plain, narrow convolution in `gm` with `unrolled`, and report how
    many. What is left keeps its `conv2d` node, for the template or the extern to take."""
    hit = 0
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in CONV or node.kwargs:
            continue
        if not plain(node.args):
            log.debug("conv left whole: %s stride/pad/dilation/groups", node.args[3:])
            continue
        if (n := taps(node.args[1])) > limit:
            log.debug("conv left whole: %d taps over the %d limit", n, limit)
            continue
        with gm.graph.inserting_before(node):
            new = gm.graph.call_function(unrolled, tuple(node.args[:3]))
        node.replace_all_uses_with(new)
        gm.graph.erase_node(node)
        hit += 1
    if hit:
        gm.graph.lint()
        gm.recompile()
    return hit
