"""The fused path: one kernel a pass, the step state in shared memory.

`test_wave_fused.py` measures what the loop saves; this checks what `smem.fuse` emits.
The wave body of that file is the record's hard case -- two state fields, a five-point
stencil, and an output that is a bare slice of an input -- so the tests import it rather
than write a second leapfrog that would drift from the first.
"""

from __future__ import annotations

import pytest
import torch
from bench import DEV
from test_wave_fused import Wave, fused, march, one, plain, step

from lazytile.smem import RESERVED, fuse, side
from lazytile.trace import Unsupported, record

pytestmark = pytest.mark.skipif(DEV != "cuda", reason="the fused kernel is Triton on CUDA")

BUF = {"u": "ub", "p": "pb"}


def built(n: int = 96, loops: int = 4, block: int = 64):
    """The launcher `tile_looped` would build, and the field it was built against."""
    w = Wave(n, loops)
    return fuse(step, w, BUF, loops, 1, 2, block), w


# ---- what the record spells -----------------------------------------------
def test_the_five_point_stencil_costs_four_gathers():
    """Each value is canonicalised to the centre of the cone as it is sliced, so the four
    neighbours move and `u[1:-1, 1:-1]` does not. Anchoring to the first operand instead
    would move seven of the eight."""
    run, _ = built()
    assert run.gathers == 4
    assert run.source.count("tl.load") == 2 and run.source.count("tl.store") == 2
    assert run.source.count("for _ in tl.range") == 1  # one loop, so one kernel a pass


def test_the_record_refuses_a_body_it_cannot_spell():
    """A body reaching for a tensor the sweep does not carry has no block to put it in.
    `trace` raises rather than guessing, which is what sends `tile_looped` back to the
    unrolled path."""
    w = Wave(96, 2)
    w.c = torch.ones(8, device=DEV)  # a coefficient the record has no window for

    def odd(g):
        a, b = one(g.u, g.p)
        return a + g.c.sum(), b

    with pytest.raises(Unsupported):
        record(odd, w, ("u", "p"), 64, 1, 2)


def test_a_state_field_may_not_shadow_the_kernel():
    """`live` and `at` are the kernel's own names, so a field called one of them would be
    overwritten mid-step and the pass would quietly compute something else."""
    w = Wave(96, 2)
    w.live, w.liveb = w.u, w.ub
    with pytest.raises(Unsupported, match="shadow"):
        fuse(step, w, {"live": "liveb"}, 2, 1, 2, 64)
    assert "live" in RESERVED


def test_a_block_too_small_for_its_halo_is_refused():
    """A pass writes `block - 2 * loops * halo` cells a side, so eight loops leave nothing
    of a 16-cell block."""
    w = Wave(96, 8)
    with pytest.raises(Unsupported, match="writes nothing"):
        fuse(step, w, BUF, 8, 1, 2, 16)


def test_the_block_fits_shared_memory():
    dev = torch.device(DEV)
    for rank, pad in ((1, 4), (2, 4), (3, 1)):
        n = side(dev, rank, 4, pad)
        assert n > 2 * pad and n & (n - 1) == 0
        assert n**rank * 4 <= 65536


# ---- what the kernel computes ----------------------------------------------
@torch.no_grad()
def test_the_fused_pass_matches_the_unrolled_one_and_the_whole_field():
    """Three answers from three code paths. The grid is four blocks across at four steps a
    pass, so a seam cell comes out of a neighbour's halo at every step of the cone."""
    n, loops, steps = 192, 4, 32
    a = march(Wave(n, loops), fused((64, 64), loops, block=64), steps, loops)
    b = march(Wave(n, loops), fused((64, 64), loops, smem=False), steps, loops)
    c = march(Wave(n, loops), plain, steps)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(a, c, atol=1e-6, rtol=1e-5)
    assert a.abs().max() > 0  # the delta spread rather than died


@torch.no_grad()
def test_the_ghost_frame_holds():
    """The store masks off the outer `PAD` ring of the field as well as of the block, so
    the frame keeps the zero it was built with and the pass meets a Dirichlet wall."""
    n, loops, steps = 128, 8, 32
    u = march(Wave(n, loops), fused((64, 64), loops, block=64), steps, loops)
    assert u[:loops].abs().max() == 0 and u[-loops:].abs().max() == 0
    assert u[:, :loops].abs().max() == 0 and u[:, -loops:].abs().max() == 0


@torch.no_grad()
def test_a_partial_block_at_the_far_edge_is_covered():
    """97 interior cells against a 56-cell write per block leaves the last block hanging
    off the field: the load masks it and the store has to still write every interior cell
    the blocks before it missed."""
    n, loops, steps = 97, 4, 8
    a = march(Wave(n, loops), fused((64, 64), loops, block=64), steps, loops)
    b = march(Wave(n, loops), plain, steps)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_one_build_covers_a_second_shape():
    """The body records once, so a decorated step swept over a second grid relaunches the
    kernel it already built. Shape and stride are launch arguments rather than constants,
    which is what keeps the second grid from being addressed as the first."""
    loops, steps = 4, 8
    run = fused((64, 64), loops, block=64)
    for n in (96, 160):
        got = march(Wave(n, loops), run, steps, loops)
        want = march(Wave(n, loops), plain, steps)
        torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_the_launcher_swaps_the_buffers():
    """A pass writes the `buf` value and swaps it into the key, so the next pass reads
    what this one wrote rather than the state two passes back."""
    run, w = built()
    u, ub = w.u, w.ub
    run(w)
    assert w.u is ub and w.ub is u
