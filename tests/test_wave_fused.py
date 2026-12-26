"""The same 2D wave step as `test_wave.py`, with several steps fused into one tile pass.

`test_wave.py` measures a sweep that crosses HBM once per step, which is the ceiling a
single-step solver has: the field is far larger than cache, so a step moves
`3 * N^2 * 4` bytes whatever the tile size, and the card's bandwidth sets the time.
`@tile_looped` breaks that by holding the tile in cache across `loops` steps, so the
field crosses HBM once per pass instead of once per step.

The body is the leapfrog written once, as ordinary slicing. `plain` runs it over the
whole field under `torch.compile`, which is the fastest honest PyTorch spelling and the
number to beat: it writes the new state over the state the next step no longer reads and
swaps the names, so it moves three arrays per step and never copies a fourth.

`python tests/test_wave_fused.py [steps]` prints the table; pytest checks the fused pass
against the single-step one, on a grid small enough to keep the suite quick.
"""

from __future__ import annotations

import sys
from math import ceil

import pytest
import torch
from bench import DEV, peak, timed

from lazytile import tile_kernel, tile_looped
from lazytile.looped import best, traffic

C2 = 0.25  # (c dt / dx)^2; a 2D leapfrog is stable to 0.5
N = 3072
STEPS = 12800
PEAK = 128.0  # GB/s off the spec sheet; the best row here reaches 98, so ~77% is the floor
# 16 SMs x 32 banks x 4 B a clock x 1785 MHz boost. `tl.gather` stages the block through
# shared memory, so a fused pass runs into this ceiling rather than into PEAK.
L1PEAK = 3656.0  # GB/s


def smem_traffic(n: int, blk: int, loops: int, halo: int, gathers: int, size: int = 4) -> float:
    """Megabytes a step a fused pass moves through shared memory.

    `tl.gather` stages the whole block into shared memory and reads it back indexed, so
    shifting a block by one cell costs `2 * blk**2` cells rather than the `2 * blk` the
    stencil's halo rows need. That factor of `blk` is why the fused rows sit at a third
    of the L1 ceiling while nowhere near the HBM one.
    """
    pad = loops * halo
    side = ceil((n - 2 * pad) / (blk - 2 * pad))
    return side**2 * gathers * blk**2 * 2 * size / 1e6  # per pass over loops == per step


def inset(t, k: int):
    """`t` without its outer `k` cells, on both axes."""
    return t if k == 0 else t[k:-k, k:-k]


def one(u, p):
    """One leapfrog step over a crop carrying a one-cell ring.

    The next state is the pair the step after it reads: the new `u`, and the `u` it came
    from. Returning both is what lets `tile_looped` carry the state through the tile
    rather than through HBM.
    """
    lap = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
    return 2 * u[1:-1, 1:-1] - p[1:-1, 1:-1] + C2 * lap, u[1:-1, 1:-1]


class Wave:
    """`u` now and `p` one step back, with `ub` and `pb` the buffers they ping-pong into.

    The ghost frame is `pad` cells wide rather than one. A fused pass reads `pad` cells
    beyond what it writes, so a one-cell frame would leave the next `pad - 1` rings
    unwritten and frozen; at `pad` wide the frame is a wall the cone never sees past, and
    every scheme in the table runs against the same wall.
    """

    def __init__(self, n: int, pad: int, dev=DEV):
        m = n + 2 * pad
        self.pad = pad
        self.u = torch.zeros(m, m, device=dev)
        self.p = torch.zeros(m, m, device=dev)
        self.ub = torch.zeros(m, m, device=dev)
        self.pb = torch.zeros(m, m, device=dev)
        self.u[m // 2, m // 2] = 1.0  # dirac delta, at the centre of the interior


class Crop:
    """The two fields a single-step sweep reads, inset so the sweep's own halo lands on
    the ghost frame rather than inside it."""

    def __init__(self, u, p):
        self.u = u
        self.p = p


def step(w):
    return one(w.u, w.p)


def fused(tile, loops: int, graph: bool = True, smem: bool = True, block: int | None = None):
    """`smem=False` forces the unrolled path, which is what `graph` and `tile` act on.

    The fused path is one kernel launch a pass, so it reads neither: a test that measures
    the capture or the tile shape has to turn it off to have anything to measure.
    """
    return tile_looped(
        buf={"u": "ub", "p": "pb"},
        loops=loops,
        tile=tile,
        graph=graph,
        smem=smem,
        block=block,
    )(step)


def single(tile, graph: bool = False):
    """A single-step sweep over the same body, as the thing `loops` has to beat."""
    k = tile_kernel(halo=1, tile=tile, graph=graph)(lambda c: one(c.u, c.p)[0])

    def run(w):
        # The destination spans the same grid the sweep reads; the sweep's halo leaves
        # the outer ring of it alone, which is the ghost frame.
        d = w.pad - 1
        k(Crop(inset(w.u, d), inset(w.p, d)), out=inset(w.p, d))
        w.u, w.p = w.p, w.u

    return run


def plain(w):
    """The whole field in one pass, writing the new state over the old and swapping.

    Three arrays a step: `p` holds the state the next step no longer reads, so the new
    `p` is the old `u` by rebinding a name rather than by copying a field.
    """
    d = w.pad
    inset(w.p, d).copy_(one(inset(w.u, d - 1), inset(w.p, d - 1))[0])
    w.u, w.p = w.p, w.u


def march(w: Wave, advance, steps: int, per: int = 1):
    for _ in range(steps // per):
        advance(w)
    return w.u


def report(n: int = N, steps: int = STEPS):
    cell = n * n * 4
    runs = {
        "eager": (plain, 1, 3.0, None),
        "compile write": (torch.compile(plain, dynamic=False), 1, 3.0, None),
        "sweep 1024": (single((1024, 1024)), 1, 3.0, None),
        "sweep 256": (single((256, 256)), 1, 3.0, None),
        "sweep 256 +graph": (single((256, 256), graph=True), 1, 3.0, None),
    }
    for side, loops in ((256, 4), (256, 8), (256, 16), (256, 32), (192, 16), (512, 16)):
        run = fused((side, side), loops, smem=False)
        runs[f"looped {side} x{loops}"] = (run, loops, traffic(side, loops), None)
    # `blk` is the block the kernel loads, so it writes `blk - 2 * loops` cells a side and
    # that inner square is what the traffic is per.
    for blk, loops in ((64, 4), (64, 8), (128, 8), (128, 16)):
        run = fused((blk, blk), loops, block=blk)
        runs[f"smem {blk} x{loops}"] = (run, loops, traffic(blk - 2 * loops, loops), blk)

    print(f"{n}x{n}, {steps} steps, HBM {PEAK:.0f} GB/s, L1 {L1PEAK / 1000:.2f} TB/s\n")
    cols = (
        f"{'ms/step':>9}{'MB/step':>9}{'GB/s':>8}{'of HBM':>8}"
        f"{'L1 MB':>8}{'L1 GB/s':>9}{'of L1':>7}{'peak MB':>9}{'total s':>9}"
    )
    print(f"{'run':<20}{cols}")
    for name, (advance, per, arrays, blk) in runs.items():
        w = Wave(n, per)
        pass_ = lambda w=w, a=advance: a(w)  # noqa: E731
        ms, mb = timed(pass_) / per, peak(pass_)
        moved = arrays * cell / 1e6
        bw = moved / ms
        row = f"{ms:>9.3f}{moved:>9.1f}{bw:>8.0f}{bw / PEAK:>8.0%}"
        # Only the fused path gathers; inductor's temporaries never cross shared memory.
        f = getattr(advance, "fused", None)
        if blk and f:
            l1 = smem_traffic(n, blk, per, 1, f.gathers)
            row += f"{l1:>8.0f}{l1 / ms:>9.0f}{l1 / ms / L1PEAK:>7.0%}"
        else:
            row += f"{'-':>8}{'-':>9}{'-':>7}"
        print(f"{name:<20}{row}{mb:>9.0f}{ms * steps / 1e3:>9.2f}")
        sys.stdout.flush()


# ---- what the loop costs and saves ----------------------------------------
def test_the_loop_trades_halo_for_traffic():
    """One loop a pass moves more than a plain write, because the pass writes both
    buffers where the write-and-swap writes one. Past that, bytes a step fall as
    `1/loops` until the halo catches up, at `loops = tile / sqrt(2)` -- far beyond what
    cache holds, so cache capacity rather than the halo picks `loops` in practice."""
    assert traffic(256, 1) > 3.0  # a plain write moves 3 arrays a step
    assert traffic(256, 8) < 3.0 / 5
    assert traffic(64, 8) > traffic(256, 8)  # the same halo, a smaller tile to amortise
    assert best(range(1, 512), 256) == 181


@torch.no_grad()
def test_a_fused_pass_matches_a_single_step_sweep():
    """Nine tiles across the grid at four steps a pass, so a seam cell comes out of a
    neighbour's halo at every step of the cone and the answer still has to match the
    step-at-a-time run exactly."""
    n, loops, steps = 192, 4, 32
    a = march(Wave(n, loops), fused((64, 64), loops), steps, loops)
    b = march(Wave(n, loops), single((64, 64)), steps)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    assert a.abs().max() > 0  # the delta spread rather than died
    assert a[0].abs().max() == 0 and a[:, -1].abs().max() == 0  # the frame held


@torch.no_grad()
def test_a_fused_pass_matches_the_whole_field():
    """The same against `plain`, so a bug both tiled paths share cannot hide."""
    n, loops, steps = 96, 3, 24
    a = march(Wave(n, loops), fused((32, 32), loops, graph=False), steps, loops)
    b = march(Wave(n, loops), plain, steps)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_a_captured_sweep_matches_an_uncaptured_one():
    """The capture has to fire: eight passes a parity against a warmup of three. A replay
    writes the addresses it recorded, so a graph that went stale shows up as the state
    freezing rather than as noise."""
    if DEV != "cuda":
        return
    n, loops, steps = 192, 4, 64
    a = march(Wave(n, loops), fused((64, 64), loops, graph=True, smem=False), steps, loops)
    b = march(Wave(n, loops), fused((64, 64), loops, graph=False, smem=False), steps, loops)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    assert a.abs().max() > 0


def test_the_sweep_needs_a_destination_to_capture_against():
    """A capture fixes the addresses it writes, so a call that allocates its own output
    has nothing stable to record."""
    k = tile_kernel(halo=1, tile=(32, 32), graph=True)(lambda c: one(c.u, c.p)[0])
    w = Wave(96, 1)
    with pytest.raises(ValueError, match="out="):
        k(Crop(w.u, w.p))


if __name__ == "__main__":
    report(steps=int(sys.argv[1]) if len(sys.argv) > 1 else STEPS)
