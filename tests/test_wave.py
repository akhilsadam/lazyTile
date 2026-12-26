"""A 2D wave step, run eagerly, under `torch.compile`, and as a tile sweep.

The step is one body, written once as ordinary PyTorch slicing. `step.body` runs it over
the whole field; `step` sweeps it in tiles. Both read the same object, so the three
timings below compare the sweep against the same arithmetic rather than against a
rewrite.

Run `python tests/test_wave.py [steps]` for the table; pytest runs the correctness check
alone, on a grid small enough to keep the suite quick.
"""

from __future__ import annotations

import sys

import torch
from bench import DEV, peak, timed

from lazytile import tile_kernel

C2 = 0.25  # (c dt / dx)^2; a 2D leapfrog is stable to 0.5
N = 3072
STEPS = 12800


class Wave:
    """`u` now and `p` one step back, both carrying a one-cell ghost ring.

    The ring is the halo the stencil reads and the Dirichlet boundary at the same time.
    A halo sweep writes the interior alone, so the ring holds the zeros it started with
    and no tile needs a boundary case.
    """

    def __init__(self, n: int, dev=DEV):
        self.u = torch.zeros(n + 2, n + 2, device=dev)
        self.p = torch.zeros(n + 2, n + 2, device=dev)
        self.u[n // 2 + 1, n // 2 + 1] = 1.0  # dirac delta, in interior coordinates


@tile_kernel(halo=1, tile=(1024, 1024))
def step(w):
    u, p = w.u, w.p
    lap = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
    return 2 * u[1:-1, 1:-1] - p[1:-1, 1:-1] + C2 * lap


def loop(w: Wave, advance, steps: int) -> torch.Tensor:
    """`steps` leapfrog steps, ping-ponging the two buffers.

    `advance` overwrites `p`, the state the next step no longer needs, so the loop
    allocates nothing after the first call and the swap costs two name rebinds.
    """
    for _ in range(steps):
        advance(w)
        w.u, w.p = w.p, w.u
    return w.u


def whole(w):
    """The body over the whole field at once, writing where the sweep writes."""
    w.p[1:-1, 1:-1].copy_(step.body(w))


def copy_bandwidth(n: int) -> float:
    """GB/s a plain copy reaches, as the denominator the step is measured against.

    A card's rated figure is not what a kernel sees, so the table reports the fraction
    of this rather than of the spec sheet.
    """
    a = torch.empty(n, n, device=DEV)
    b = torch.empty_like(a)
    return 2 * a.numel() * 4 / (timed(lambda: b.copy_(a)) * 1e6)


def report(n: int = N, steps: int = STEPS):
    comp = torch.compile(step.body, dynamic=False)
    runs = {
        "eager": whole,
        # The natural spelling returns a field and assigns it, which costs a store and a
        # load more than the sweep. Compiling the write as well is the fair comparison:
        # inductor then fuses the copy into the kernel's store, which is what `into` does.
        "compile": lambda w: w.p[1:-1, 1:-1].copy_(comp(w)),
        "compile write": torch.compile(whole, dynamic=False),
    }
    for side in (n, 1024, 512, 256):
        k = tile_kernel(halo=1, tile=(side, side))(step.body)
        runs[f"lazytile {side}"] = lambda w, k=k: k(w, out=w.p)

    copy = copy_bandwidth(n)
    moved = 3 * n * n * 4  # read u, read p, write the next state
    print(f"{n}x{n}, {steps} steps, copy bandwidth {copy:.0f} GB/s\n")
    print(f"{'run':<16}{'ms/step':>10}{'GB/s':>10}{'of copy':>10}{'peak MB':>10}{'total s':>10}")
    for name, advance in runs.items():
        w = Wave(n)
        one = lambda w=w, a=advance: loop(w, a, 1)  # noqa: E731
        ms, mb = timed(one), peak(one)
        bw = moved / (ms * 1e6)
        cols = f"{ms:>10.3f}{bw:>10.0f}{bw / copy:>10.0%}{mb:>10.0f}{ms * steps / 1e3:>10.2f}"
        print(f"{name:<16}{cols}")


def test_a_halo_sweep_matches_the_whole_field():
    """Sixteen tiles across a 64-cell grid, so every seam reads its neighbour's cells,
    and the ring stays at zero because the sweep never writes it."""
    n, steps = 256, 20
    k = tile_kernel(halo=1, tile=(64, 64))(step.body)
    a = loop(Wave(n), lambda w: k(w, out=w.p), steps)
    b = loop(Wave(n), whole, steps)
    assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max().item()
    assert a.abs().max() > 0  # the delta spread rather than dying
    assert a[0].abs().max() == 0 and a[:, -1].abs().max() == 0


if __name__ == "__main__":
    report(steps=int(sys.argv[1]) if len(sys.argv) > 1 else STEPS)
