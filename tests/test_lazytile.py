"""Self-checks for lazyTile. Run under pytest, or `python tests/test_lazytile.py`.

`Grid` is the shape of problem lazyTile exists for: a few stored tensors, a lazy field
over them, a second lazy field reading the first, and a kernel combining both. Every
check compares against the same arithmetic written eagerly.
"""

from __future__ import annotations

import torch

from lazytile import crop, field, grid, tile_kernel
from lazytile.backend import COMPILERS, compiler

CUDA = torch.cuda.is_available()
DEV = "cuda" if CUDA else "cpu"
N = 512


class Grid:
    """Stores u, v, rho, nu. Everything derived from them is a recipe."""

    def __init__(self, n=N, dev=DEV, req=False):
        g = torch.Generator(device=dev).manual_seed(0)
        mk = lambda: torch.rand(n, n, device=dev, generator=g, requires_grad=req)  # noqa: E731
        self.u, self.v, self.rho, self.nu = mk(), mk(), mk(), mk()
        self.dx = 1e-3  # a plain number rides as a constant

    @field(lazy=True)
    def speed(g):
        return torch.sqrt(g.u * g.u + g.v * g.v + 1e-12)

    @field(lazy=True)
    def reynolds(g):
        # reads speed, which must inline rather than materialize
        return g.speed * g.dx / (g.nu + 1e-9)

    @field(lazy=False)
    def momentum(g):
        return g.rho * g.u


def eager(g):
    speed = torch.sqrt(g.u * g.u + g.v * g.v + 1e-12)
    re = speed * g.dx / (g.nu + 1e-9)
    return 0.5 * g.rho * speed**2 * torch.tanh(re)


@tile_kernel(tile=1 << 16)  # 64K elements: 128 tiles over a 512x512 grid
def energy(g):
    return 0.5 * g.rho * g.speed**2 * torch.tanh(g.reynolds)


def close(a, b, tol=1e-5):
    return torch.allclose(a, b, rtol=tol, atol=tol)


def test_grid():
    g = Grid()
    assert grid(g) == (N, N)
    assert g.speed.shape == (N, N)


def test_lazy_matches_eager():
    g = Grid()
    assert close(energy(g), eager(g))


def test_region_matches_the_crop():
    g = Grid()
    sl = slice(100, 228)
    assert close(g.speed[sl], g.speed.tensor()[sl])
    assert close(energy(g, region=sl), eager(g)[sl])


def test_a_lazy_field_reading_another_stays_inline():
    g = Grid()
    speed = torch.sqrt(g.u * g.u + g.v * g.v + 1e-12)
    assert close(g.reynolds.tensor(), speed * g.dx / (g.nu + 1e-9))


def test_stored_field_computes_once():
    g = Grid()
    first = g.momentum
    assert first is g.momentum  # the descriptor is shadowed from here on
    assert close(first, g.rho * g.u)


def test_grad_matches_eager():
    g = Grid(req=True)
    energy(g).sum().backward()
    got = [g.u.grad.clone(), g.nu.grad.clone()]
    for t in (g.u, g.v, g.rho, g.nu):
        t.grad = None
    eager(g).sum().backward()
    assert close(got[0], g.u.grad, 1e-4) and close(got[1], g.nu.grad, 1e-4)


def test_grad_off():
    g = Grid(req=True)
    off = tile_kernel(energy.body, tile=1 << 16, grad=False)
    assert not off(g).requires_grad
    assert energy(g).requires_grad


def test_fallback_runs_torch_when_a_backend_raises():
    @compiler("broken")
    def _broken(fn, **opts):
        def boom(*a, **k):
            raise RuntimeError("no device code for you")

        return boom

    k = tile_kernel(energy.body, backend="broken", tile=1 << 16)
    assert close(k(Grid()), eager(Grid()))
    assert k.compiled is k.plain  # it stuck with torch after the first failure
    del COMPILERS["broken"]


def test_crop_leaves_a_broadcast_parameter_alone():
    g = Grid()
    g.nu = torch.full((1, 1), 0.5, device=DEV)
    b = crop(g, slice(0, 8))
    assert b.nu.shape == (1, 1)
    assert b.u.shape == (8, N)
    assert b.dx == 1e-3


def test_a_body_returning_several_tensors():
    """One pass, two outputs, each with a buffer of its own and its own dtype. A bare
    tensor still comes back bare, so the common case keeps its shape."""
    g = Grid()

    @tile_kernel(tile=1 << 16)
    def split(g):
        return g.speed * g.rho, g.speed > 0.5

    fast, hot = split(g)
    speed = torch.sqrt(g.u * g.u + g.v * g.v + 1e-12)
    assert close(fast, speed * g.rho)
    assert torch.equal(hot, speed > 0.5)
    assert hot.dtype is torch.bool
    assert isinstance(split(g, region=slice(0, 8)), tuple)
    assert isinstance(energy(g), torch.Tensor)


def test_a_tile_shape_sets_the_sweep_rank():
    """`tile=(128, 128)` sweeps squares instead of rows and `(2, 3, 4)` sweeps cubes, and
    both reassemble into what the eager arithmetic gives: every crop lines up with the
    slice of the output it writes. `w` sits one rank below the 3D grid, so the sweep has
    to crop it by the trailing slice of the tile, the axis it broadcasts along.
    """
    from lazytile.kernel import blocks, steps

    g = Grid()
    assert steps((N, N), 1 << 16) == (128,)  # a budget cuts rows and nothing else
    assert steps((N, N), (128, 128)) == (128, 128)
    assert len(list(blocks((N, N), (128, 128)))) == 16
    assert close(tile_kernel(energy.body, tile=(128, 128))(g), eager(g))

    class Vol:
        def __init__(s):
            s.a = torch.arange(4 * 6 * 8, device=DEV, dtype=torch.float32).reshape(4, 6, 8)
            s.w = torch.linspace(0, 1, 8, device=DEV)

        @field(lazy=True)
        def scaled(s):
            return s.a * s.w

    v = Vol()
    assert grid(v) == (4, 6, 8)
    assert close(v.scaled.tensor((2, 3, 4)), v.a * v.w)


def test_the_sweep_compiles_once():
    """The crop sits outside the traced body, so 128 tiles share one graph. Without
    that, dynamo guards on each tile's slice and blows past the recompile limit."""
    if not CUDA:
        return
    import torch._dynamo as dynamo

    dynamo.reset()
    dynamo.utils.counters.clear()  # reset() drops the caches, never the counters
    k = tile_kernel(energy.body, backend="inductor", tile=1 << 16)
    k(Grid())
    assert k.compiled is not k.body, "inductor fell back to torch"
    n = dynamo.utils.counters["stats"].get("unique_graphs", 0)
    assert n == 1, f"{n} graphs for one sweep"


def test_no_lazy_field_reaches_hbm():
    """`speed` and `reynolds` exist only as registers. One store into the destination and
    no buffer at all: an intermediate that spilled would add both.

    Grad keeps the fusion and costs one tile. AOTAutograd will not write into an input it
    has to differentiate, so it allocates the tile and copies; the chain itself is still
    one kernel, and backward recomputes it from the inputs rather than saving it.
    """
    if not CUDA:
        return
    from lazytile.fusion import traffic

    for req in (False, True):
        t = traffic(energy, Grid(req=req), region=slice(0, 128))
        assert len(t.kernels) == 1, t
        assert t.stores == 1, t  # the output, and nothing else
        assert t.buffers == int(req), t
        assert t.loads == 4, t  # u, v, rho, nu: one per stored tensor the chain reads
        assert "tl.store" not in t.code[: t.code.index("libdevice.tanh")], "spilled early"


def test_tiled_reduces_without_assembling():
    """A reduction streams: the tiles sum to what the whole field sums to, and nothing
    the size of the field is ever allocated."""
    from lazytile import tiled

    g = Grid()
    acc = sum(b.reynolds.sum(dtype=torch.float64) for b in tiled(g, tile=1 << 16))
    # 1e-6, not tighter: the two differ only in the order fp32 terms associate.
    assert close(acc, g.reynolds.tensor().sum(dtype=torch.float64), 1e-6)
    if CUDA:
        assert peak(lambda: sum(b.reynolds.sum() for b in tiled(g, 1 << 16))) < N * N * 4


def peak(fn, *a, **kw) -> int:
    """Bytes the allocator hands out while `fn` runs, over what was already live."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn(*a, **kw)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def test_a_pointwise_sweep_allocates_one_field():
    """The whole chain costs the output and nothing else, so `speed` and `reynolds` never
    reach HBM. A global op ends the fusion: `rfft` has to read a whole tensor, so the
    field feeding it materializes and the same sweep pays for two."""
    if not CUDA:
        return
    one = N * N * 4  # bytes in one fp32 field
    probe = N * 4  # plus the row `shell` runs to learn the output's shape

    @tile_kernel(backend="inductor")
    def spectral(g):
        return torch.fft.rfft(g.speed, dim=-1).abs()

    k = tile_kernel(energy.body, backend="inductor")
    g = Grid()
    k(g), spectral(g)  # compile before measuring
    assert peak(k, g) == one + probe, peak(k, g)
    assert peak(spectral, g) > 2 * one, peak(spectral, g)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("backends:", sorted(COMPILERS))
