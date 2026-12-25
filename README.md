# lazyTile

Fields that carry a recipe instead of a tensor, swept in tiles.

```python
import torch
from lazytile import field, tile_kernel

class Grid:
    def __init__(self, u, v, rho, nu):
        self.u, self.v, self.rho, self.nu = u, v, rho, nu
        self.dx = 1e-3

    @field(lazy=True)
    def speed(g):
        return torch.sqrt(g.u * g.u + g.v * g.v)

    @field(lazy=True)
    def reynolds(g):
        return g.speed * g.dx / g.nu        # reads speed, never materializes it

@tile_kernel
def energy(g):
    return 0.5 * g.rho * g.speed**2 * torch.tanh(g.reynolds)

energy(g)                 # whole grid, swept in tiles
energy(g, region=sl)      # that strip only
g.reynolds[0:256]         # one lazy field, one strip
g.reynolds.tensor()       # one lazy field, whole grid
```

`speed` and `reynolds` never occupy HBM. The grid stores `u, v, rho, nu`; everything
derived from them is a recipe that runs on whatever crop is in hand.

## What it is

Syntactic sugar on the PyTorch side, with a backend knob that goes as deep as you need.
A recipe body is ordinary PyTorch, so `torch.compile` traces it, fuses the pointwise
chain into one Triton kernel with the intermediates in registers, and differentiates it.
lazyTile adds the two things Inductor does not: an attribute that holds a recipe rather
than a tensor, and an outer sweep that crops every input to a tile before the body runs.

The crop happens outside the traced body. That matters: it keeps one compiled graph for
the whole sweep instead of one per tile, which is what you get if the slice lands inside
the traced region and Dynamo guards on it.

Each tile writes straight into its slice of the output. Inductor folds that `copy_` into
the kernel's own store, so a tile allocates nothing and the sweep writes every element
once rather than twice.

## Measured

The example above on a 4096x4096 fp32 grid, four stored fields, two lazy fields, one
Quadro T2000, fp32. `peak` is CUDA allocator high-water above the stored fields.

| | time | peak |
|---|---|---|
| precomputed: materialize each field, then combine | 19.90 ms | 384 MiB |
| lazy as a plain lambda | 27.25 ms | 320 MiB |
| `backend="torch"`, tiled by slicing | 28.62 ms | 192 MiB |
| `backend="inductor"` | 3.30 ms | 128 MiB |
| `torch.compile` on the lambda, untiled | 3.23 ms | 128 MiB |

One field is 64 MiB. Results match eager to 2.4e-7 on `inductor` and bit-exactly on
`torch`. The cold `inductor` compile cost 26.9 s once; Inductor caches it to disk.

A plain lambda is lazy in the sense that it defers the work, and it does save storage —
nothing holds `speed` between calls. It saves no bandwidth. Every op inside it still runs
eagerly and round-trips a whole field through HBM, and `speed`, read twice, is computed
twice: the lambda is the slowest row in the table. lazyTile runs the same deferred
arithmetic **8.3x faster on 2.5x less memory**, because the recipe is traced rather than
interpreted.

The last row is the control. `backend="inductor"` ties plain `torch.compile` on time and
peak while splitting the grid into four tiles, so the sweep costs nothing — what it buys
is a working set fixed by `tile` instead of by the grid.

## Several outputs from one pass

A body returning a tuple gets a buffer per tensor, each with its own dtype, and the call
hands back the tuple:

```python
@tile_kernel
def split(g):
    return g.rho * g.speed, g.speed > 0.5     # one sweep, two fields

flux, fast = split(g)
```

The tile's slice of every output is written inside the same kernel, so two fields that
read the same inputs cost one pass over them rather than two. A body returning a bare
tensor still hands back a bare tensor.

## Tile size and rank

`tile=` takes either form, on `@tile_kernel`, on `tiled()`, and on `LazyField.tensor()`:

```python
@tile_kernel(tile=1 << 22)        # a budget in elements: rows of the leading axis
@tile_kernel(tile=(256, 256))     # 2D: 256 elements a side
@tile_kernel(tile=(64, 64, 64))   # 3D: cubes

g.reynolds.tensor((256, 256))     # same two forms here
for b in tiled(g, (64, 64, 64)): ...
```

An `int` is the default and cuts the leading axis alone, to as many rows as fit the
budget. The rest of a row is contiguous, so splitting it buys no locality and costs a
strided store — for a pointwise chain, rows are what you want.

A tuple gives the side of each axis and with it the rank of the sweep. Name fewer axes
than the grid has and the trailing ones stay whole, so `(32,)` on a 3D grid sweeps 32
rows and keeps each plane together.

Reach for a tuple when one row already exceeds the budget you want to hold, or when the
body reads neighbours: for the same cell count, a square tile has a shorter perimeter
than a strip of full rows, so a stencil re-reads less.

## How a tensor lines up with the grid

An index names the grid's leading axes; a tensor lines up with the grid **from the
right**, the way broadcasting does. Batch and channel axes lead the grid's and stay
whole, so a `(B, C, N, N)` tensor on an `(N, N)` grid crops the last two axes and keeps
every batch row and every channel.

An axis that is a whole multiple of the grid's is a finer resolution of the same field,
and the crop scales by the ratio: with `grid = (7, 7)`, a `(B, 1, 28, 28)` image hands a
`(1, 1)` tile its own `4x4` patch. An axis that is not a multiple stays whole, which is
what keeps a weight, a bias and a broadcast parameter out of the crop.

Vectors per cell go in the leading axes — `(3, N, N)`, not `(N, N, 3)`.

## Halos and time stepping

A stencil body reads a ring around what it writes. `halo=` sweeps the interior and hands
each tile a crop grown by `halo` cells on every side, so the body consumes the ring with
ordinary slicing and no tile takes a boundary case:

```python
class Wave:
    def __init__(self, n):
        self.u = torch.zeros(n + 2, n + 2, device="cuda")   # the ghost ring is the halo
        self.p = torch.zeros(n + 2, n + 2, device="cuda")   # and the Dirichlet boundary

@tile_kernel(halo=1, tile=(1024, 1024))
def step(w):
    u, p = w.u, w.p
    lap = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
    return 2 * u[1:-1, 1:-1] - p[1:-1, 1:-1] + C2 * lap

for _ in range(steps):          # out= writes into a buffer the caller owns,
    step(w, out=w.p)            # so the loop ping-pongs and allocates nothing
    w.u, w.p = w.p, w.u
```

`out=` skips both the sizing probe and the allocation. The sweep writes only the
interior, so a buffer allocated with `torch.zeros` keeps its ring at zero and the ring
reads as a Dirichlet boundary.

A 3072x3072 fp32 wave equation, 12800 leapfrog steps, one Quadro T2000 whose measured
copy bandwidth is 98 GB/s:

| | ms/step | GB/s | of copy | peak MB | total |
|---|---|---|---|---|---|
| eager | 9.734 | 12 | 12% | 227 | 124.6 s |
| `torch.compile`, assigning the result | 1.988 | 57 | 58% | 113 | 25.5 s |
| `torch.compile`, writing into the buffer | 1.157 | 98 | 100% | 76 | 14.8 s |
| `tile=(3072, 3072)` | 1.197 | 95 | 96% | 76 | 15.3 s |
| `tile=(1024, 1024)` | 1.350 | 84 | 85% | 76 | 17.3 s |
| `tile=(512, 512)` | 4.908 | 23 | 23% | 76 | 62.8 s |
| `tile=(256, 256)` | 20.795 | 5 | 6% | 76 | 266.2 s |

The sweep runs at copy bandwidth and 8x eager, and ties `torch.compile` once the write
is compiled in as well — on a single pointwise stencil there is nothing left for a tile
to save, and what `tile=` buys is the working set. Square tiles under about 1024 collapse
on this card: the store turns strided and the launch count takes over.

## Networks: shuffles, convolutions and GEMM size

A network carries no physical grid, but a receptive field gives you one. Declare the
stack's coarsest feature map as the grid and the sweep follows the stack down:
`PixelUnshuffle` moves a 2x2 block of pixels into four channels without moving anything
across the image, so a cell of a 7x7 map owns a 4x4 patch of a 28x28 input and the crop
scales by that ratio.

```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid = (7, 7)                       # the stack's coarsest resolution
        self.stack = nn.Sequential(
            nn.PixelUnshuffle(2), nn.Conv2d(4, 64, 1), nn.ReLU(),
            nn.PixelUnshuffle(2), nn.Conv2d(256, 128, 1), nn.ReLU(),
        ).to("cuda")
        self.x = torch.randn(512, 1, 28, 28, device="cuda")

@tile_kernel(tile=(1, 7))
def stack(net):
    return net.stack(net.x)          # the stock modules, unchanged
```

Parameters live in `_parameters` rather than in the instance dict, so the crop never
sees them: every weight and bias stays whole while `net.x` crops to the tile.

### cuDNN or Triton

`nn.Conv2d` lowers to an extern cuDNN call. An extern kernel takes whole tensors and so
ends a fusion: the shuffles and the relus around it fuse, the convolution does not, and
each intermediate lands in HBM. A tile's receptive field is small, so lazyTile rewrites
a convolution contracting fewer than `conv.TAPS` multiply-adds per output cell into a
sum over that field, which inductor codegens into the surrounding ops. `fuse_conv=False`
leaves every convolution to cuDNN and `fuse_conv=<taps>` moves the gate.

Unrolled and bias-free, the whole stack is one Triton kernel with one store and no
buffers. A bias costs one more kernel and one buffer: the second layer re-reads the
first layer's output cell by cell, and the extra add pushes recomputing it past
inductor's threshold, so inductor realizes it.

The gate sits at 32 taps because a wide contraction is a real GEMM and cuDNN schedules
it better than an unrolled sum can. Measured at batch 512 on the stack above, one
forward pass: 32 taps unroll to 0.59 ms against cuDNN's 0.76, 256 taps to 7.50 against
2.83. 64 taps go either way — 2.18 against 2.92 on a 7-cell tile, 2.26 against 0.78 on
the whole 49-cell grid — because a tile too small to fill the GEMM shifts the crossover
up.

### Sizing the GEMM for the card

A convolution over a tile is an implicit GEMM of `batch * cells` rows. Below one
SM-resident tile of rows per SM the card runs half empty and the sweep pays a launch per
layer per tile for work that does not fill it. `gemm.tile` reports that floor in grid
cells, and the element budget stays the ceiling:

```python
from lazytile import gemm

gemm.rows()                                  # 2048 on a 16-SM Quadro T2000
gemm.tile(512)                               # 4 cells, the floor at batch 512

@tile_kernel(tile=max(gemm.tile(512), 1 << 22))
```

`tests/test_mnist.py`, batch 512, one forward pass, Quadro T2000. `cudnn` is
`fuse_conv=False`, `fused` is the gate at 32 taps, `unrolled` takes every convolution.
`rows` is the implicit GEMM the tile presents, `extern` counts the cuDNN and cuBLAS
calls left in the kernel, and `*` marks the tile `gemm.tile(512)` picks.

```
channels 4 -> 16, 64 -> 32
run                       rows       ms   peak MB  kernels  extern   buf
eager                    25088    0.842      14.5
compile                  25088    0.605      14.5
cudnn (1, 1)               512   17.523       8.4        3       2     2
cudnn (1, 7) *            3584    3.036       9.9        4       2     2
cudnn (7, 7)             25088    0.743      17.7        4       2     2
fused (1, 1)               512   17.105       8.3        2       1     1
fused (1, 7) *            3584    2.662       9.9        3       1     2
fused (7, 7)             25088    0.722      17.7        3       1     2
unrolled (1, 1)            512   12.499       8.2        2       0     1
unrolled (1, 7) *         3584    2.172       9.0        2       0     1
unrolled (7, 7)          25088    1.478      11.3        2       0     1

channels 4 -> 64, 256 -> 128
eager                    25088    3.229      55.0
compile                  25088    2.699      55.0
cudnn (1, 1)               512   19.651      30.4        3       2     2
cudnn (1, 7) *            3584    5.545      36.7        4       2     2
cudnn (7, 7)             25088    2.808      67.9        4       2     2
fused (1, 1)               512   20.383      30.1        2       1     1
fused (1, 7) *            3584    5.555      36.7        3       1     2
fused (7, 7)             25088    3.140      67.9        3       1     2
unrolled (1, 1)            512   21.857      29.9        2       0     1
unrolled (1, 7) *         3584    8.540      33.0        2       0     1
unrolled (7, 7)          25088    7.499      42.2        2       0     1
```

The gate takes the first layer (4 taps) and leaves the second (64 and 256 taps) to
cuDNN in both stacks, which is why `fused` keeps one extern. At 16 channels that reads
as a small win over `cudnn` at every tile; at 64 it costs nothing against `cudnn` and
saves 2.4 ms against `unrolled` on the whole grid. Unrolling everything wins the narrow
stack and loses the wide one by 2.7x, which is the crossover the gate is there to catch.

A 7x7 grid at batch 512 is launch-bound, not bandwidth-bound: `ms ~ 0.4 * tiles + 0.6`,
so the whole-grid tile is fastest and lazyTile's win over `torch.compile` here is peak
memory, 1.6-1.9x less. The `(1, 1)` row is the cliff `gemm.tile` names — 512 rows
against a 2048-row card, and 6x the time of the 4-cell floor.

On a card with enough SMs, `@tile_kernel(fuse_conv=False, mode="max-autotune")` is the
third option: inductor then benchmarks a Triton convolution template against cuDNN and
can fuse the epilogue into the winner. The T2000 reports "Not enough SMs to use
max_autotune_gemm mode" and skips it, so the measurements here cover the other two.

## Checking that a field stayed in registers

"Never in HBM" is a property of the generated code, so read it rather than trust it:

```python
from lazytile.fusion import traffic

t = traffic(energy, g, region=slice(0, 128))
t                  # Traffic(kernels=1, loads=4, stores=1, buffers=0)
print(t.code)      # the Triton Inductor emitted
```

For the example above, `loads=4` is one per stored tensor, `stores=1` is the output, and
`buffers=0` means the kernel allocated nothing. `speed` and `reynolds` appear in the
Triton as `tmp10` and `tmp16` — registers. `speed` is read three times and computed once.

Three things end a fusion and put a field in memory:

- **A non-pointwise op.** An FFT, a matmul, a sort or a cross-tile reduction reads a whole
  tensor, so the field feeding it materializes. `buffers` climbs and the peak doubles.
- **`@field(lazy=False)`.** A stored field materializes on first read, by design.
- **`backend="torch"`.** No fusion at all; every op allocates. The sweep still bounds the
  working set to one tile, which is why that row costs 192 MiB rather than 384.

Autograd does not. The forward is byte-identical with `requires_grad=True`, because
Inductor recomputes a pointwise chain in backward instead of saving the intermediates.
The one cost is a tile buffer: AOTAutograd will not write into an input it also has to
differentiate, so under grad a tile is allocated and copied. The chain stays one kernel.

`traffic` is the only thing in lazyTile built on a torch internal
(`run_and_get_triton_code`), which is why it lives in its own module and `import lazytile`
does not pull it in.

## Backends

| name | what it is | autograd |
|---|---|---|
| `torch` | run the body as written, tiled by slicing | yes |
| `inductor` | `torch.compile`; fuses the chain into one Triton kernel | yes |
| `helion` | body written with `hl.tile`, compiled by [Helion](https://github.com/pytorch/helion) | kernel's own |

The default is `inductor` on CUDA and `torch` otherwise; `LAZYTILE_BACKEND` overrides it
for a process, and `@tile_kernel(backend=...)` for one kernel. A backend that raises
falls back to `torch`, logs once, and keeps running.

Helion reaches Triton, CuTe DSL, TileIR, Pallas and Gluon through its own backend
selector, so the deep end stays open without lazyTile pinning a Triton version. A body
written in Warp or in hand-written CUDA arrives as a plain function that calls it;
lazyTile sweeps and crops around that body and never translates between dialects.

Register a backend in three lines:

```python
from lazytile import compiler

@compiler("mine")
def _mine(fn, **opts):
    return my_compiler(fn, **opts)
```

## Autograd

Gradients ride through whatever the backend supports. `torch` and `inductor` both
differentiate the full body, dependent lazy fields included, because the recipe is plain
PyTorch and each tile writes its slice of the output with an ordinary differentiable copy.

`@tile_kernel(grad=False)` runs a sweep under `no_grad`; `grad=True` forces it on inside
an ambient `no_grad`; left unset the body follows the ambient mode.

## Why not Warp or cuTile

[Warp](https://nvidia.github.io/warp/) has a mature tile model — register-resident tiles,
`tile_map`/`tile_sum`, automatic migration to shared memory, and differentiable tile
programs. Its bodies are written in Warp's kernel language with typed `wp.array2d[float]`
signatures, so it is not a path for arbitrary PyTorch. Wrap a `@wp.kernel` in a plain
function and lazyTile will sweep it.

cuTile Python needs compute capability 8.0 or newer, and NVIDIA's own bridge documents
it as forward-only with no autodiff. Helion carries a TileIR backend, so that road opens
through Helion when the hardware is there.

## Limits

- A kernel body returns a tensor or a tuple of them, and the axes the sweep splits have
  to match the crop's. A reduction over the whole grid belongs outside the sweep, on the
  assembled result.
- The sweep splits the leading axis on a budget, or the axes a `tile` tuple names.
- A halo sweep covers the interior, so the field has to carry the ring itself. The ring
  is also the boundary condition; lazyTile writes no other.
- Every sweep runs a one-cell probe through the body eagerly to size the output. That
  costs a row at rank 1 and a cell above it, so it disappears against the sweep.
- `tensors()` reads the instance `__dict__`, so a tensor held behind a property or on the
  class is not cropped.
- Arithmetic on a `LazyField` outside a kernel materializes it. Compose inside another
  `@field` or a `@tile_kernel` body, where it stays fused.
- The convolution rewrite takes the stride-1, unpadded, undilated, ungrouped case only.
  Padding a tile pads the seam between tiles rather than the edge of the field, which is
  what `halo` is for; the rest is arithmetic `conv.unrolled` does not spell.
- A contraction such as `a @ b` is not tiled by lazyTile. An elementwise body needs only
  the expression and a tile size, because the sweep is a loop over the leading axis; a
  contraction also needs the axis to reduce over, which `a @ b` does not say. `inductor`
  routes it to cuBLAS, and a hand-tiled version belongs in a Helion body.

## Install

```sh
pip install lazyTile            # torch only
pip install lazyTile[helion]    # plus the Helion backend
```

Tests: `pytest tests/`, or `python tests/test_lazytile.py` for the same checks without
pytest.
