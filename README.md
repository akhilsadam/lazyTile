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

Copy speed is the ceiling for any scheme that crosses HBM once a step. `@tile_looped`
below crosses it once per several steps instead, and `graph=True` removes the launch
cost that sinks the small tiles here.

## Fusing steps into one pass: `@tile_looped`

A single-step sweep moves the whole field per step whatever the tile size, so on a
bandwidth-bound stencil it can only reach copy speed and stop. `@tile_looped` runs
`loops` steps inside the tile, so the field crosses HBM once a pass rather than once a
step:

```python
class Wave:
    def __init__(self, n, pad):                      # pad = loops * halo
        m = n + 2 * pad
        self.u, self.p = torch.zeros(m, m), torch.zeros(m, m)
        self.ub, self.pb = torch.zeros(m, m), torch.zeros(m, m)

@tile_looped(buf={"u": "ub", "p": "pb"}, loops=8, halo=1)
def step(w):
    u, p = w.u, w.p
    lap = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
    return 2 * u[1:-1, 1:-1] - p[1:-1, 1:-1] + C2 * lap, u[1:-1, 1:-1]

for _ in range(steps // 8):
    step(w)                                          # 8 steps, one kernel over the field
```

The body is the same arithmetic a `@tile_kernel` stencil writes, with one change: it
returns a tensor per `buf` key — the whole state the next step reads — instead of one
field. Each returned tile is `halo` smaller per side than what the body read, and the
other fields the body touches shrink alongside it, so the cone narrows by `halo` a step
and the tile needs `loops * halo` cells of context to start.

`buf` names the HBM arrays the pass ping-pongs: `{"u": "ub"}` writes the new `u` into
`ub` and swaps the two attributes afterwards. `{"u": "u"}` computes in place, which is
safe where every tile reads only cells it also writes. The temporaries between steps
never reach HBM: on the fused path they sit in the SM's own shared memory, and on the
unrolled one they land wherever inductor puts them.

The ghost frame has to be `loops * halo` wide, not one cell. A pass reads that far past
what it writes, so a one-cell frame leaves the next `loops - 1` rings unwritten and the
boundary freezes. At the full width, a fused pass is bit-identical to the single-step
sweep against the same frame — `tests/test_wave_fused.py` checks exactly that.

`smem=True` is the default, and it runs the pass as one Triton kernel holding the step
state in shared memory. `smem.fuse` builds that kernel and `trace` records the body it
runs: the record replays the body once against block proxies, turns every slice into a
`tl.gather` along the axis it moves, and writes the result out as Triton source. A body
the record cannot spell — one reaching for a tensor the sweep does not carry, or calling
something with no `tl` equivalent — raises `Unsupported` and falls back to the unrolled
path, so it keeps running at the old speed. `block=` sets the side of the loaded block
and replaces `tile=`; `smem.side` picks the largest power of two shared memory holds.

`tile=` and `graph=` act on the unrolled path alone, which is where `smem=False` sends
the pass. There the capture is not optional: a pass is `tiles * loops` dispatches, each
costing about 0.15 ms of CPU, so the sweep becomes CPU-bound long before it becomes
bandwidth-bound. The capture replays all of them from one launch, and it fixes the
addresses it writes, so it needs the `out=` buffers `tile_looped` already passes; see
`replay.Replay`. The fused path is one launch a pass and reads neither argument.

`looped.traffic(tile, loops, halo, rank)` is the bytes a step costs, in whole-field
passes, and `looped.best` minimizes it. The ratio falls as `1/loops` until the halo
catches up at `loops = tile / sqrt(2)` — far past what cache holds, so cache capacity
picks `loops`, never the halo.

### What fusing is worth

3072x3072 fp32, 12800 leapfrog steps, one Quadro T2000: 16 SMs at 1785 MHz, 1.0 MB L2,
128 GB/s on the spec sheet. `MB/step` is the model's HBM traffic and `GB/s` that traffic
over the measured time; the best row reaches 98 GB/s, so the card delivers 77% of the
sheet figure. `L1 MB/step` is what `tl.gather` stages through shared memory, against a
3.66 TB/s ceiling — 16 SMs x 32 banks x 4 B a clock x 1785 MHz. `total` is the 12800
steps end to end, the same count the single-step table above runs.

| | ms/step | MB/step | GB/s | of HBM | L1 MB/step | L1 GB/s | of L1 | peak MB | total |
|---|---|---|---|---|---|---|---|---|---|
| eager | 9.534 | 113.2 | 12 | 9% | – | – | – | 302 | 122.04 s |
| `torch.compile`, writing into the buffer | 1.154 | 113.2 | 98 | 77% | – | – | – | 151 | 14.78 s |
| `tile_kernel`, `tile=(1024, 1024)` | 2.149 | 113.2 | 53 | 41% | – | – | – | 151 | 27.50 s |
| `tile_kernel`, `tile=(256, 256)` | 37.141 | 113.2 | 3 | 2% | – | – | – | 151 | 475.40 s |
| `tile_kernel`, `tile=(256, 256)`, `graph=True` | 1.478 | 113.2 | 77 | 60% | – | – | – | 151 | 18.92 s |
| `tile_looped`, unrolled, 256, 4 loops | 1.163 | 38.9 | 33 | 26% | – | – | – | 152 | 14.89 s |
| `tile_looped`, unrolled, 256, 8 loops | 0.822 | 20.1 | 24 | 19% | – | – | – | 153 | 10.52 s |
| `tile_looped`, unrolled, 256, 16 loops | 0.888 | 10.7 | 12 | 9% | – | – | – | 154 | 11.37 s |
| `tile_looped`, unrolled, 256, 32 loops | 0.951 | 6.0 | 6 | 5% | – | – | – | 159 | 12.17 s |
| `tile_looped`, unrolled, 192, 16 loops | 1.072 | 11.1 | 10 | 8% | – | – | – | 314 | 13.73 s |
| `tile_looped`, unrolled, 512, 16 loops | 1.333 | 10.0 | 8 | 6% | – | – | – | 314 | 17.07 s |
| `tile_looped`, smem, `block=64`, 4 loops | 0.548 | 43.5 | 79 | 62% | 396 | 724 | 20% | 152 | 7.02 s |
| `tile_looped`, smem, `block=64`, 8 loops | 0.454 | 26.2 | 58 | 45% | 537 | 1183 | 32% | 153 | 5.81 s |
| **`tile_looped`, smem, `block=128`, 8 loops** | **0.381** | **21.8** | 57 | 45% | 411 | 1079 | 30% | 153 | **4.88 s** |
| `tile_looped`, smem, `block=128`, 16 loops | 0.438 | 13.1 | 30 | 23% | 537 | 1226 | 34% | 154 | 5.61 s |

Rows three and four are the thing `graph=` and `loops` each fix. A 256-cell tile over a
3072 grid is 144 tiles, and at 0.15 ms of CPU apiece the sweep spends 22 ms a step
dispatching; the capture takes that to 1.48 ms, and the loop then buys the rest.

The unrolled loop beats the best plain-PyTorch spelling by **1.4x** while moving 5.6x
fewer bytes. The two numbers disagree because the pass stops being bandwidth-bound: at 8
loops it runs at 24 GB/s of a 128 GB/s card, so what is left is launch cost. Inductor
emits one kernel per step inside the tile, which puts `tiles * loops` kernels in the
graph at about 3 us of fixed cost each (measured under WSL2) — a floor near 0.4 ms a step
that more loops cannot move. Past 8 loops the halo and that floor cancel the traffic the
loop saves.

The fused path removes that floor: one kernel a pass is one launch per tile rather than
`loops` of them, and the state between steps never leaves the SM. It runs **3.0x** faster
than the best plain-PyTorch spelling and **2.2x** faster than the unrolled loop, at 45%
of the card's spec-sheet bandwidth and 58% of the 98 GB/s it delivers. The 12800 steps
take 4.88 s end to end, against 10.52 s unrolled, 14.78 s compiled and 122.04 s eager.
`block=128` is what 64 KB of shared memory holds at fp32; `block=64` costs 0.454 because
the halo is a fixed `loops` cells a side, so a smaller block spends more of itself on the
ring and re-reads more of the field. `block=256` asks Triton for 262144 B of shared
memory — the block's own size, which is what the gather stages through — and the launch
fails, so `smem.side` caps the default at what the driver reports.

### What binds the fused pass

The `L1 GB/s` column places the fused rows at the gather rather than at DRAM. Three of the
four sit between 1079 and 1226 GB/s while their HBM traffic spreads over 2.3x, and
`block=128` at 16 loops settles it: that row moves 13.1 MB a step against 21.8 at 8 loops
and still runs 15% slower. Less DRAM traffic and more time means DRAM never binds.
`block=64` at 4 loops is the one row that it does bind, at 79 GB/s of the 98 on offer.

`tl.gather` spends the whole block to shift it by one cell. It stages all `blk**2` cells
into shared memory and reads them back indexed, where the stencil asks for the `blk` cells
of one edge. That factor of `blk` is 128x of waste at the default block, and it holds
every fused row near a third of the 3.66 TB/s ceiling.

### An A4000 against this T2000

| | SMs | clock | HBM sheet | HBM delivered | L1 at 128 B/clk |
|---|---|---|---|---|---|
| Quadro T2000, TU117 | 16 | 1785 MHz | 128 GB/s | 98 GB/s | 3.66 TB/s |
| RTX A4000, GA104 | 48 | 1562 MHz | 448 GB/s | ~360 GB/s | 9.60 TB/s |
| ratio | 3.0x | 0.88x | 3.5x | 3.7x | **2.63x** |

The fused pass binds on L1, so 2.63x is the ratio that carries: 4.88 s becomes **1.86 s**,
and 150 GB/s of the A4000's 360 leaves DRAM with room to spare. A quoted 13.4 TB/s for the
A4000's L1 runs 1.4x above the 128 B/clk figure; take that instead and the 12800 steps land
at **1.33 s**. Neither reaches 0.5 s, and no card does — 0.5 s asks 0.039 ms a step, which
at 411 MB of gather traffic a step needs 10.5 TB/s, 9.8x what this path sustains and 2.9x
this card's whole L1 ceiling.

The kernel reaches it where the card cannot. Exchange the halo rows alone instead of
gathering whole blocks and shared-memory traffic drops from 537 MB a step to 4.2 MB, which
hands the limit back to DRAM: 13.1 MB a step at 360 GB/s is 0.036 ms a step and **0.47 s**
over 12800 steps. That wants a Gluon body holding the block in registers and trading only
its edges, which this path cannot spell — `tl.gather` is the one intra-block shift Triton
exposes.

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

### How a contraction lowers: `contract=`

A contraction is the one op a tile body cannot hold by default, and `contract=` picks
which of three lowerings it takes.

`extern` is stock `torch.compile`: `nn.Conv2d` and `nn.Linear` go to cuDNN or cuBLAS.
An extern kernel takes whole tensors, so it ends the fusion — the operand must already
have an address and the result gets one. L1 and shared memory are per-SM scratch that
the kernel boundary invalidates, so an extern call means the tile left L1 by
definition, whatever the tile size.

`unroll` rewrites the convolution as a sum over its receptive field, which inductor
codegens into the surrounding ops. The fusion then completes — bias-free, the whole
stack above is one Triton kernel with one store and no buffers — but the rewrite throws
the contraction's data reuse away. A GEMM reads each input once per block of output
channels; the unrolled form gives every output channel its own reduction, so the input
is re-read `Cout*kh*kw` times. `conv.TAPS` gates it on `Cin*Cout*kh*kw`, counting the
weights because the amplification follows `Cout`, not the per-cell work.

`dot` sends the contraction to inductor's `tl.dot` template, which keeps both: the
accumulator stays in registers, both operands stage through shared memory, and whatever
pointwise op the body wrote fuses into the epilogue. Nothing in lazyTile names that op —
inductor traces it and AOTAutograd derives the backward, so `grad=True` works through
it unchanged.

`auto`, the default, unrolls below `conv.TAPS` and templates the rest.

Two inductor settings keep the template off a small card, and `dot.settings` undoes
both: `max_autotune_gemm_min_sms` floors it at 68 SMs, and the autotuner then benchmarks
each contraction in isolation, where cuDNN wins by ~13% on sm75 and the epilogue fusion
that choice forfeits never enters the comparison.

`dot.path` reports the instruction family the card has. Below sm75 there is no `mma` for
`tl.dot` to lower to; sm75 through sm89 take the template; sm90 and up should load
through TMA descriptors and contract with `wgmma`, which lazyTile does not drive yet and
`path` raises on rather than running the Turing kernel and leaving most of the card idle.
`@tile_kernel(contract="dot", arch="mma")` forces it.

### What the lowering is worth

Three 1x1 convolutions, 64 channels, 512x512 field, mish epilogue — 67 MB per
activation, so nothing fits in the 1 MB L2 and the fusion has to pay for itself.
Quadro T2000.

```
                        fp32 ms   fp16 ms   extern
compile (cudnn)          10.653    20.242
lazytile cudnn (512)     12.083    20.879        3
compile (triton)         10.796    12.478
lazytile triton (512)    12.240    13.529        0
lazytile unroll (512)   126.849                  0
```

`unroll` fuses completely and runs 13x slower: 3 layers x 64 re-reads x 67 MB is 12.9 GB
at the card's 95 GB/s, which predicts 136 ms against the 131 measured. That is the
failure the template exists to avoid. In fp16 the template beats cuDNN 1.6x, since
`tl.dot` reaches Turing's `mma.sync` while cuDNN's fp16 NCHW 1x1 path is slower than its
own fp32. In fp32 it is a wash: Turing has no TF32, so the template runs plain FMA at
~1.4 of ~3.7 TFLOP/s and removing an HBM round trip from a compute-bound kernel is free
in both directions.

The sweep itself costs ~0.15 ms of CPU per tile — bind, crop, slice, dispatch — constant,
and hidden once a tile's GPU work exceeds it. On a conv stack that means a large tile.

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

`tests/test_mnist.py`, batch 512, one forward pass, Quadro T2000. `rows` is the implicit
GEMM the tile presents, `extern` counts the cuDNN and cuBLAS calls left in the kernel,
and `*` marks the tile `gemm.tile(512)` picks.

```
channels 4 -> 16, 64 -> 32
run                       rows       ms   peak MB  kernels  extern   buf
eager                    25088    0.898      14.5
compile                  25088    0.600      14.5
extern (1, 7) *           3584    3.250       9.9        4       2     2
extern (7, 7)            25088    0.763      17.7        4       2     2
auto (1, 7) *             3584    3.039       9.5        3       0     2
auto (7, 7)              25088    0.715      14.5        3       0     2
dot (7, 7)               25088    0.833      17.7        5       0     4
unroll (7, 7)            25088    1.572      11.3        2       0     1

channels 4 -> 64, 256 -> 128
eager                    25088    3.491      55.0
compile                  25088    2.655      55.0
extern (1, 1)              512   19.932      30.4        3       2     2
extern (1, 7) *           3584    5.451      36.7        4       2     2
extern (7, 7)            25088    2.752      67.9        4       2     2
auto (1, 7) *             3584    4.716      33.2        3       0     2
auto (7, 7)              25088    2.369      53.4        3       0     2
dot (7, 7)               25088    2.713      66.2        5       0     4
unroll (7, 7)            25088    7.292      40.5        2       0     1
```

`auto` unrolls the first layer (64 and 256 taps) and templates the second (2048 and
32768), so no convolution leaves the tile at either width. On the wide stack that beats
`torch.compile` — 2.369 against 2.655 — and holds peak memory to 53 MB against 68. On
the narrow stack it loses by 0.12 ms, which is the sweep's per-tile CPU. Unrolling
everything wins nothing here and loses the wide stack by 2.7x; templating everything
pays for a contraction the first layer does not have.

A 7x7 grid at batch 512 is launch-bound, not bandwidth-bound: `ms ~ 0.4 * tiles + 0.6`,
so the whole-grid tile is fastest. The `(1, 1)` row is the cliff `gemm.tile` names — 512
rows against a 2048-row card, and 6x the time of the 4-cell floor.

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
- The sweep does not tile a contraction such as `a @ b`. An elementwise body needs only
  the expression and a tile size, because the sweep is a loop over the leading axis; a
  contraction also needs the axis to reduce over, which `a @ b` does not say. `contract=`
  chooses how inductor blocks it inside the tile, and a hand-tiled version belongs in a
  Helion body.
- `@tile_looped`'s fused path records the body as pointwise arithmetic over static
  slices. A body indexing by a tensor, reducing inside the step, or reading a tensor the
  sweep does not carry has no block to put the result in; it raises `Unsupported` and
  runs unrolled, where inductor emits a kernel per step and L2 rather than SMEM carries
  the reuse. A spatially varying coefficient is the common case: it has to follow the
  cone with a gather per step, which the record does not yet spell.
- A fused block is a power of two and shared memory caps it, so a pass writes
  `block - 2 * loops * halo` cells a side and a deep loop spends most of a small block on
  the halo. At fp32 and 64 KB that is 128 cells a side at rank 2 and 32 at rank 3.
- A CUDA graph records addresses, so `graph=True` needs `out=`, and a replay is only
  valid while the buffers stay put. `Replay` keys on data pointers and captures a graph
  per set it sees, which is what makes a two-buffer ping-pong work.
- `contract="dot"` covers sm75 through sm89. Below that `tl.dot` has no `mma` to lower
  to; sm90 and up want TMA descriptor loads and `wgmma`, which lazyTile does not drive,
  so `dot.path` raises there unless you pass `arch="mma"`.

## Install

```sh
pip install lazyTile            # torch only
pip install lazyTile[helion]    # plus the Helion backend
```

Tests: `pytest tests/`, or `python tests/test_lazytile.py` for the same checks without
pytest.
