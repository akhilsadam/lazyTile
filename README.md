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

- A kernel body returns one tensor, and its leading axis has to match the crop's. A
  reduction over the whole grid belongs outside the sweep, on the assembled result.
- The sweep splits the leading axis only.
- Every sweep runs one grid row through the body eagerly to size the output. That is the
  grid's width in elements, so it disappears against the sweep on any real grid.
- `tensors()` reads the instance `__dict__`, so a tensor held behind a property or on the
  class is not cropped.
- Arithmetic on a `LazyField` outside a kernel materializes it. Compose inside another
  `@field` or a `@tile_kernel` body, where it stays fused.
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
