"""One Triton kernel a pass, with the step state in shared memory.

`tile_looped` hands the unrolled body to inductor, which emits a kernel per step. A
kernel boundary invalidates L1 and shared memory, so every step writes its state to HBM
and reads it back, and L2 carries whatever reuse survives. The tile never reaches the
scratch it was sized for.

This module emits one kernel for the whole pass instead. It loads the block once, runs
every step inside it with `tl.gather` moving neighbours, and stores once, so the state
between steps stays in the SM. `fuse` builds that kernel from the record `trace` takes
of the body and raises `Unsupported` on a body it cannot spell; `tile_looped` then falls
back to the unrolled path, which still fuses the steps and still works, just through L2.

`block` is the side of the loaded block and replaces `tile`: a pass writes
`block - 2*loops*halo` cells a side and reads `block`. It is a power of two because
`tl.arange` is, and it is capped by shared memory, which the gather needs a block of.

3072x3072 fp32 leapfrog, 12800 steps, Quadro T2000 (16 SMs at 1785 MHz, 64 KB of shared
memory a block, 98 GB/s of HBM delivered against a 3.66 TB/s L1 ceiling):

    torch.compile, writing into the buffer     1.154 ms/step    14.78 s
    tile_looped, unrolled, 256 x8 loops        0.822 ms/step    10.52 s
    tile_looped, smem, block=128 x8 loops      0.381 ms/step     4.88 s

block=128 is what 64 KB holds at fp32, and the default reads that limit off the card.
block=64 costs 0.454: the halo is a fixed `loops` cells a side, so a smaller block spends
more of itself on the ring and re-reads more of the field. block=256 asks for 262144 B,
which is the block's own size, and the launch fails for want of shared memory.

The gather sets the floor, never HBM. `tl.gather` stages all `block**2` cells through
shared memory to shift them one cell, where the stencil asks for the `block` cells of an
edge, so the pass moves 411 MB a step on chip against 21.8 MB off it. At 8 loops that is
1079 GB/s of a 3.66 TB/s ceiling and 57 GB/s of 98; at 16 loops HBM traffic falls to
13.1 MB and the pass still slows to 0.438, which is how the gather shows itself. Trading
edges rather than blocks takes the on-chip figure to 4.2 MB a step and hands the limit
back to HBM, but it wants a Gluon body holding the block in registers.
"""

from __future__ import annotations

import linecache
import logging
from hashlib import blake2s
from math import prod

import torch

from lazytile.trace import Unsupported, record

log = logging.getLogger(__name__)

# 3072^2 fp32, block=128, 8 loops: 4 warps 3.367 ms/step, 8 warps 0.379, 16 warps 0.386.
# A block holds BLK**rank cells however many warps carry it, so four warps give each
# thread 128 of them and the gather spills to local memory.
WARPS = 8
SMEM = 49152  # the shared memory a block gets where the driver will not say

# What the generated kernel calls its own locals. A state field by one of these names
# would shadow it and the kernel would compute something else without failing.
RESERVED = frozenset({"at", "live", "keep", "tl", "libdevice", "triton", "BLK", "LOOPS", "PAD"})


def limit(dev) -> int:
    """Shared memory a block may use, as Triton's own driver reports it."""
    try:
        import triton

        return triton.runtime.driver.active.utils.get_device_properties(dev)["max_shared_mem"]
    except Exception:  # a driver that does not answer is not a reason to refuse to run
        return SMEM


def side(dev, rank: int, itemsize: int, pad: int) -> int:
    """The largest power-of-two block whose gather scratch fits shared memory.

    `tl.gather` shuffles through a scratch the size of the block, so the block is what
    shared memory has to hold. A pass writes `block - 2*pad` cells a side, so a block at
    or under `2*pad` writes nothing and there is no size to pick.
    """
    cap = limit(dev)
    n = 2048
    while n > 2 * pad:
        if n**rank * itemsize <= cap:
            return n
        n //= 2
    raise Unsupported(f"no block over {2 * pad} cells fits {cap} B of shared memory")


def bracket(axis: int, rank: int) -> str:
    """`tl.arange` expanded so it indexes `axis` of a rank-`rank` block."""
    return "[" + ", ".join(":" if a == axis else "None" for a in range(rank)) + "]"


def source(rec, outs, keys: tuple[str, ...], rank: int) -> str:
    """The kernel text: load the block, run the recorded step `LOOPS` times, store.

    A build bakes in no shape: shape and stride arrive as arguments and `IDX` as a
    constexpr, so one kernel covers every field the recorded body sweeps.
    """
    ax = range(rank)
    args = ", ".join(
        [
            *(f"in_{k}" for k in keys),
            *(f"out_{k}" for k in keys),
            *(f"n{a}" for a in ax),
            *(f"s{a}" for a in ax),
        ]
    )
    head = [
        *(f"i{a} = tl.arange(0, BLK){bracket(a, rank)}" for a in ax),
        *(f"g{a} = tl.program_id({a}) * (BLK - 2 * PAD) + i{a}" for a in ax),
        "at = " + " + ".join(f"g{a}.to(IDX) * s{a}" for a in ax),
        "live = " + " & ".join(f"(g{a} < n{a})" for a in ax),
        *(f"{k} = tl.load(in_{k} + at, live, 0.0)" for k in keys),
        *rec.preamble,
    ]
    # Every output reads the state the step started from, so the whole next state is
    # named before any of it is bound: a body returning `u` unchanged would otherwise
    # pick up the `u` the step before it just overwrote.
    step = [
        *rec.lines,
        *(f"next_{k} = {v.code}" for k, v in zip(keys, outs, strict=True)),
        *(f"{k} = next_{k}" for k in keys),
    ]
    # The cone shrinks by `halo` a step, so the outer `PAD` ring of a block is contaminated
    # by the clamp and by whatever lay off the field; the store writes the interior alone,
    # which is also what leaves the field's ghost frame holding its boundary value.
    tail = [
        "keep = live"
        + "".join(f" & (i{a} >= PAD) & (i{a} < BLK - PAD) & (g{a} < n{a} - PAD)" for a in ax),
        *(f"tl.store(out_{k} + at, {k}, keep)" for k in keys),
    ]
    join = "\n".join
    return (
        "import triton\n"
        "import triton.language as tl\n"
        "from triton.language.extra import libdevice\n\n"
        "@triton.jit\n"
        f"def fused({args}, BLK: tl.constexpr, LOOPS: tl.constexpr, PAD: tl.constexpr,"
        " IDX: tl.constexpr):\n"
        f"{join(' ' * 4 + s for s in head)}\n"
        "    for _ in tl.range(LOOPS):\n"
        f"{join(' ' * 8 + s for s in step)}\n"
        f"{join(' ' * 4 + s for s in tail)}\n"
    )


def compiled(src: str):
    """`src` defined where `inspect` can read it back.

    Triton parses a kernel from its source file rather than from its code object, so a
    string handed to `exec` fails with "@jit functions should be defined in a Python
    file". A linecache entry answers that read without putting a file on disk; the
    `None` mtime is what keeps `linecache.checkcache` from dropping a name that never
    existed. The name hashes the source, so one body gets one entry however often it
    lowers.
    """
    path = f"<lazytile.smem.{blake2s(src.encode(), digest_size=8).hexdigest()}.py>"
    linecache.cache[path] = (len(src), None, src.splitlines(keepends=True), path)
    ns: dict = {}
    exec(compile(src, path, "exec"), ns)
    return ns["fused"]


def shaped(obj, names: tuple[str, ...], rank: int):
    """The one shape and stride every field shares, or a refusal.

    One block indexes every field, so a field laid out differently from the rest would
    need its own offset. The sweep's own fields always agree; a crop of them need not.
    """
    held = []
    for n in names:
        v = getattr(obj, n, None)
        if not isinstance(v, torch.Tensor):
            raise Unsupported(f"{n} is not a tensor")
        if v.ndim != rank:
            raise Unsupported(f"{n} has {v.ndim} axes against a rank-{rank} sweep")
        held.append((tuple(v.shape), tuple(v.stride()), v.dtype))
    if len(set(held)) != 1:
        raise Unsupported("the state and its buffers differ in shape, stride or dtype")
    return held[0]


def fuse(body, obj, buf: dict[str, str], loops: int, halo: int, rank=None, block=None, warps=WARPS):
    """A launcher running `loops` steps of `body` in one kernel, or `Unsupported`.

    The returned call advances the state and swaps each `buf` pair, which is the whole
    of what `tile_looped` does per pass: one kernel covers the grid, so there is no tile
    loop to capture and `graph=` buys nothing here.

    `rank` names the axes the block spans. Unset, it follows the state's own, which is
    what a field stored one value to a cell wants; a field carrying a leading batch or
    vector axis has to say how many of its axes the sweep splits.
    """
    import triton
    import triton.language as tl

    keys = tuple(buf)
    if rank is None:
        held = getattr(obj, keys[0], None)
        if not isinstance(held, torch.Tensor):
            raise Unsupported(f"{keys[0]} is not a tensor")
        rank = held.ndim
    if not 1 <= rank <= 3:
        raise Unsupported(f"rank {rank}; a Triton grid names at most 3 axes")
    if bad := sorted(set(keys) & RESERVED):
        raise Unsupported(f"state named {bad} would shadow the kernel's own locals")
    shape, stride, dtype = shaped(obj, keys + tuple(buf.values()), rank)
    pad = loops * halo
    blk = block or side(getattr(obj, keys[0]).device, rank, dtype.itemsize, pad)
    if blk <= 2 * pad:
        raise Unsupported(f"block {blk} writes nothing past a {pad}-cell halo")
    if blk & (blk - 1):
        raise Unsupported(f"block {blk} is not a power of two")

    rec, outs = record(body, obj, keys, blk, halo, rank)
    src = source(rec, outs, keys, rank)
    kernel = compiled(src)

    def run(obj):
        state = [getattr(obj, k) for k in keys]
        into = [getattr(obj, buf[k]) for k in keys]
        # The body records once but the field it runs against can change size between
        # passes, so the launch reads the shape it is given rather than the one recorded.
        # An offset past 2**31 wraps an int32 index silently, so a field that big pays for
        # int64 address arithmetic; Triton specializes on the constexpr, so a smaller one
        # does not.
        shape, stride = tuple(state[0].shape), state[0].stride()
        idx = tl.int64 if prod(shape) > 2**31 else tl.int32
        grid = tuple(triton.cdiv(n - 2 * pad, blk - 2 * pad) for n in shape)
        kernel[grid](*state, *into, *shape, *stride, blk, loops, pad, idx, num_warps=warps)
        for a, z in buf.items():
            va, vz = getattr(obj, a), getattr(obj, z)
            setattr(obj, a, vz)
            setattr(obj, z, va)
        return tuple(getattr(obj, k) for k in keys)

    run.source, run.block = src, blk
    run.grid = tuple(triton.cdiv(n - 2 * pad, blk - 2 * pad) for n in shape)
    run.gathers = sum("tl.gather" in s for s in rec.lines)
    return run


__all__ = ["RESERVED", "WARPS", "compiled", "fuse", "shaped", "side", "source"]
