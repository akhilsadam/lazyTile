"""A step body recorded as Triton source.

`tile_looped` runs `loops` steps a pass and inductor emits a kernel per step, so the
state crosses HBM between them: L1 and shared memory die at a kernel boundary, and L2
carries whatever reuse survives. One kernel a pass keeps the tile on chip, and emitting
that kernel means knowing the arithmetic. `record` runs the body once against `Blk`
proxies in place of tensors and writes down what it computed.

A `Blk` stands for a whole `BLK**rank` block of the tile plus the window of it the value
covers: `off` is where the value's first cell sits in the block, `ext` how many cells it
spans. A slice moves `off` and shrinks `ext`, and `Blk.at` realigns with `tl.gather`,
which shuffles inside the block -- the shift costs shared memory rather than a round
trip to HBM. Every value lands back at `off = halo`, where the step writes it, so the
recorded statements repeat unchanged each iteration and a pointwise op never realigns.

The record covers what the cone contract already assumes a step body is: constant slices
of the state and pointwise arithmetic over them. Anything else raises `Unsupported`, and
`tile_looped` falls back to the unrolled path.
"""

from __future__ import annotations

import torch

from lazytile.bind import Bound
from lazytile.kernel import many


class Unsupported(Exception):
    """The body does something this record cannot spell in Triton."""


# Pointwise torch calls, by the Triton that computes them. A call missing here raises
# rather than guessing a spelling: a wrong guess compiles and returns wrong numbers.
TORCH = {
    torch.abs: "tl.abs",
    torch.cos: "tl.cos",
    torch.erf: "tl.erf",
    torch.exp: "tl.exp",
    torch.floor: "tl.floor",
    torch.log: "tl.log",
    torch.maximum: "tl.maximum",
    torch.minimum: "tl.minimum",
    torch.rsqrt: "tl.rsqrt",
    torch.sigmoid: "tl.sigmoid",
    torch.sin: "tl.sin",
    torch.sqrt: "tl.sqrt",
    torch.tanh: "libdevice.tanh",
    torch.where: "tl.where",
}


def code(v) -> str:
    """The Triton text for an operand: a recorded block, or a literal that broadcasts."""
    if isinstance(v, Blk):
        return v.code
    if isinstance(v, bool):
        return repr(v)
    if isinstance(v, int | float):
        return repr(v)
    raise Unsupported(f"a step cannot mix a block with {type(v).__name__}")


def window(args) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The one window every block operand covers, or a refusal.

    Operands at different windows would need a broadcast the record does not spell;
    torch rejects most of them as a shape error anyway.
    """
    seen = {(v.off, v.ext) for v in args if isinstance(v, Blk)}
    if len(seen) != 1:
        raise Unsupported(f"operands cover {len(seen)} windows: {sorted(seen)}")
    return seen.pop()


class Record:
    """The Triton statements one step compiles to, and the index blocks they shift by."""

    def __init__(self, block: int, halo: int, rank: int):
        self.block, self.halo, self.rank = block, halo, rank
        self.centre = (halo,) * rank
        self.lines: list[str] = []  # the loop body, in order
        self.index: dict[tuple[int, int], str] = {}  # (axis, shift) -> index block name
        self.preamble: list[str] = []  # the index blocks, hoisted out of the loop

    def emit(self, expr: str, off, ext) -> Blk:
        name = f"t{len(self.lines)}"
        self.lines.append(f"{name} = {expr}")
        return Blk(self, name, off, ext)

    def shifter(self, axis: int, d: int) -> str:
        """The index block `tl.gather` takes to move `axis` by `d`, named and cached.

        The clamp keeps the gather inside the block. A cell it clamps sits within `d` of
        the block edge, which the cone has already written off, and the store masks the
        whole `loops * halo` ring away.
        """
        key = (axis, d)
        if key not in self.index:
            sign, i = ("m" if d < 0 else "p"), f"i{axis}"
            name = f"x{axis}{sign}{abs(d)}"
            held = (
                f"tl.maximum({i} + {d}, 0)" if d < 0 else f"tl.minimum({i} + {d}, {self.block - 1})"
            )
            # The other axes contribute zero, which broadcasts the index to the block.
            fill = "".join(f" + 0 * i{a}" for a in range(self.rank) if a != axis)
            self.preamble.append(f"{name} = {held}{fill}")
            self.index[key] = name
        return self.index[key]


class Blk:
    """One value inside the kernel: a Triton variable over the whole block, and the
    window of the block that value covers."""

    def __init__(self, rec: Record, code: str, off: tuple[int, ...], ext: tuple[int, ...]):
        self.rec, self.code, self.off, self.ext = rec, code, off, ext

    def __repr__(self) -> str:
        return f"Blk({self.code}, off={self.off}, ext={self.ext})"

    def at(self, off: tuple[int, ...]) -> Blk:
        """This value with its first cell moved to `off`, one gather per axis that moves."""
        v = self
        for a, (have, want) in enumerate(zip(v.off, off, strict=True)):
            if have != want:
                g = v.rec.shifter(a, have - want)
                v = v.rec.emit(f"tl.gather({v.code}, {g}, {a})", v.off, v.ext)
        return Blk(v.rec, v.code, off, v.ext)

    def __getitem__(self, idx) -> Blk:
        if not isinstance(idx, tuple):
            idx = (idx,)
        if len(idx) > len(self.ext):
            raise Unsupported(f"a step indexed {len(idx)} axes of a rank-{len(self.ext)} block")
        off, ext = list(self.off), list(self.ext)
        for a, s in enumerate(idx):
            if not isinstance(s, slice):
                raise Unsupported(f"a step indexed axis {a} by {s!r}; it has to slice")
            lo, hi, step = s.indices(ext[a])
            if step != 1:
                raise Unsupported(f"a step sliced axis {a} with step {step}")
            off[a] += lo
            ext[a] = max(hi - lo, 0)
        return Blk(self.rec, self.code, tuple(off), tuple(ext)).at(self.rec.centre)

    def __neg__(self) -> Blk:
        return self.rec.emit(f"(-{self.code})", self.off, self.ext)

    def __pow__(self, n) -> Blk:
        if isinstance(n, int) and 2 <= n <= 4:
            # libdevice.pow spends an exp/log pair on a small integer power and loses
            # bits doing it; the multiply chain is exact and cheaper.
            return self.rec.emit("(" + " * ".join([self.code] * n) + ")", self.off, self.ext)
        return self.rec.emit(f"libdevice.pow({self.code}, {code(n)})", self.off, self.ext)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        spell = TORCH.get(func)
        if spell is None:
            raise Unsupported(f"{getattr(func, '__name__', func)} has no Triton spelling here")
        if kwargs:
            raise Unsupported(f"{func.__name__} took {sorted(kwargs)}; the record takes positions")
        rec = next(a.rec for a in args if isinstance(a, cls))
        off, ext = window(args)
        return rec.emit(f"{spell}({', '.join(code(a) for a in args)})", off, ext)


def _op(sym: str, flip: bool = False):
    def run(a, b):
        x, y = (b, a) if flip else (a, b)
        off, ext = window((x, y))
        return a.rec.emit(f"({code(x)} {sym} {code(y)})", off, ext)

    return run


for _name, _sym in (("add", "+"), ("sub", "-"), ("mul", "*"), ("truediv", "/")):
    setattr(Blk, f"__{_name}__", _op(_sym))
    setattr(Blk, f"__r{_name}__", _op(_sym, flip=True))

# A comparison reflects to its mirror rather than to an `__r` form, so the pair is enough.
for _name, _sym in (("lt", "<"), ("le", "<="), ("gt", ">"), ("ge", ">=")):
    setattr(Blk, f"__{_name}__", _op(_sym))


def record(body, obj, keys: tuple[str, ...], block: int, halo: int, rank: int):
    """`body` run once against block proxies: the statements a step costs, and what it
    returned, realigned to where the step writes it.

    The proxies go into a `Bound`, so the body reads `g.u` as it always does and a
    dependent `@field` recipe runs against them too. A field the body reads but does not
    return arrives as the owner's real tensor and raises on first use -- that field would
    have to follow the cone, which costs a gather a step the record does not spell.
    """
    rec = Record(block, halo, rank)
    full = ((0,) * rank, (block,) * rank)
    try:
        out = many(body(Bound(obj, {k: Blk(rec, k, *full) for k in keys})))
    except Unsupported:
        raise
    except Exception as e:
        raise Unsupported(f"the step did not record: {e!r}") from e
    if len(out) != len(keys):
        raise Unsupported(f"a step returned {len(out)} tensors for {len(keys)} buffers")
    cone = tuple(block - 2 * halo for _ in range(rank))
    for v in out:
        if not isinstance(v, Blk):
            raise Unsupported(f"a step returned {type(v).__name__}, not a block")
        if v.ext != cone:
            raise Unsupported(f"a step returned extent {v.ext}, expected {cone}")
    return rec, tuple(v.at(rec.centre) for v in out)


__all__ = ["TORCH", "Blk", "Record", "Unsupported", "code", "record", "window"]
