"""`@field`: an attribute that carries a recipe instead of a tensor.

`@field(lazy=True)` on a method makes the attribute a `LazyField`. It holds the body and
the object it reads from, and computes nothing until something asks. `g.energy[region]`
runs the recipe on that region alone; `g.energy.tensor()` sweeps the whole grid in
tiles. The field never occupies HBM, and a recipe that reads another `LazyField` runs
that one inline, so the dependency never lands in HBM either.

`@field(lazy=False)` computes once and stores the result on the instance, for a recipe
that costs more than the memory it saves.

Arithmetic on a `LazyField` outside a kernel materializes it. Composition belongs in
another `@field` or in a `@tile_kernel` body, where it stays fused; one rule beats a
method that sometimes stays lazy.
"""

from __future__ import annotations

from lazytile.bind import RECIPE, crop, grid
from lazytile.kernel import TILE, Tile, tile_kernel


class LazyField:
    """One field's recipe, bound to the object it reads from."""

    __slots__ = ("body", "owner", "name")

    def __init__(self, body, owner, name: str):
        self.body, self.owner, self.name = body, owner, name

    def __repr__(self) -> str:
        return f"LazyField({self.name}, {self.shape})"

    def __getitem__(self, idx):
        """Only this region."""
        return self.body(crop(self.owner, idx))

    def tensor(self, tile: Tile = TILE):
        """The whole field, swept in tiles on the default backend. `tile` is a budget in
        elements, or a side per axis: `g.energy.tensor((256, 256))` sweeps in squares."""
        return tile_kernel(self.body, tile=tile)(self.owner)

    @property
    def shape(self) -> tuple[int, ...]:
        return grid(self.owner)

    def __array__(self, dtype=None):
        a = self.tensor().detach().cpu().numpy()
        return a if dtype is None else a.astype(dtype)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """`torch.fft.fft2(g.energy)` and friends: materialize, then run the global op."""
        flat = [a.tensor() if isinstance(a, LazyField) else a for a in args]
        return func(*flat, **(kwargs or {}))


setattr(LazyField, RECIPE, property(lambda self: self.body))


def _materialized(op):
    def run(self, other):
        return op(self.tensor(), other.tensor() if isinstance(other, LazyField) else other)

    return run


for _name, _op in (
    ("add", lambda a, b: a + b),
    ("sub", lambda a, b: a - b),
    ("mul", lambda a, b: a * b),
    ("truediv", lambda a, b: a / b),
    ("lt", lambda a, b: a < b),
    ("le", lambda a, b: a <= b),
    ("gt", lambda a, b: a > b),
    ("ge", lambda a, b: a >= b),
):
    setattr(LazyField, f"__{_name}__", _materialized(_op))


class _Descriptor:
    """Shared plumbing: both kinds wrap a method body and learn their attribute name."""

    def __init__(self, body):
        self.body, self.name = body, body.__name__
        self.__doc__ = body.__doc__

    def __set_name__(self, owner, name):
        self.name = name


class _Lazy(_Descriptor):
    """Behind `@field(lazy=True)`: hand back a recipe."""

    def __get__(self, obj, owner=None):
        return self if obj is None else LazyField(self.body, obj, self.name)


class _Stored(_Descriptor):
    """Behind `@field(lazy=False)`: compute once, keep it on the instance."""

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        v = self.body(obj)
        obj.__dict__[self.name] = v  # shadows the descriptor from here on
        return v


def field(body=None, *, lazy: bool = True):
    """Mark a method as a field of the object it reads from."""

    def deco(b):
        return _Lazy(b) if lazy else _Stored(b)

    return deco(body) if callable(body) else deco
