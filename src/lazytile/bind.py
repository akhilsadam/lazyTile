"""Binding an object's tensors to a crop of the grid.

A recipe reads `g.u`, never a tensor it was handed, so running one over a tile means
giving it an object whose tensors are already cropped. `crop` builds that view; `Bound`
serves the reads. The crop happens here, outside any traced body, which is what lets a
compiled kernel see one fixed shape across a whole sweep.

Nothing in this module knows about recipes. An attribute that carries one advertises it
as `__lazytile_recipe__`, so a dependent field runs inline without this layer importing
the layer above it.
"""

from __future__ import annotations

import inspect

import torch

RECIPE = "__lazytile_recipe__"
OWNER = "__lazytile_owner__"
GRID = "__lazytile_grid__"
HELD = (OWNER, GRID)


def tensors(obj) -> dict[str, torch.Tensor]:
    """The grid-sized tensors the object stores, by name. A parameter held as one value
    broadcasts, so it stays out and travels as a number rather than as a field."""
    return {k: v for k, v in vars(obj).items() if isinstance(v, torch.Tensor) and v.numel() > 1}


class Bound:
    """`owner` with `fields` standing in for the tensors it stores.

    The cropped tensors go straight into the instance dict, so a recipe reads them as
    ordinary attributes and Dynamo guards on them as ordinary tensor inputs; behind
    `__slots__` and a `__getattr__` it cannot guard the frame at all. Everything else
    falls through to the owner: an attribute carrying a recipe runs that recipe against
    this same `Bound`, so a chain of dependent fields stays inside one graph, and a
    method of `owner` rebinds here, so `g.total()` reads the same cropped tensors.
    """

    def __init__(self, owner, fields: dict[str, torch.Tensor], shape=None):
        self.__dict__.update(fields)
        self.__dict__[OWNER] = owner
        self.__dict__[GRID] = shape

    def __repr__(self) -> str:
        owner = self.__dict__[OWNER]
        held = sorted(k for k in self.__dict__ if k not in HELD)
        return f"Bound({type(owner).__name__}, {held})"

    def __getattr__(self, name):
        v = getattr(self.__dict__[OWNER], name)
        recipe = getattr(v, RECIPE, None)
        if recipe is not None:
            return recipe(self)
        if inspect.ismethod(v) and v.__self__ is self.__dict__[OWNER]:
            return v.__func__.__get__(self)
        return v


def rebind(obj: Bound, fields: dict[str, torch.Tensor], drop=()) -> Bound:
    """`obj` with `fields` replacing the tensors of the same name and `drop` removed.

    A time loop inside a tile rebinds the state each iteration: the body reads `g.u`
    whichever step it is on, so one body serves every step without taking tensors as
    arguments. The grid goes unset, so it follows the tensors as the cone shrinks.
    """
    held = {k: v for k, v in obj.__dict__.items() if k not in HELD and k not in drop}
    return Bound(obj.__dict__[OWNER], held | fields, None)


def grid(obj) -> tuple[int, ...]:
    """The field shape: what the owner declares as `grid` or `shape`, else the broadcast
    of the tensors it stores. A sweep needs it to know how far to go.

    A `Bound` answers for the region it covers, not for the whole field, or a sweep over
    a region would run off the end of the crop. A crop taken against a known grid
    carries the region's extent; one taken by hand falls back to its tensors, which only
    agrees with the grid where the owner stores every field at grid resolution.
    """
    if isinstance(obj, Bound):
        g = obj.__dict__[GRID]
        if g is not None:
            return g
    else:
        for name in ("grid", "shape"):
            g = getattr(obj, name, None)
            if g is not None:
                return tuple(g)
    shapes = [tuple(v.shape) for v in tensors(obj).values()]
    if not shapes:
        raise ValueError(f"{type(obj).__name__} stores no field; give it .grid")
    return tuple(torch.broadcast_shapes(*shapes))


def stretch(s: slice, dim: int, n: int) -> slice:
    """`s`, a slice of an `n`-cell axis, rescaled to an axis holding `dim` cells.

    A tensor stored at `r` cells per grid cell -- the image under a stack of
    `pixel_unshuffle`s, say -- covers the same region with `r` times the slice. An axis
    that is not a whole multiple of the grid's is not a resolution of it, so it stays
    whole: that is what keeps a weight, a bias and a broadcast parameter out of the crop.
    """
    r, rem = divmod(dim, n)
    if rem or r < 1:
        return slice(None)
    if r == 1 or s.start is None:
        return s
    return slice(s.start * r, s.stop * r)


def take(v: torch.Tensor, idx, shape: tuple[int, ...] | None = None):
    """`v[idx]`, aligned to `v`'s axes and rescaled to its resolution.

    `idx` indexes the grid's leading axes; a tensor aligns to the grid from the right,
    the way broadcasting does. A field short of a leading axis repeats along it, so a
    sweep crops it by the trailing slices of the tile; batch and channel axes sit ahead
    of the grid's and stay whole. `shape`, the grid `idx` is written against, turns on
    both the alignment and the rescaling: a caller indexing a field by hand passes none
    and gets the slice it wrote.
    """
    if not isinstance(idx, tuple):
        idx = (idx,)
    if shape is None:
        return v[idx[max(0, len(idx) - v.ndim) :]]
    off = len(shape) - v.ndim  # the grid axis `v`'s axis 0 lines up with
    out = [slice(None)] * v.ndim
    for i, s in enumerate(idx):
        if 0 <= i - off < v.ndim:
            out[i - off] = stretch(s, v.shape[i - off], shape[i])
    return v[tuple(out)]


def extent(idx, shape: tuple[int, ...]) -> tuple[int, ...]:
    """The grid a crop covers: the index's reach along the axes it names, the rest whole."""
    if not isinstance(idx, tuple):
        idx = (idx,)
    # strict=False: `idx` names the leading axes, and the ones past it stay whole.
    cut = (len(range(*s.indices(n))) for s, n in zip(idx, shape, strict=False))
    return (*cut, *shape[len(idx) :])


def crop(obj, idx=slice(None), shape: tuple[int, ...] | None = None) -> Bound:
    """`obj` with every stored tensor cropped to `idx`. The crops are views, so this
    costs nothing until a recipe reads one. `shape` is the grid `idx` indexes, which a
    sweep passes so that a tensor stored at another resolution crops to the same region."""
    sub = extent(idx, shape) if shape is not None else None
    if isinstance(obj, Bound):
        owner = obj.__dict__[OWNER]
        held = {k: take(v, idx, shape) for k, v in obj.__dict__.items() if k not in HELD}
        return Bound(owner, held, sub)
    return Bound(obj, {k: take(v, idx, shape) for k, v in tensors(obj).items()}, sub)
