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

    def __init__(self, owner, fields: dict[str, torch.Tensor]):
        self.__dict__.update(fields)
        self.__dict__[OWNER] = owner

    def __repr__(self) -> str:
        owner = self.__dict__[OWNER]
        return f"Bound({type(owner).__name__}, {sorted(k for k in self.__dict__ if k != OWNER)})"

    def __getattr__(self, name):
        v = getattr(self.__dict__[OWNER], name)
        recipe = getattr(v, RECIPE, None)
        if recipe is not None:
            return recipe(self)
        if inspect.ismethod(v) and v.__self__ is self.__dict__[OWNER]:
            return v.__func__.__get__(self)
        return v


def grid(obj) -> tuple[int, ...]:
    """The field shape: what the owner declares as `grid` or `shape`, else the broadcast
    of the tensors it stores. A sweep needs it to know how far to go.

    A `Bound` answers from the crop it holds. Asking its owner would report the whole
    grid, and a sweep over a region would then run off the end of the crop.
    """
    if not isinstance(obj, Bound):
        for name in ("grid", "shape"):
            g = getattr(obj, name, None)
            if g is not None:
                return tuple(g)
    shapes = [tuple(v.shape) for v in tensors(obj).values()]
    if not shapes:
        raise ValueError(f"{type(obj).__name__} stores no field; give it .grid")
    return tuple(torch.broadcast_shapes(*shapes))


def take(v: torch.Tensor, idx):
    """`v[idx]`, right-aligned when `idx` names more axes than `v` has. A field stored
    one rank below the grid broadcasts along the trailing axes, so a 2D or 3D sweep has
    to crop it by the trailing slices of the tile."""
    if isinstance(idx, tuple) and len(idx) > v.ndim:
        idx = idx[len(idx) - v.ndim :]
    return v[idx]


def crop(obj, idx=slice(None)) -> Bound:
    """`obj` with every stored tensor cropped to `idx`. The crops are views, so this
    costs nothing until a recipe reads one."""
    if isinstance(obj, Bound):
        owner = obj.__dict__[OWNER]
        return Bound(owner, {k: take(v, idx) for k, v in obj.__dict__.items() if k != OWNER})
    return Bound(obj, {k: take(v, idx) for k, v in tensors(obj).items()})
