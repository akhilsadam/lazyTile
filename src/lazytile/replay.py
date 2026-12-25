"""Capture a sweep as a CUDA graph, so the tile loop costs one call instead of one per tile.

A sweep spends ~0.15 ms of CPU per tile on bind, crop, slice and dispatch. One tile over
a whole field hides that; a temporal loop cannot, because the tile has to be small enough
to stay in cache between steps and a field then holds hundreds of them. Measured on a
3072x3072 wave field in 256-cell tiles, 16 steps per pass: 2.57 ms per step as a python
loop, 1.11 ms replayed.

A capture fixes the addresses it reads and writes, so `Replay` keys on them. A ping-pong
alternates between two sets of buffers and gets one graph each, both drawing on one
memory pool. Capture records without running, so the pass that captures replays straight
away and every pass advances the state exactly once.

`warmup` passes run on a side stream first, which the capture needs and which also does
real work: the caller sees `warmup` ordinary passes before the first replay.
"""

from __future__ import annotations

import torch

from lazytile.bind import tensors


def addrs(obj, out) -> tuple[int, ...]:
    """The pointers a pass touches, as the key a captured graph stands for."""
    held = tuple(v.data_ptr() for v in tensors(obj).values())
    return held + tuple(v.data_ptr() for v in out)


class Replay:
    """Graphs for the pointer sets a kernel has been called on, captured on demand."""

    def __init__(self, warmup: int = 3):
        self.warmup = warmup
        self.graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self.seen: dict[tuple, int] = {}
        self.pool = None

    def __call__(self, run, key: tuple) -> None:
        g = self.graphs.get(key)
        if g is not None:
            g.replay()
            return
        n = self.seen.get(key, 0) + 1
        self.seen[key] = n
        # The warmup passes are real passes, so a side stream runs them rather than a
        # throwaway copy of the field: capture needs the stream, the caller needs the work.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            if n <= self.warmup:
                run()
        torch.cuda.current_stream().wait_stream(s)
        if n <= self.warmup:
            return
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            run()
        self.pool = g.pool()
        self.graphs[key] = g
        g.replay()
