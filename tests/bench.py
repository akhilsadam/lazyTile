"""Timing and memory helpers the benchmarks share.

`timed` reports the best round rather than the mean: another process on the card
inflates a round but cannot make one faster, and on a shared GPU the mean swings by 3x
between runs while the best holds to a few percent.
"""

from __future__ import annotations

import time

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def timed(fn, reps: int = 20, rounds: int = 3) -> float:
    """Milliseconds per call, after a warmup that pays for compilation."""
    for _ in range(3):
        fn()
    best = float("inf")
    for _ in range(rounds):
        sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        best = min(best, (time.perf_counter() - t0) * 1e3 / reps)
    return best


def peak(fn) -> float:
    """Megabytes allocated by one call, counted after a call that warms the allocator."""
    if DEV != "cuda":
        return 0.0
    fn()
    torch.cuda.reset_peak_memory_stats()
    fn()
    return torch.cuda.max_memory_allocated() / 1e6
