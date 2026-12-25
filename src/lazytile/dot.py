"""Lower a contraction to a Triton template, so the tile keeps it and its epilogue.

A contraction is the one op a tile body cannot hold by default. `extern_kernels` takes
whole tensors, so a cuDNN or cuBLAS call ends the fusion: the tile lands in HBM, the
epilogue costs another pass, and tiling the sweep around it buys nothing.
`conv.unrolled` fuses by giving every output channel its own reduction over the input,
which throws the contraction's data reuse away -- traffic scales with `Cout*kh*kw`, and
a 3-layer 64-channel stack over a 512x512 field measured 131 ms against cuDNN's 9.9.

Inductor already has the lowering that does both: a `tl.dot` template that blocks over
M and N, stages both operands through shared memory, keeps the accumulator in registers
and lets a pointwise consumer fuse into the epilogue. The epilogue is whatever the body
wrote -- inductor traces it, and AOTAutograd derives the backward -- so nothing here
names an activation.

Two things keep that template off a small card, and `settings` undoes both:

- `max_autotune_gemm_min_sms` floors the template at 68 SMs. Below it inductor logs
  "Not enough SMs to use max_autotune_gemm mode" and sends every contraction to ATen.
- The autotuner then benchmarks each contraction alone, where cuDNN wins by ~13% on
  sm75, and never prices in the epilogue fusion that choice forfeits. Dropping ATen
  from the backend lists makes the template the only choice.

`path` reports which instruction family the card has, so a body written once lowers to
what the hardware actually provides:

- below sm75: no `mma` for `tl.dot` to lower to.
- sm75 to sm89: `tl.dot`. Triton emits `mma.sync` on fp16 operands and plain FMA on
  fp32, since Turing has no TF32.
- sm90 and up: the template should load through TMA descriptors and contract with
  `wgmma`. `path` raises rather than running the Turing kernel and leaving most of the
  card idle; pass `arch="mma"` to take it deliberately.
"""

from __future__ import annotations

import logging

import torch

log = logging.getLogger(__name__)

MIN_CC = 75  # tl.dot needs an mma instruction, which lands on Turing
WGMMA_CC = 90  # TMA descriptor loads and wgmma, a template this module does not drive


def capability(dev=None) -> int:
    """The card's compute capability as a two-digit int, 75 for sm75."""
    major, minor = torch.cuda.get_device_capability(dev)
    return major * 10 + minor


def path(dev=None, arch: str | None = None) -> str:
    """The contraction kernel family this card takes, or why it has none.

    `arch` forces the answer, which is how an sm90 card runs the mma path on purpose
    while the wgmma one is unwritten.
    """
    if arch is not None:
        return arch
    if not torch.cuda.is_available():
        raise NotImplementedError("no CUDA device, so there is no template to lower to")
    cc = capability(dev)
    if cc < MIN_CC:
        raise NotImplementedError(
            f"sm{cc} is below sm{MIN_CC}: tl.dot has no mma instruction to lower to"
        )
    if cc >= WGMMA_CC:
        raise NotImplementedError(
            f"sm{cc} wants TMA loads and wgmma, which lazytile does not drive yet. "
            'Pass contract="dot", arch="mma" to run the sm75 template anyway.'
        )
    return "mma"


def settings(dev=None, arch: str | None = None) -> dict:
    """Inductor config that leaves a contraction nowhere to go but the Triton template.

    `max_autotune` turns the template path on without cudagraphs, which a tile sweep
    cannot use: the sweep calls the compiled body once per tile on a different crop.
    """
    path(dev, arch)
    return {
        "max_autotune": True,
        "max_autotune_gemm_min_sms": 1,
        "max_autotune_gemm_backends": "TRITON",
        "max_autotune_conv_backends": "TRITON",
    }
