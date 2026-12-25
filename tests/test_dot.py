"""`contract=` lowerings: same numbers, same gradients, different kernels.

The epilogue here is mish, `x * tanh(softplus(x))`, so no lowering can special-case it.
Inductor traces whatever the body wrote and AOTAutograd derives the backward, which is
the point of sending the contraction to a template rather than writing a kernel with an
activation baked into it.
"""

import pytest
import torch
from torch import nn

from bench import DEV

from lazytile import dot, tile_kernel
from lazytile.fusion import traffic

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
TOL = 2e-4


def mish(x):
    return x * torch.tanh(nn.functional.softplus(x))


class Stack(nn.Module):
    """Convolutions at one resolution, so the grid is the field and a tile carries the
    whole chain. `wide` picks a contraction either side of `conv.TAPS`."""

    def __init__(self, n=64, c=32, depth=2, wide=True, dev=DEV):
        super().__init__()
        self.grid = (n, n)
        c_in = c if wide else 2
        self.convs = nn.ModuleList(
            [nn.Conv2d(c_in if i == 0 else c, c, 1) for i in range(depth)]
        )
        self.to(dev)
        self.x = torch.randn(1, c_in, n, n, device=dev)


def chain(s):
    y = s.x
    for cv in s.convs:
        y = mish(cv(y))
    return y


# ---- the arch gate --------------------------------------------------------
@pytest.mark.parametrize("cc,word", [(70, "below"), (90, "wgmma"), (120, "wgmma")])
def test_path_refuses_a_card_it_has_no_template_for(monkeypatch, cc, word):
    """sm75 through sm89 run `tl.dot`. Below that there is no mma to lower to; at sm90
    the template should load through TMA and contract with wgmma, so `path` raises
    rather than running the Turing one and leaving the card idle."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dot, "capability", lambda dev=None: cc)
    with pytest.raises(NotImplementedError, match=word):
        dot.path()
    with pytest.raises(NotImplementedError, match=word):
        dot.settings()
    assert dot.path(arch="mma") == "mma"  # forced, for a caller that wants it anyway


@cuda
def test_settings_name_the_knobs_that_open_the_template():
    """The 68-SM floor and the ATen choice are what keep the template off a small card."""
    cfg = dot.settings()
    assert cfg["max_autotune_gemm_min_sms"] == 1
    assert "ATEN" not in cfg["max_autotune_gemm_backends"]
    assert "ATEN" not in cfg["max_autotune_conv_backends"]


def test_an_unknown_contract_is_rejected():
    from lazytile.backend import _inductor

    with pytest.raises(ValueError, match="contract"):
        _inductor(chain, contract="cudnn")


# ---- the lowerings --------------------------------------------------------
@cuda
@pytest.mark.parametrize("how", ["extern", "dot", "unroll", "auto"])
@pytest.mark.parametrize("wide", [True, False])
def test_every_contract_matches_eager(how, wide):
    s = Stack(wide=wide)
    want = chain(s)
    got = tile_kernel(tile=(32, 32), contract=how)(chain)(s)
    torch.testing.assert_close(got, want, atol=TOL, rtol=TOL)


@cuda
def test_the_template_keeps_the_contraction_out_of_an_extern():
    """`extern` ends the fusion at every convolution; `dot` ends it nowhere. The
    epilogue is mish either way, so the difference is the lowering, not the body."""
    s = Stack(wide=True)
    ext = traffic(tile_kernel(tile=(32, 32), contract="extern")(chain), s, tile=(32, 32))
    tpl = traffic(tile_kernel(tile=(32, 32), contract="dot")(chain), s, tile=(32, 32))
    assert ext.externs == len(s.convs)
    assert tpl.externs == 0


@cuda
def test_auto_unrolls_a_narrow_contraction_and_templates_a_wide_one():
    """The gate counts weights, so it tracks the input re-read the unrolled form pays."""
    from lazytile import conv

    assert conv.taps(_fake(8, 2, 1)) <= conv.TAPS  # narrow: 16 taps
    assert conv.taps(_fake(64, 64, 1)) > conv.TAPS  # wide: 4096 taps
    # Cout alone is enough to push it over, which the old Cin*kh*kw count missed.
    assert conv.taps(_fake(512, 8, 1)) > conv.TAPS


def _fake(cout, cin, k):
    node = torch.fx.Graph().placeholder("w")
    node.meta["example_value"] = torch.empty(cout, cin, k, k, device="meta")
    return node


# ---- autograd through a traced epilogue -----------------------------------
@cuda
@pytest.mark.parametrize("how", ["extern", "dot", "unroll"])
def test_gradients_survive_every_contract(how):
    """The backward of mish is nothing lazytile wrote. AOTAutograd traces it, and the
    template's own backward contractions take the same lowering as the forward."""
    s = Stack(n=32, c=16, depth=2)
    s.x.requires_grad_(True)
    ref = [p.detach().clone() for p in s.parameters()]
    chain(s).square().sum().backward()
    want = ([p.grad.clone() for p in s.parameters()], s.x.grad.clone())

    for p in s.parameters():
        p.grad = None
    s.x.grad = None
    tile_kernel(tile=(16, 16), contract=how, grad=True)(chain)(s).square().sum().backward()

    got_p, got_x = [p.grad for p in s.parameters()], s.x.grad
    for a, b in zip(got_p, want[0], strict=True):
        torch.testing.assert_close(a, b, atol=TOL, rtol=TOL)
    torch.testing.assert_close(got_x, want[1], atol=TOL, rtol=TOL)
    for p, before in zip(s.parameters(), ref, strict=True):
        torch.testing.assert_close(p.detach(), before)  # the sweep mutated no weights
