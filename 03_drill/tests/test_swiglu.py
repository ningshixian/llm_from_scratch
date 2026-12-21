import torch
import torch.nn.functional as F
from _loader import load_drill_module

REF = "02_whiteboard/01_primitives/01_swiglu.py"


def test_swiglu_forward_and_grad():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    m = mod.SwiGLU_MLP(8, 16)
    x = torch.randn(2, 4, 8, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    ref = m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))
    assert torch.allclose(y, ref, atol=1e-5)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
