import torch
from _loader import load_drill_module

REF = "02_whiteboard/01_primitives/02_layernorm_and_rmsnorm.py"


def test_layernorm_and_rmsnorm():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    gamma = torch.ones(16)
    beta = torch.zeros(16)

    ln = mod.layer_norm_last_dim(x, gamma, beta, eps=1e-5)
    expected_ln = torch.nn.functional.layer_norm(x, (16,), gamma, beta, eps=1e-5)
    assert ln.shape == x.shape
    assert torch.allclose(ln, expected_ln, atol=1e-5)

    rn = mod.rms_norm_last_dim(x, gamma, eps=1e-6)
    expected_rn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * gamma
    assert rn.shape == x.shape
    assert torch.allclose(rn, expected_rn, atol=1e-5)

    layer = mod.RMSNorm(16, eps=1e-6)
    assert torch.allclose(layer(x), expected_rn, atol=1e-5)
