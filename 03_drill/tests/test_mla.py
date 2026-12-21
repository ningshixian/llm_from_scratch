import torch
from _loader import load_drill_module

REF = "02_whiteboard/02_attention_arch/05_mla_rope_kvcache.py"


def test_mla_forward_shape():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    args = mod.ModelArgs(d_model=64, n_heads=4, d_latent=16, d_nope=16, d_rope=8, max_seq_len=32)
    mla = mod.MultiHeadLatentAttention(args)
    x = torch.randn(2, 5, 64)
    out = mla(x)
    if isinstance(out, tuple):
        out = out[0]
    assert out.shape == (2, 5, 64)
    assert torch.isfinite(out).all()
