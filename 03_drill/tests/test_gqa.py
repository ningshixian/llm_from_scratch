import torch
from _loader import load_drill_module

REF = "02_whiteboard/02_attention_arch/03_gqa.py"


def test_gqa_forward_shape():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    attn = mod.GroupedQueryAttention(d_model=32, num_heads=4, num_kv_heads=2, max_seq_len=16)
    x = torch.randn(2, 6, 32)
    out = attn(x)
    if isinstance(out, tuple):
        out = out[0]
    assert out.shape == (2, 6, 32)
    assert torch.isfinite(out).all()
