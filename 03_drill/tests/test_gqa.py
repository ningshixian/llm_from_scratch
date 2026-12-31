import torch
from _loader import load_drill_module

REF = "02_whiteboard/02_attention_arch/03_gqa.py"


def test_gqa_prefill_and_decode_kv_cache():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    attn = mod.GroupedQueryAttention(d_model=32, num_heads=4, num_kv_heads=2, max_seq_len=16)
    x_prefill = torch.randn(2, 6, 32)
    out, kv = attn(x_prefill)
    assert out.shape == (2, 6, 32) and torch.isfinite(out).all()
    assert kv[0].shape == (2, 2, 6, 8) and kv[1].shape == (2, 2, 6, 8)

    # 1-step decode must concatenate cleanly along seq_len using H_kv=2 heads
    x_step = torch.randn(2, 1, 32)
    out_dec, kv2 = attn(x_step, past_key_value=kv)
    assert out_dec.shape == (2, 1, 32) and torch.isfinite(out_dec).all()
    assert kv2[0].shape == (2, 2, 7, 8) and kv2[1].shape == (2, 2, 7, 8)
