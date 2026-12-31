import torch
from _loader import load_drill_module

REF = "02_whiteboard/02_attention_arch/05_mla_rope_kvcache.py"


def test_mla_prefill_and_decode_kv_cache():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    args = mod.ModelArgs(d_model=64, n_heads=4, d_latent=16, d_nope=16, d_rope=8, max_seq_len=32)
    mla = mod.MultiHeadLatentAttention(args)
    mla.eval()
    x_prefill = torch.randn(2, 5, 64)
    out, cache = mla(x_prefill, start_pos=0)
    assert out.shape == (2, 5, 64) and torch.isfinite(out).all()
    assert cache[0].shape == (2, 5, 16) and cache[1].shape == (2, 1, 5, 8)

    # Decode step must attend to history via updated c_kv and single-head k_rope
    x_step = torch.randn(2, 1, 64)
    out_dec, cache2 = mla(x_step, start_pos=5, kv_cache=cache)
    assert out_dec.shape == (2, 1, 64) and torch.isfinite(out_dec).all()
    assert cache2[0].shape == (2, 6, 16) and cache2[1].shape == (2, 1, 6, 8)
