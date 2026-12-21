import torch
import torch.nn.functional as F
from _loader import load_drill_module

REF = "02_whiteboard/03_posttrain_rl/05_sft_packing_4d_mask.py"


def test_packing_and_no_cross_doc_leakage():
    mod = load_drill_module(REF)
    ids, pos, docs = mod.pack_sequences([[11, 12, 13], [21, 22]], max_len=7, pad_id=0)
    assert pos.tolist() == [0, 1, 2, 0, 1, 0, 0]
    assert docs.tolist() == [1, 1, 1, 2, 2, 0, 0]

    mask = mod.build_packing_causal_mask(docs.unsqueeze(0))
    assert mask.shape == (1, 1, 7, 7)
    assert mask[0, 0, 3, 2].item() is False
    assert mask[0, 0, 4, 3].item() is True

    torch.manual_seed(0)
    q = torch.randn(1, 1, 7, 8)
    k = torch.randn(1, 1, 7, 8)
    v = torch.randn(1, 1, 7, 8)
    out1 = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, :3] += 10.0
    v2[:, :, :3] += 10.0
    out2 = F.scaled_dot_product_attention(q, k2, v2, attn_mask=mask)
    assert torch.allclose(out1[:, :, 3:5], out2[:, :, 3:5], atol=1e-6)
