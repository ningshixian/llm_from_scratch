import math
import torch
import torch.nn.functional as F
from _loader import load_drill_module

REF = "02_whiteboard/04_systems_serving/03_vllm_paged_attention.py"


def test_paged_kv_matches_dense_attention():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    mgr = mod.PagedKVCacheManager(num_blocks=8, block_size=3, num_kv_heads=2, head_dim=4)
    req = mod.RequestState(request_id=1, prompt_len=5)
    k = torch.randn(5, 2, 4)
    v = torch.randn(5, 2, 4)
    mgr.allocate_for_prefill(req, k, v)
    assert len(req.block_table) == 2

    k_new = torch.randn(2, 4)
    v_new = torch.randn(2, 4)
    mgr.append_for_decode(req, k_new, v_new)
    k_all = torch.cat([k, k_new.unsqueeze(0)], dim=0)
    v_all = torch.cat([v, v_new.unsqueeze(0)], dim=0)

    q = torch.randn(2, 4)
    out = mgr.paged_attention_decode(req, q)
    scores = torch.einsum("hd,shd->hs", q, k_all) / math.sqrt(4)
    ref = torch.einsum("hs,shd->hd", F.softmax(scores, dim=-1), v_all)
    assert torch.allclose(out, ref, atol=1e-5)

    mgr.release(req)
    assert len(mgr.free_blocks) == 8
