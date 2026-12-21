import torch
from _loader import load_drill_module

REF = "02_whiteboard/02_attention_arch/09_sparse_moe_topk_router.py"


def test_sparse_moe_shape_and_grad():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    moe = mod.SparseMoE(dim=16, num_experts=4, top_k=2)
    x = torch.randn(2, 5, 16, requires_grad=True)
    out, logits = moe(x)
    assert out.shape == (2, 5, 16)
    assert logits.shape == (10, 4)
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
