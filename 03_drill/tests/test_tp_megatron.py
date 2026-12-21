import torch
import torch.nn.functional as F
from _loader import load_drill_module

REF = "02_whiteboard/04_systems_serving/09_tensor_parallel_megatron.py"


def test_tp_megatron_equivalence():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    x = torch.randn(3, 8)
    w1 = torch.randn(8, 16)
    w2 = torch.randn(16, 8)
    assert torch.allclose(torch.cat(mod.column_parallel_linear(x, w1, 4), dim=-1), x @ w1, atol=1e-5)
    assert torch.allclose(mod.row_parallel_linear(list(torch.chunk(x, 2, dim=-1)), w1), x @ w1, atol=1e-5)
    assert torch.allclose(mod.tp_mlp_forward(x, w1, w2, 4), F.silu(x @ w1) @ w2, atol=1e-5)
    assert mod.plan_gqa_tp(32, 8, 4)["kv_mode"] == "shard"
    assert mod.plan_gqa_tp(32, 2, 4)["kv_mode"] == "replicate"
