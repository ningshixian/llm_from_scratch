import torch
from _loader import load_drill_module

REF = "02_whiteboard/03_posttrain_rl/02_lora_and_weight_merge.py"


def test_lora_freeze_and_idempotent_merge():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    layer = mod.LoRALayer(16, 32, rank=4, lora_alpha=8)
    assert not layer.linear.weight.requires_grad
    assert mod.count_trainable_parameters(layer) == 4 * (16 + 32)
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.1)
    x = torch.randn(3, 5, 16)
    y_before = layer(x)
    layer.merge_weights()
    y_after = layer(x)
    layer.merge_weights()  # idempotent
    y_after2 = layer(x)
    assert torch.allclose(y_before, y_after, atol=1e-5)
    assert torch.allclose(y_after, y_after2, atol=1e-5)
