import math
import torch
import torch.nn.functional as F
from _loader import load_drill_module

REF = "02_whiteboard/02_attention_arch/06_online_softmax_flash_attention.py"


def test_online_softmax_and_flash_attention():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    x = torch.randn(3, 19)
    assert torch.allclose(mod.online_softmax(x, block_size=4), F.softmax(x, dim=-1), atol=1e-5)

    q = torch.randn(2, 3, 13, 8)
    k = torch.randn(2, 3, 13, 8)
    v = torch.randn(2, 3, 13, 8)
    for causal in (False, True):
        out = mod.flash_attention_forward(q, k, v, block_size=4, causal=causal)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(8)
        if causal:
            m = torch.triu(torch.ones(13, 13, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(m, float("-inf"))
        ref = F.softmax(scores, dim=-1) @ v
        assert torch.allclose(out, ref, atol=1e-5)
