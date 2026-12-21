import torch
from _loader import load_drill_module

REF = "02_whiteboard/01_primitives/05_rope_rotate_half.py"


def test_rope_norm_preserving_and_relative():
    mod = load_drill_module(REF)
    torch.manual_seed(0)
    rope = mod.RotaryEmbedding(dim=16, max_seq_len=32)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    q_rot = rope(q, start_pos=0, seq_len=8)
    k_rot = rope(k, start_pos=0, seq_len=8)
    assert q_rot.shape == q.shape
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-4)

    # Shifting both start_pos by +3 preserves dot products (relative position property)
    q_shift = rope(q, start_pos=3, seq_len=8)
    k_shift = rope(k, start_pos=3, seq_len=8)
    dot1 = torch.einsum("bhid,bhjd->bhij", q_rot, k_rot)
    dot2 = torch.einsum("bhid,bhjd->bhij", q_shift, k_shift)
    assert torch.allclose(dot1, dot2, atol=1e-4)
