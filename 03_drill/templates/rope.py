"""默写题: RoPE (rotate_half 版本)
公式: x_rot = x * cos + rotate_half(x) * sin
其中 rotate_half([x1, x2]) = [-x2, x1]
输入 x 形状: [B, n_heads, seq_len, head_dim]
"""
import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        raise NotImplementedError("TODO: precompute inv_freq, cos_cached, sin_cached")

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: split last dim into halves and return [-x2, x1]")

    def forward(self, x: torch.Tensor, start_pos: int, seq_len: int) -> torch.Tensor:
        raise NotImplementedError("TODO: apply RoPE slice [start_pos:start_pos+seq_len]")
