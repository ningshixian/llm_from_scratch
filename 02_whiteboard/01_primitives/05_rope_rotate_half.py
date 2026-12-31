import torch
import torch.nn as nn

"""
RoPE 的做法不是给 token 额外加一个位置向量，而是把位置信息写进查询（Query，Q）和键（Key，K）的旋转里，让注意力点积感知相对距离。

RoPE 只作用在 Q 和 K 上，本实现采用 HF/LLaMA 的 split-half 前后半维配对 (x_i, x_{i+d/2})
(x1, x2) → (x1*cos - x2*sin, x1*sin + x2*cos)

RoPE 高效工程实现✔
x_rot = (x * cos) + (rotate_half(x) * sin)
其中 rotate_half(x) 将后半部分维度取负并与前半部分正交互换：[-x2, x1]。
"""

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "dim 必须是偶数以便进行旋转"
        self.dim = dim
        # 计算旋转频率: [dim // 2]
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        
        # 预计算位置网格
        t = torch.arange(max_seq_len, dtype=torch.float)
        freqs = torch.outer(t, self.inv_freq)  # 外积每个位置的角度: [max_seq_len, dim // 2]
        # [max_seq_len, dim] -> 拼接为 [cos, cos, ...], [sin, sin, ...] 配合旋转
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        # 将后半部分维度取负并与前半部分正交互换：[-x2, x1]
        x1 = x[..., : self.dim // 2]
        x2 = x[..., self.dim // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: torch.Tensor, start_pos: int, seq_len: int) -> torch.Tensor:
        # x: [B, n_heads, seq_len, head_dim]
        # 扩展 cos, sin 维度以适配广播: (1, 1, seq_len, head_dim)
        cos = self.cos_cached[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(1)
        sin = self.sin_cached[start_pos : start_pos + seq_len, :].unsqueeze(0).unsqueeze(1)
        return (x * cos) + (self._rotate_half(x) * sin)


if __name__ == "__main__":
    # 测试
    B, n_heads, seq_len, head_dim = 2, 4, 8, 16
    x = torch.randn(B, n_heads, seq_len, head_dim)
    rope = RotaryEmbedding(dim=head_dim, max_seq_len=16)
    out = rope(x, start_pos=0, seq_len=seq_len)
    print("Input shape:", x.shape)
    print("Output shape:", out.shape)
