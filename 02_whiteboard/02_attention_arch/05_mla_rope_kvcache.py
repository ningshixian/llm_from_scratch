from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

"""MLA（Multi-head Latent Attention） 
对 Key 和 Value 进行了低秩投影压缩，从而将推理期间的 KV Cache 显着降低为单个低维向量，
同时解耦旋转位置编码（Decoupled RoPE）以保留相对位置信息。

传统 MHA 的 KV Cache 维度为 (2, B, T, H * head_dim)
MLA.c_kv 的 KV Cache 维度为 (1, B, T, d_latent) 与 [seq_len, qk_rope_head_dim] 的 k^{PE}
"""

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, theta: float = 10000.0):
        super().__init__()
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


@dataclass
class ModelArgs:
    d_model: int = 512
    n_heads: int = 8
    # n_kv_heads: int =  2
    d_latent: int = 128          # 压缩后的低秩维度 (c_kv)
    d_nope: int = 64             # 每个头的内容向量维度 (可等于 d_model // n_heads)
    d_rope: int = 32             # 专门用于 RoPE 的独立特征维度 (通常较小，如 32 或 64)
    max_seq_len: int = 2048

class MultiHeadLatentAttention(nn.Module):
    """
    带解耦 RoPE 的 MLA 实现
    核心：KV 缓存只存低维隐变量 c_kv [B, T, d_latent] 和单头共享 k_rope [B, 1, T, d_rope]
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.n_heads = args.n_heads
        # self.num_kv_heads = num_kv_heads          # Key/Value 头数，记为 H_kv
        self.d_k = args.d_model // args.n_heads     # 简化的 head_dim
        self.d_latent = args.d_latent               # 压缩后的低秩维度 (c_kv)
        self.d_rope = args.d_rope

        # ----------------- Query 压缩与投射 -----------------
        self.W_DQ = nn.Linear(args.d_model, args.d_latent, bias=False)
        self.W_UQ = nn.Linear(args.d_latent, args.d_model, bias=False)
        self.q_norm = nn.RMSNorm(args.d_latent)
        
        # ----------------- KV 压缩与投射 -----------------
        self.W_DKV = nn.Linear(args.d_model, args.d_latent, bias=False)
        self.W_UK = nn.Linear(args.d_latent, args.d_model, bias=False) 
        self.W_UV = nn.Linear(args.d_latent, args.d_model, bias=False)
        self.kv_norm = nn.RMSNorm(args.d_latent)
        
        self.wo = nn.Linear(args.d_model, args.d_model, bias=False)
        self.dropout = nn.Dropout(0.1)
        
        # RoPE Weight
        # K 每头一样， Q每头不一样
        self.wq_up_rope = nn.Linear(args.d_latent, args.n_heads * args.d_rope , bias=False,)
        self.wk_head_rope = nn.Linear(args.d_model, args.d_rope , bias=False,)
        self.rope = RotaryEmbedding(dim=self.d_rope, max_seq_len=args.max_seq_len)

        # # 注册为模型的缓冲区，用于存储因果掩码
        # self.register_buffer('mask', torch.tril(torch.ones(max_seq_len, max_seq_len)))  # 下三角
        # self.register_buffer('mask', torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1))  # 上三角

    def forward(self, x, start_pos: int = 0, kv_cache=None):
        B, T, D = x.shape  # T: Prefill 阶段为 prompt 长度，Decode 阶段为 1
        
        # ================= 1. Query 计算 =================
        # 内容 Query (不带 RoPE)
        c_q = self.q_norm(self.W_DQ(x))
        q_nope = self.W_UQ(c_q).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # 位置 Query (带 RoPE)
        q_rope = self.wq_up_rope(c_q).view(B, T, self.n_heads, self.d_rope).transpose(1, 2)
        q_rope = self.rope(q_rope, start_pos=start_pos, seq_len=T)

        # 拼接内容向量与位置向量: [bsz, n_heads, T, d_k + d_rope]
        q = torch.cat([q_nope, q_rope], dim=-1)
        
        # ================= 2. KV 压缩与更新 KV Cache =================
        c_kv = self.kv_norm(self.W_DKV(x))  # (B, T, d_latent)
        # 单头共享位置编码计算（缓存保持单头 [B, 1, T, d_rope]）
        k_rope = self.wk_head_rope(x).unsqueeze(1)  # [B, 1, T, d_rope]
        k_rope = self.rope(k_rope, start_pos=start_pos, seq_len=T)

        if kv_cache is not None:
            c_kv_cache, k_rope_cache = kv_cache
            c_kv = torch.cat([c_kv_cache, c_kv], dim=1)        # [B, T_total, d_latent]
            k_rope = torch.cat([k_rope_cache, k_rope], dim=2)  # [B, 1, T_total, d_rope]
        new_kv_cache = (c_kv, k_rope)
        T_total = c_kv.size(1)

        # 通过上投影矩阵将低秩 c_kv 解压为全量 K_nope 和 V
        k_nope = self.W_UK(c_kv).view(B, T_total, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_UV(c_kv).view(B, T_total, self.n_heads, self.d_k).transpose(1, 2)
        k_rope_exp = k_rope.expand(-1, self.n_heads, -1, -1)   # 广播单头 k_rope 至所有头 [B, H, T_total, d_rope]
        k = torch.cat([k_nope, k_rope_exp], dim=-1)            # [B, H, T_total, d_k + d_rope]

        # # ================= Scaled Dot-Product Attention =================
        # 注意：这里的 d_k 变成了原维度 + RoPE 维度
        scores = (q @ k.transpose(-2, -1)) / (self.d_k+self.d_rope) ** 0.5  # (B, H, T, T)
        
        # # =========应用因果掩码 (将未来位置的分数设为负无穷)
        # scores.masked_fill_(self.mask.bool()[:T, :T], -torch.inf)
        
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # 5 加权求和
        # (B, H_q, T, T) @ (B, H_q, T, d_k) -> (B, H_q, T, d_k)
        context = attn @ v
        
        # 合并 heads
        context = context.transpose(1, 2).contiguous().view(B, T, -1)
        context_vec = self.wo(context)  # optional projection
        
        return context_vec, new_kv_cache


if __name__ == "__main__":
    args = ModelArgs(d_model=512, n_heads=8, d_latent=128, max_seq_len=2048)
    mla = MultiHeadLatentAttention(args)

    # 1. Prefill 阶段 (输入长度为 6 的 Prompt)
    x_prefill = torch.randn(2, 6, args.d_model)
    out_prefill, cache = mla(x_prefill, start_pos=0)
    print("Prefill 输出形状:", out_prefill.shape)   # [2, 6, 512]
    print("c_kv cache 形状:", cache[0].shape)      # [2, 6, 128]
    print("k_rope cache 形状:", cache[1].shape)    # [2, 1, 6, 32] (单头共享)

    # 2. Decode 阶段 (逐 Token 自回归生成)
    x_token = torch.randn(2, 1, args.d_model)
    out_token, cache = mla(x_token, start_pos=6, kv_cache=cache)
    print("Decode 输出形状:", out_token.shape)         # [2, 1, 512]
    print("更新后 c_kv cache 形状:", cache[0].shape)   # [2, 7, 128]
    print("更新后 k_rope cache 形状:", cache[1].shape) # [2, 1, 7, 32]