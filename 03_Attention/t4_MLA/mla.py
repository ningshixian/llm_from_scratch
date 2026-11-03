from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

"""MLA（Multi-head Latent Attention） 
对 Key 和 Value 进行了低秩投影压缩，从而将推理期间的 KV Cache 显着降低为单个低维向量，
不含 RoPE 的极简 MLA 实现
"""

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
    不含 RoPE 的极简 MLA 实现
    核心：KV 缓存只存维度为 kv_lora_rank 的隐变量向量 c_kv
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.n_heads = args.n_heads
        # self.num_kv_heads = num_kv_heads          # Key/Value 头数，记为 H_kv
        self.d_k = args.d_model // args.n_heads     # 简化的 head_dim
        self.d_latent = args.d_latent               # 压缩后的低秩维度 (c_kv)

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

        # # 注册为模型的缓冲区，用于存储因果掩码
        # self.register_buffer('mask', torch.tril(torch.ones(max_seq_len, max_seq_len)))  # 下三角
        # self.register_buffer('mask', torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1))  # 上三角

    def forward(self, x, start_pos: int = 0, kv_cache=None):
        B, T, D = x.shape  # T: Prefill 阶段为 prompt 长度，Decode 阶段为 1
        
        # ================= 1. Query 计算 =================
        # 内容 Query (不带 RoPE)
        c_q = self.q_norm(self.W_DQ(x))
        q = self.W_UQ(c_q).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # ================= 2. KV 计算 =================
        # KV 隐变量
        c_kv = self.kv_norm(self.W_DKV(x))  # (B, T, d_latent)
        # 通过上投影矩阵将低秩 c_kv 解压为全量 K 和 V
        k = self.W_UK(c_kv).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_UV(c_kv).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # ================= 3. 更新 KV Cache =================
        # (只缓存低维度的 c_kv，大幅节省显存)
        if kv_cache is not None:
            c_kv = torch.cat([kv_cache, c_kv], dim=1)  # [B, T, d_latent]

        # # ================= Scaled Dot-Product Attention =================
        scores = (q @ k.transpose(-2, -1)) / (self.d_k ** 0.5)  # (B, H, T, T)
        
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
        
        return context_vec, c_kv


if __name__ == "__main__":
    args = ModelArgs(d_model=512, n_heads=8, d_latent=128, max_seq_len=2048)
    mla = MultiHeadLatentAttention(args)

    # 1. Prefill 阶段 (输入长度为 6 的 Prompt)
    x_prefill = torch.randn(2, 6, args.d_model)
    out_prefill, cache = mla(x_prefill, start_pos=0)
    print("Prefill 输出形状:", out_prefill.shape)
    print("c_kv cache 形状:", cache[0].shape)      # [2, 6, 128]
    print("k_rope cache 形状:", cache[1].shape)    # [2, 8, 6, 64]

    # 2. Decode 阶段 (逐 Token 自回归生成)
    x_token = torch.randn(2, 1, args.d_model)
    out_token, cache = mla(x_token, start_pos=6, kv_cache=cache)
    print("Decode 输出形状:", out_token.shape)
    print("更新后 c_kv cache 形状:", cache[0].shape)   # [2, 7, 128]
    print("更新后 k_rope cache 形状:", cache[1].shape) # [2, 8, 7, 64]