"""默写题: MLA (Multi-Head Latent Attention) with Decoupled RoPE & KV Cache
核心: KV 压缩至低秩潜向量 c_kv [B, T, d_latent]，解耦 RoPE key 单独缓存。
缓存格式: kv_cache = (c_kv [B, S, d_latent], k_rope [B, 1, S, d_rope])
"""
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class ModelArgs:
    d_model: int = 64
    n_heads: int = 4
    d_latent: int = 16
    d_nope: int = 16
    d_rope: int = 8
    max_seq_len: int = 64


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        raise NotImplementedError("TODO: init Q/KV down & up projections and decoupled RoPE layers")

    def forward(self, x: torch.Tensor, start_pos: int = 0, kv_cache=None):
        raise NotImplementedError("TODO: implement MLA forward")
