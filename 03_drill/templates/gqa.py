"""默写题: Grouped Query Attention (GQA)
要求: Q 有 num_heads 个头，K/V 有 num_kv_heads 个头，支持因果掩码与可选 past_key_value。
缓存格式: past_key_value / present_kv 存未扩展的 [B, num_kv_heads, S, head_dim] 张量，仅在注意力计算前用 repeat_interleave 扩展至 num_heads。
输入 x: [B, T, d_model] -> 输出 (out [B, T, d_model], present_kv)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, max_seq_len: int, qkv_bias: bool = False):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        raise NotImplementedError("TODO: init wq, wk, wv, wo and causal mask buffer")

    def forward(self, x: torch.Tensor, past_key_value=None):
        raise NotImplementedError("TODO: implement GQA forward")
