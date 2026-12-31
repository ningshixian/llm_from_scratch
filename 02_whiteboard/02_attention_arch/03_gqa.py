import math
import torch
import torch.nn as nn
import torch.nn.functional as F

"""GQA (Grouped Query Attention) 
目的：减少 KV Cache 缓存占用

假设配置：$H = 32$，$H_{kv} = 8$，$d_k = 128$。
- 分组大小 $G = 32 / 8 = 4$。
- 32 个 Query 头被分成 8 个组，每组 4 个头。
- 第 0 组：Query 头 $[0, 1, 2, 3]$ 一起使用 KV 头 0。
- 第 1 组：Query 头 $[4, 5, 6, 7]$ 一起使用 KV 头 1。
依此类推……

支持
- RoPE：作用在 Q 和 K 上（非常关键！）
- KV cache
"""

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads, max_seq_len, qkv_bias=False):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        assert num_heads % num_kv_heads == 0, "num_heads 必须能被 num_kv_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads# Query 头数，记为 H_q
        self.num_kv_heads = num_kv_heads  # Key/Value 头数，记为 H_kv
        self.d_k = d_model // num_heads  # 每个头的维度，记为 head_dim
        self.repetitions = num_heads // num_kv_heads   # K/V 会被 repeat 到 Q 的头数

        # Q 全头
        self.wq = nn.Linear(d_model, num_heads * self.d_k, bias=qkv_bias)
        # K/V 少头
        self.wk = nn.Linear(d_model, num_kv_heads * self.d_k, bias=qkv_bias)
        self.wv = nn.Linear(d_model, num_kv_heads * self.d_k, bias=qkv_bias)
        self.wo = nn.Linear(d_model, d_model)

        # # 注册为模型的缓冲区，用于存储因果掩码
        # self.register_buffer('mask', torch.tril(torch.ones(max_seq_len, max_seq_len)))  # 下三角
        self.register_buffer('mask', torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1))  # 上三角
    
    # def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    #     """
    #     将形状 [B, H_kv, S, D] 的 KV 头复制 n_rep 次，
    #     输出为 [B, H_kv * n_rep, S, D]，以匹配 Query 头的数量。
    #     当 n_rep == 1 时（即 MHA），直接返回原张量。
    #     """
    #     B, H_kv, T, d_k = hidden_states.shape
    #     if n_rep == 1:
    #         return hidden_states
    #     hidden_states = hidden_states.unsqueeze(2)
    #     return (
    #         hidden_states.unsqueeze(2)  # x[:, :, 1, :, :]
    #         .expand(-1, -1, n_rep, -1, -1)    # -1 表示保持原维度
    #         .reshape(B, H_kv * n_rep, T, d_k)
    #     )

    def forward(self, x, past_key_value= None):
        B, T, D = x.shape  # T: Prefill 阶段为 prompt 长度，Decode 阶段为 1

        # 1. 线性投影 + 拆分多头
        # q: (B, T, D) -> (B, T, H_q, d_k)
        # k, v: (B, T, D) -> (B, T, H_kv, d_k)
        q = self.wq(x).view(B, T, self.num_heads, self.d_k)
        k = self.wk(x).view(B, T, self.num_kv_heads, self.d_k)
        v = self.wv(x).view(B, T, self.num_kv_heads, self.d_k)
        
        # 2. 转置(便于矩阵乘法)
        # q: (B, T, H_q, d_k) -> (B, H_q, T, d_k)
        # k, v: (B, T, H_kv, d_k) -> (B, H_kv, T, d_k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # =========施加 RoPE 旋转位置编码（只作用 Q/K）
        
        # =========使用KV缓存（必须在 repeat_interleave 之前保存，只缓存 H_kv 头！）
        # GQA 让 KV Cache 缩小到 H_kv/H，提升吞吐量
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)  # 在序列维度 T 上拼接: (B, H_kv, T_past + T_q, d_k)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)

        # =========GQA：扩展 KV 到 Q 的头数 (H_kv -> H_q)
        # [B, H_kv, S, d_k] → [B, n_heads, S, d_k]
        k = torch.repeat_interleave(k, repeats=self.repetitions, dim=1)
        v = torch.repeat_interleave(v, repeats=self.repetitions, dim=1)

        # 3 缩放点积计算（与 MHA 相同）
        # (B, H_q, T, d_k) @ (B, H_q, d_k, S) -> (B, H_q, T, S)
        scores = (q @ k.transpose(-2, -1)) / (self.d_k ** 0.5) 
        
        # 因果掩码处理（兼容 Prefill S==T 及带 cache 的 Chunked Prefill S>T）
        if T > 1:
            S = k.size(2)
            causal = torch.triu(torch.ones(T, S, dtype=torch.bool, device=x.device), diagonal=S - T + 1)
            scores.masked_fill_(causal, -torch.inf)
        
        attn = F.softmax(scores, dim=-1)
        context = attn @ v
        # (B, H_q, T, S) @ (B, H_q, S, d_k) -> (B, H_q, T, d_k)

        # 合并 heads
        context = context.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.wo(context)
        
        return output, present_kv  # 返回未扩展的 H_kv 缓存以便下次调用


if __name__ == "__main__":
    B, T, D = 2, 64, 512
    num_heads = 8
    num_kv_heads = 2  # 8个Q头，2个KV头，每组4个Q共享1组KV

    x = torch.randn(B, T, D)
    gqa = GroupedQueryAttention(
        d_model=D, 
        num_heads=num_heads, 
        num_kv_heads=num_kv_heads, 
        max_seq_len=512
    )
    out, past_kv = gqa(x)
    
    print("输入维度:", x.shape)
    print("输出维度:", out.shape)
    
    # 验证输出维度
    assert out.shape == (B, T, D), "维度校验失败！"
    print("GQA 实现验证成功！")
