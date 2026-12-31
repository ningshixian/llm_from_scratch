import math
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from .rope import RotaryEmbedding
except ImportError:
    from rope import RotaryEmbedding

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, max_seq_len=512):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        assert num_heads % num_kv_heads == 0, "num_heads 必须能被 num_kv_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.d_k = d_model // num_heads  # 每个头的维度，记为 head_dim
        self.repetitions = num_heads // num_kv_heads   # 每个 KV head 被多少个 Q head 共享

        # Q 全头
        self.wq = nn.Linear(d_model, num_heads * self.d_k, bias=False)
        # K/V 少头
        self.wk = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.wv = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(0.1)
        self.rope = RotaryEmbedding(dim=self.d_k, max_seq_len=max_seq_len)

        # causal mask（注册 buffer，一次构建）
        self.register_buffer('causal_mask', torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1))  # 上三角
    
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
    
    def forward(self, x, start_pos: int = 0, kv_cache=None):
        """start_pos: 当前输入的起始位置索引，用于 RoPE 旋转"""
        B, T, D = x.shape

        q = self.wq(x).view(B, T, self.num_heads, self.d_k)    # B, T, H, d_k
        k = self.wk(x).view(B, T, self.num_kv_heads, self.d_k) # B, T, H_kv, d_k
        v = self.wv(x).view(B, T, self.num_kv_heads, self.d_k) # B, T, H_kv, d_k
        
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # =========施加 RoPE 旋转位置编码（只作用 Q/K）
        q = self.rope(q, start_pos=start_pos, seq_len=T)
        k = self.rope(k, start_pos=start_pos, seq_len=T)

        # =========更新与维护 KV Cache（必须在 repeat_interleave 之前保存 H_kv 缓存）
        # GQA 让 KV Cache 缩小到 H_kv/H，提升吞吐量
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)  # 拼接在 seq_len 维度: (B, H_kv, T_past + T_q, d_k)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)
        
        # =========GQA：扩展 KV 到 Q 的头数
        # [B, H_kv, S, d_k] → [B, n_heads, S, d_k]
        k = torch.repeat_interleave(k, repeats=self.repetitions, dim=1)
        v = torch.repeat_interleave(v, repeats=self.repetitions, dim=1)

        # 计算注意力（与 MHA 相同）
        scores = (q @ k.transpose(-2, -1)) / (self.d_k ** 0.5)    # (B, H, T, S)
        
        # 因果掩码处理（兼容 Prefill 与带 cache 的 Chunked Prefill）
        if T > 1:
            S = k.size(2)
            causal = torch.triu(torch.ones(T, S, dtype=torch.bool, device=x.device), diagonal=S - T + 1)
            scores.masked_fill_(causal, -torch.inf)
        
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = attn @ v  # (B, H, T, d_k)

        # 合并 heads
        context = context.transpose(1, 2).contiguous().view(B, T, -1)
        output = self.wo(context)
        
        return output, present_kv  # 返回未扩展的 H_kv 缓存以便下次调用


if __name__ == "__main__":
    # 配置参数
    d_model = 128
    n_heads = 8
    n_kv_groups = 2  # 8个Q头，2个KV头，每组4个Q共享1组KV

    # 初始化模型
    model = GroupedQueryAttention(
        d_model=d_model,
        num_heads=n_heads,
        num_kv_heads=n_kv_groups,
    ).to(device)

    # 1. Prefill 阶段 (输入 Prompt, 长度为 5)
    prompt_len = 5
    x_prompt = torch.randn(1, prompt_len, d_model, device=device)   # B,T,D 
    out_prefill, kv_cache = model(x_prompt, start_pos=0, kv_cache=None)
    
    print("Prefill 输出形状:", out_prefill.shape)                  # [1, 5, 128]
    print("KV Cache 形状 (Key):", kv_cache[0].shape)              # [1, 2, 5, 16]

    # 2. Decode 阶段单步推进 (逐 token 生成)
    curr_pos = prompt_len
    x_step = torch.randn(1, 1, d_model, device=device)            # 单个生成 token
    out_step, kv_cache = model(x_step, start_pos=curr_pos, kv_cache=kv_cache)
    
    print("Decode 单步输出形状:", out_step.shape)                  # [1, 1, 128]
    print("更新后 KV Cache 形状 (Key):", kv_cache[0].shape)        # [1, 2, 6, 16]