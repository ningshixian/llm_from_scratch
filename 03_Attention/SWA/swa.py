import torch
import torch.nn as nn
import math


class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window_size: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        B, L, _ = x.shape
        
        # 1. 投影并拆分多头 -> [B, n_heads, L, head_dim]
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        # 2. 计算 Attention Scores -> [B, n_heads, L, L]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 3. 构造滑动因果窗口掩码 (row_idx - col_idx)
        # 条件：col <= row (因果) 且 row - col < window_size (窗口内)
        row_idx = torch.arange(L, device=x.device).unsqueeze(1)     # [L, 1]
        col_idx = torch.arange(L, device=x.device).unsqueeze(0)     # [1, L]
        diff = row_idx - col_idx                                    # [L, L]，表示每个位置的相对索引差
        
        """
        --- diff 矩阵数值 (row - col) ---
        tensor([[ 0, -1, -2, -3, -4, -5],
                [ 1,  0, -1, -2, -3, -4],
                [ 2,  1,  0, -1, -2, -3],
                [ 3,  2,  1,  0, -1, -2],
                [ 4,  3,  2,  1,  0, -1],
                [ 5,  4,  3,  2,  1,  0]])
        """
        
        # 允许关注的区域：0 <= diff < window_size
        valid_mask = (diff >= 0) & (diff < self.window_size)
        scores = scores.masked_fill(~valid_mask, float('-inf'))

        # 4. Softmax 与加权求和
        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v) # [B, n_heads, L, head_dim]

        # 5. 还原形状并通过输出层 -> [B, L, d_model]
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out_proj(out)


class SWA_GQA(nn.Module):
    def __init__(self, d_model: int, num_q_heads: int, num_kv_heads: int, window_size: int):
        super().__init__()
        assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"
        
        self.d_model = d_model
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_q_heads // num_kv_heads
        self.head_dim = d_model // num_q_heads
        self.window_size = window_size

        self.q_proj = nn.Linear(d_model, num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape

        # 1. 投影: Q 为完整头数，K/V 为分组头数
        q = self.q_proj(x).view(B, L, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # 2. GQA 核心: 将 KV 头沿 head 维度复制展开匹配 Q
        # [B, num_kv_heads, L, head_dim] -> [B, num_q_heads, L, head_dim]
        k = torch.repeat_interleave(k, repeats=self.num_queries_per_kv, dim=1)
        v = torch.repeat_interleave(v, repeats=self.num_queries_per_kv, dim=1)

        # 3. 计算 Scores 并施加 SWA 窗口因果掩码
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        row_idx = torch.arange(L, device=x.device).unsqueeze(1)     # [L, 1]
        col_idx = torch.arange(L, device=x.device).unsqueeze(0)
        diff = row_idx - col_idx
        
        valid_mask = (diff >= 0) & (diff < self.window_size)
        scores = scores.masked_fill(~valid_mask, float('-inf'))

        # 4. Softmax、加权与输出
        attn_weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)
        return self.out_proj(out)


if __name__ == "__main__":
    # 测试 Sliding Window Attention
    batch_size, seq_len, d_model = 2, 8, 16
    n_heads = 4
    window_size = 3

    swa = SlidingWindowAttention(d_model=d_model, n_heads=n_heads, window_size=window_size)
    x = torch.randn(batch_size, seq_len, d_model)
    output = swa(x)
    print("Sliding Window Attention Output shape:", output.shape)

    # 测试 SWA_GQA
    num_q_heads = 4
    num_kv_heads = 2
    swa_gqa = SWA_GQA(d_model=d_model, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, window_size=window_size)
    output_gqa = swa_gqa(x)
    print("SWA_GQA Output shape:", output_gqa.shape)
    