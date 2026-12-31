import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(42)

"""基于 Top-K Router 的稀疏混合专家网络 Sparse MoE
https://github.com/AviSoori1x/makeMoE/tree/main
https://www.yuque.com/ningshixian1994/llm/vzgk27n8ze58vi7g
"""

# 补 FFN Expert（Llama SwiGLU 版）：
class Expert(nn.Module):
    def __init__(self, dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or dim // 2
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj   = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoE(nn.Module):
    def __init__(self, dim=512, num_experts=8):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])  # 复用下面的 Expert

    def forward(self, x):
        B, T, d = x.shape
        weight = self.gate(x)
        weight = F.softmax(weight, dim = -1) # bsz, seq_len, num_experts

        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            output += weight[...,i].unsqueeze(-1) * expert(x)

        return output


class SparseMoE(nn.Module):
    def __init__(self, dim, num_experts, top_k):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])  # 复用下面的 Expert

    def forward(self, x):
        B, T, d = x.shape
        x_flat = x.view(-1, d)   # [B, T, d] -> [N, d], 将批次与序列长度维度合并,便于统一进行批量路由

        # 1. gate
        logits = self.gate(x_flat)                            # [N, E]
        top_k_logits, idx = logits.topk(self.top_k, dim=-1)    # [N, k] Get top-k experts
        w = top_k_logits.softmax(dim=-1)                 # [N, k] 重归一化概率

        # 2. dispatch
        out = torch.zeros_like(x_flat)   # 全 0 容器
        for exp_idx, expert in enumerate(self.experts): 
            token_idx, kth_expert = torch.where(idx == exp_idx)  # 返回满足条件的行索引（token）以及列索引（路由分发的专家）
            
            # 3. 将选中 Token 打包成批次一次性送入 FFN，充分榨干 GPU 算力
            if token_idx.numel() > 0:  #计算张量中元素总数
                expert_output = expert(x_flat[token_idx])               # 对选中当前专家的 M 个 Token 进行前向计算 [M, d]
                expert_weight = w[token_idx, kth_expert].unsqueeze(-1)  # 提取当前专家在对应 Token 上的权重并扩维 [M]­­­➔ [M, 1]
                out[token_idx] += expert_output * expert_weight         # 广播机制加权 并累加回 out 矩阵 [M, d]
        # 4. reshape
        return out.view(B, T, d), logits                           # logits 带出去算负载均衡辅助损失


# 接入 Transformer Block 伪代码示意：
# class Block(nn.Module):
#     def __init__(self, cfg):
#         super().__init__()
#         self.att = MultiHeadAttention(...)
#         self.smoe = SparseMoE(cfg["emb_dim"], cfg["num_experts"], cfg["top_k"])
#         self.norm1 = nn.LayerNorm(cfg["emb_dim"])
#         self.norm2 = nn.LayerNorm(cfg["emb_dim"])
#         self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
#
#     def forward(self, x):
#         x = x + self.att(self.norm1(x))   # Pre-norm + residual
#         smoe_out, _aux_logits = self.smoe(self.norm2(x))
#         x = x + smoe_out                  # Pre-norm + residual
#         return x


if __name__ == "__main__":
    # 测试 MoE
    batch_size, seq_len, dim = 4, 16, 64
    x = torch.randn(batch_size, seq_len, dim)

    num_experts = 4
    top_k = 2
    smoe = SparseMoE(dim=dim, num_experts=num_experts, top_k=top_k)
    output, logits = smoe(x)

    print("--- MoE Test ---")
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Logits shape:", logits.shape)
    