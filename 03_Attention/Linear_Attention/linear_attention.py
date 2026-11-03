import torch
import torch.nn as nn
import torch.nn.functional as F

"""
https://www.yuque.com/ningshixian1994/llm/qdsxtnvn3ck2l462#jpXaK
"""

# 1. 经典实现：带核函数映射与显式分母
# 利用核函数 φ(x) = elu(x) + 1 确保非负性，并通过显式计算分母来近似 Softmax 的归一化。
def linear_attention(q, k, v, eps=1e-6):
    # q, k, v: [B, H, N, D]
    phi_q = F.elu(q) + 1.0
    phi_k = F.elu(k) + 1.0

    # 利用结合律: (phi_k^T @ v) -> [B, H, D, D]
    kv = phi_k.transpose(-2, -1) @ v
    num = phi_q @ kv  # [B, H, N, D]

    # 分母: phi_q @ sum(phi_k)^T
    k_sum = phi_k.sum(dim=-2, keepdim=True)  # [B, H, 1, D]
    den = (phi_q * k_sum).sum(dim=-1, keepdim=True)  # [B, H, N, 1]

    return num / (den + eps)


# 2. Output Normalization 修正：去掉分母，使用 RMSNorm
def output_norm_linear_attention(q, k, v, eps=1e-6):
    # q, k, v: [B, H, N, D]
    d_k = q.shape[-1]
    q = q * (d_k ** -0.5)

    # 结合律计算: Q @ (K^T @ V)
    kv = k.transpose(-2, -1) @ v  # [B, H, D, D]
    out = q @ kv                   # [B, H, N, D]

    # Output Normalization (RMSNorm)
    rms = torch.sqrt(out.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out / rms


# 3. 因果掩码实现：使用前缀和 cumsum + @
def causal_linear_attention(q, k, v, eps=1e-6):
    # q, k, v: [B, H, N, D]
    d_k = q.shape[-1]
    q = q * (d_k ** -0.5)

    # 计算每个 Token 处的外积: k_t^T @ v_t -> [B, H, N, D, D]
    kv_t = k.unsqueeze(-1) @ v.unsqueeze(-2)

    # 因果前缀和 (Cumsum): 得到每个时刻累加的隐藏状态
    kv_states = torch.cumsum(kv_t, dim=2)  # [B, H, N, D, D]

    # q_t @ kv_states_t -> [B, H, N, 1, D] -> [B, H, N, D]
    out = (q.unsqueeze(-2) @ kv_states).squeeze(-2)

    # 结合 Output Normalization
    rms = torch.sqrt(out.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out / rms


B, H, N, D = 2, 4, 16, 32
q = torch.randn(B, H, N, D)
k = torch.randn(B, H, N, D)
v = torch.randn(B, H, N, D)

print("Classic:", linear_attention(q, k, v).shape)
print("OutputNorm:", output_norm_linear_attention(q, k, v).shape)
print("Causal:", causal_linear_attention(q, k, v).shape)
# 输出均为 torch.Size([2, 4, 16, 32])

