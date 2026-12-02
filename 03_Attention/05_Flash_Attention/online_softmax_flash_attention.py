"""
Online Softmax 与 FlashAttention 前向分块裸代码实现

覆盖高频考点：
1. Online Softmax（一趟遍历流式更新最大值 m 与指数和 l）
2. FlashAttention 分块前向（逐 Q tile 扫描 K/V tiles，不落盘 N x N 分数矩阵）
3. 跨分块重标定公式：
   m_new = max(m_old, rowmax(S_ij))
   alpha = exp(m_old - m_new)
   P_ij  = exp(S_ij - m_new)
   l_new = alpha * l_old + rowsum(P_ij)
   O_new = (alpha * l_old * O_old + P_ij @ V_j) / l_new
"""

import math
import torch


def online_softmax(x: torch.Tensor, block_size: int = 4) -> torch.Tensor:
    """对最后一维按 block_size 分块执行两趟 Online Softmax（先求全局 m, l，再归一化）。"""
    assert block_size > 0
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.size(-1))
    N, D = x_2d.shape

    m = torch.full((N, 1), float("-inf"), device=x.device, dtype=x.dtype)
    l = torch.zeros((N, 1), device=x.device, dtype=x.dtype)

    for j in range(0, D, block_size):
        x_tile = x_2d[:, j:j + block_size]
        tile_max = x_tile.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, tile_max)
        l = l * torch.exp(m - m_new) + torch.exp(x_tile - m_new).sum(dim=-1, keepdim=True)
        m = m_new

    out = torch.exp(x_2d - m) / l
    return out.reshape(orig_shape)


def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 4,
    causal: bool = False,
) -> torch.Tensor:
    """FlashAttention 分块前向计算（支持 [N, d] 或 [..., N, d] 张量）。

    目的：避免显式构造完整的 [N, N] 注意力矩阵，工作集仅与 block_size^2 成正比。
    """
    assert q.shape == k.shape == v.shape and q.ndim >= 2
    assert block_size > 0

    seq_len, dim = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(dim)

    out = torch.zeros_like(q)
    m = torch.full(q.shape[:-1] + (1,), float("-inf"), device=q.device, dtype=q.dtype)
    l = torch.zeros(q.shape[:-1] + (1,), device=q.device, dtype=q.dtype)

    # 外循环遍历 Q 分块（对应 SRAM 中的驻留块）
    for i in range(0, seq_len, block_size):
        q_end = min(i + block_size, seq_len)
        q_tile = q[..., i:q_end, :] * scale
        m_i = m[..., i:q_end, :]
        l_i = l[..., i:q_end, :]
        o_i = out[..., i:q_end, :]

        # 内循环遍历 K/V 分块；若启用 causal，只需扫描 j <= q_end - 1 的分块
        kv_limit = q_end if causal else seq_len
        for j in range(0, kv_limit, block_size):
            k_end = min(j + block_size, seq_len)
            k_tile = k[..., j:k_end, :]
            v_tile = v[..., j:k_end, :]

            scores = torch.matmul(q_tile, k_tile.transpose(-2, -1))  # [..., Bq, Bk]
            if causal and k_end > i:
                q_pos = torch.arange(i, q_end, device=q.device)[:, None]
                k_pos = torch.arange(j, k_end, device=q.device)[None, :]
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

            tile_max = scores.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, tile_max)
            # 当整块都被 causal mask 屏蔽时，m_new 为 -inf，此时 alpha 置 0 避免 (-inf) - (-inf) = NaN
            alpha = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), torch.exp(m_i - m_new))
            p_tile = torch.where(torch.isinf(m_new), torch.zeros_like(scores), torch.exp(scores - m_new))

            l_new = alpha * l_i + p_tile.sum(dim=-1, keepdim=True)
            o_i = (alpha * l_i * o_i + torch.matmul(p_tile, v_tile)) / l_new.clamp_min(1e-12)
            m_i, l_i = m_new, l_new

        out[..., i:q_end, :] = o_i
        m[..., i:q_end, :] = m_i
        l[..., i:q_end, :] = l_i

    return out


if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. Online Softmax 验证
    x = torch.randn(3, 13) * 20.0
    assert torch.allclose(online_softmax(x, block_size=4), torch.softmax(x, dim=-1), atol=1e-6)

    # 2. FlashAttention 非因果与因果验证（含无法整除 block_size 的尾块）
    q = torch.randn(2, 3, 11, 8)
    k = torch.randn(2, 3, 11, 8)
    v = torch.randn(2, 3, 11, 8)

    for causal in (False, True):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        if causal:
            mask = torch.triu(torch.ones(11, 11, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        ref = torch.softmax(scores, dim=-1) @ v
        flash = flash_attention_forward(q, k, v, block_size=4, causal=causal)
        assert torch.allclose(flash, ref, atol=1e-5, rtol=1e-5)

    print("all online softmax and flash attention checks passed")
