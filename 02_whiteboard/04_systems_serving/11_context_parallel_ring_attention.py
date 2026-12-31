"""
Context Parallelism (CP) / Ring Attention 面试裸代码模拟

覆盖高频考点：
1. 超长序列单卡放不下时，沿序列维度把 Q, K, V 均匀切分到 cp_size 张卡
2. Ring Attention 机制：各卡保留本地 Q 分片，通过环形拓扑轮流传递 K/V 分片，
   并用 Online Softmax 统计量 (m, l, O_num) 增量合并跨分片注意力，最终归一化 numerator / denominator
3. 单卡通信发送量：经过 cp_size - 1 轮，每轮发送局部 K/V 分片 2 * (N / cp_size) * D * dtype_bytes
4. 面试追问（Causal 版）：kv_idx > rank 须直接跳过避免全 -inf 引发 NaN，并用 Zig-Zag 切分均衡各卡负载
"""

import math
import torch


def local_softmax_stats(scores: torch.Tensor, v_shard: torch.Tensor):
    """计算局部 K/V 分片的未归一化统计量 (m, l, numerator)。"""
    local_m = scores.max(dim=-1, keepdim=True).values
    local_exp = torch.exp(scores - local_m)
    local_l = local_exp.sum(dim=-1, keepdim=True)
    local_num = torch.matmul(local_exp, v_shard)
    return local_m, local_l, local_num


def merge_softmax_stats(running, local):
    """在线合并新到达分片的 Softmax 统计量。"""
    if running is None:
        return local
    m_run, l_run, num_run = running
    m_loc, l_loc, num_loc = local
    m_new = torch.maximum(m_run, m_loc)
    scale_run = torch.exp(m_run - m_new)
    scale_loc = torch.exp(m_loc - m_new)
    l_new = l_run * scale_run + l_loc * scale_loc
    num_new = num_run * scale_run + num_loc * scale_loc
    return m_new, l_new, num_new


def ring_attention_sim(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cp_size: int) -> torch.Tensor:
    """模拟 Ring Attention：将 Q/K/V 沿序列维切分到 cp_size 个 rank，环形归并后拼回完整序列。"""
    assert q.shape[-2] % cp_size == 0 and k.shape[-2] % cp_size == 0
    q_shards = torch.chunk(q, cp_size, dim=-2)
    k_shards = torch.chunk(k, cp_size, dim=-2)
    v_shards = torch.chunk(v, cp_size, dim=-2)
    scale = 1.0 / math.sqrt(q.size(-1))

    rank_outputs = []
    for rank in range(cp_size):
        q_local = q_shards[rank]
        running = None
        # 模拟环形通信 cp_size 步：依次接收 (rank - step) % cp_size 的 K/V 分片
        for step in range(cp_size):
            kv_idx = (rank - step) % cp_size
            scores = torch.matmul(q_local, k_shards[kv_idx].transpose(-2, -1)) * scale
            local_stats = local_softmax_stats(scores, v_shards[kv_idx])
            running = merge_softmax_stats(running, local_stats)
        _, denom, numer = running
        rank_outputs.append(numer / denom)

    return torch.cat(rank_outputs, dim=-2)


if __name__ == "__main__":
    torch.manual_seed(7)
    q = torch.randn(2, 12, 8)
    k = torch.randn(2, 12, 8)
    v = torch.randn(2, 12, 6)

    ref = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(8), dim=-1) @ v
    ring_out = ring_attention_sim(q, k, v, cp_size=4)
    assert torch.allclose(ring_out, ref, atol=1e-5)
    print("all Context Parallel / Ring Attention checks passed")
