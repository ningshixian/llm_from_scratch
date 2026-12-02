"""
Megatron-LM Tensor Parallelism (TP) 面试裸代码模拟

覆盖高频考点：
1. Column Parallel Linear: 权重按输出维(列)切分 W = [W_1, ..., W_p]，各卡独立输出分片
2. Row Parallel Linear:    权重按输入维(行)切分，输入同步切分，各卡算出部分和后做一次 All-Reduce(Sum)
3. 配对 MLP (Column -> Activation -> Row): 中间激活保持分片，不进行 All-Gather，整个 MLP 仅在末端有 1 次 All-Reduce
4. GQA Attention TP 规划: Q 头按 TP 度均匀切分；KV 头可整除则切分，否则在 rank 间复制
"""

import torch
import torch.nn.functional as F


def column_parallel_linear(x: torch.Tensor, w: torch.Tensor, tp_size: int = 2) -> list[torch.Tensor]:
    """Column Parallel：x [B, D_in], w [D_in, D_out] -> 返回 tp_size 份分片输出 [B, D_out // tp_size]。"""
    assert w.size(1) % tp_size == 0
    w_chunks = torch.chunk(w, tp_size, dim=1)
    return [x @ w_i for w_i in w_chunks]


def row_parallel_linear(x_chunks: list[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    """Row Parallel：接收分片输入，沿输入维切分 w 后做部分和 All-Reduce(Sum)。"""
    tp_size = len(x_chunks)
    assert w.size(0) % tp_size == 0
    w_chunks = torch.chunk(w, tp_size, dim=0)
    partials = [x_i @ w_i for x_i, w_i in zip(x_chunks, w_chunks)]
    # 模拟 All-Reduce (Sum)
    return torch.stack(partials, dim=0).sum(dim=0)


def tp_mlp_forward(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, tp_size: int = 2) -> torch.Tensor:
    """Megatron-LM 配对 MLP：Column -> SiLU -> Row（整个两层 MLP 仅末端一次 All-Reduce）。"""
    assert w1.size(1) == w2.size(0) and w1.size(1) % tp_size == 0
    # 1. Column Parallel 切分输出维，每卡只保留 hidden // tp_size 分片
    h_chunks = [F.silu(h_i) for h_i in column_parallel_linear(x, w1, tp_size)]
    # 2. Row Parallel 直接消费分片激活，末端执行 All-Reduce
    return row_parallel_linear(h_chunks, w2)


def plan_gqa_tp(num_q_heads: int, num_kv_heads: int, tp_size: int) -> dict:
    """规划 GQA Attention 在 TP rank 间的头映射策略。"""
    assert num_q_heads % tp_size == 0, "Query head 数必须能被 tp_size 整除"
    q_per_rank = num_q_heads // tp_size
    if num_kv_heads % tp_size == 0:
        return {"q_per_rank": q_per_rank, "kv_mode": "shard", "kv_per_rank": num_kv_heads // tp_size, "kv_replicas": 1}
    if tp_size % num_kv_heads == 0:
        return {"q_per_rank": q_per_rank, "kv_mode": "replicate", "kv_per_rank": 1, "kv_replicas": tp_size // num_kv_heads}
    raise ValueError("KV head 无法均匀分片或复制")


if __name__ == "__main__":
    torch.manual_seed(42)
    x = torch.randn(3, 8)
    w1 = torch.randn(8, 16)
    w2 = torch.randn(16, 8)

    # 验证 Column + Row 分开与合并等价性
    y_col = torch.cat(column_parallel_linear(x, w1, tp_size=4), dim=-1)
    assert torch.allclose(y_col, x @ w1, atol=1e-5)

    y_row = row_parallel_linear(list(torch.chunk(x, 2, dim=-1)), w1)
    assert torch.allclose(y_row, x @ w1, atol=1e-5)

    # 验证 Megatron 配对 MLP 与单卡密集计算严格等价
    ref_mlp = F.silu(x @ w1) @ w2
    tp_mlp = tp_mlp_forward(x, w1, w2, tp_size=4)
    assert torch.allclose(tp_mlp, ref_mlp, atol=1e-5)

    assert plan_gqa_tp(32, 8, 4)["kv_mode"] == "shard"
    assert plan_gqa_tp(32, 2, 4)["kv_mode"] == "replicate"
    print("all Tensor Parallelism checks passed")
