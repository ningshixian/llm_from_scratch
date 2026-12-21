"""默写题: Megatron-LM Tensor Parallelism
要求: Column Parallel (按列切 W)、Row Parallel (按行切 W + All-Reduce Sum)、配对 MLP (仅末端 1 次归约)、GQA TP 头规划。
"""
import torch
import torch.nn.functional as F


def column_parallel_linear(x: torch.Tensor, w: torch.Tensor, tp_size: int = 2) -> list[torch.Tensor]:
    raise NotImplementedError("TODO: split w along dim=1 and compute per-rank outputs")


def row_parallel_linear(x_chunks: list[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("TODO: split w along dim=0 and sum partial products")


def tp_mlp_forward(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, tp_size: int = 2) -> torch.Tensor:
    raise NotImplementedError("TODO: Column -> SiLU -> Row with single All-Reduce")


def plan_gqa_tp(num_q_heads: int, num_kv_heads: int, tp_size: int) -> dict:
    raise NotImplementedError("TODO: shard KV heads when divisible, replicate otherwise")
