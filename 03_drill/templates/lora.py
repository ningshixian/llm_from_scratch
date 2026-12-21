"""默写题: LoRA Linear & Weight Merge
公式: W_eff = W_0 + (alpha / r) * (A @ B)^T
要求: 主权重冻结，B 零初始化保证起始增量为 0，merge_weights 幂等且合并前后输出严格一致。
"""
import math
import torch
import torch.nn as nn


class LoRALayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int, lora_alpha: float):
        super().__init__()
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank
        self.merged = False
        raise NotImplementedError("TODO: init frozen linear, lora_A (in_dim, rank), lora_B (rank, out_dim)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: return base output (+ LoRA delta if not merged)")

    def merge_weights(self) -> None:
        raise NotImplementedError("TODO: merge LoRA delta into linear.weight once")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
