"""默写题: LayerNorm & RMSNorm
公式:
  LayerNorm(x) = (x - mean) / sqrt(var + eps) * gamma + beta
  RMSNorm(x)   = x * rsqrt(mean(x^2) + eps) * weight
要求: 沿最后一维 (dim=-1) 归一化，保持输入形状 [B, T, D]。
"""
import torch
import torch.nn as nn


def layer_norm_last_dim(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    raise NotImplementedError("TODO: implement layer_norm_last_dim")


def rms_norm_last_dim(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    raise NotImplementedError("TODO: implement rms_norm_last_dim")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: implement RMSNorm.forward")
