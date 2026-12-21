"""默写题: SwiGLU MLP
公式: SwiGLU(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU_MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        raise NotImplementedError("TODO: init gate_proj, up_proj, down_proj (bias=False)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: implement SwiGLU forward")
