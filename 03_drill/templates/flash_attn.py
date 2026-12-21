"""默写题: Online Softmax & FlashAttention 分块前向
关键递推:
  m_new = max(m_old, rowmax(S_ij))
  alpha = exp(m_old - m_new)
  P_ij  = exp(S_ij - m_new)
  l_new = alpha * l_old + rowsum(P_ij)
  O_new = (alpha * l_old * O_old + P_ij @ V_j) / l_new
"""
import math
import torch


def online_softmax(x: torch.Tensor, block_size: int = 4) -> torch.Tensor:
    raise NotImplementedError("TODO: implement tiled online softmax along last dim")


def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_size: int = 4,
    causal: bool = False,
) -> torch.Tensor:
    raise NotImplementedError("TODO: implement tiled FlashAttention forward")
