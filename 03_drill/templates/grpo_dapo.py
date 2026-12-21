"""默写题: GRPO Loss
要求:
  1. compute_group_advantages(rewards [B, G]) -> 组内标准化 [B, G]
  2. grpo_loss: PPO clip + Schulman k3 KL (exp(ref-theta) - (ref-theta) - 1)，仅对 mask==1 有效 token 求均值。
"""
import torch


def compute_group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("TODO: normalize rewards within each prompt group (dim=1)")


def grpo_loss(
    logp_theta: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    rewards: torch.Tensor,
    mask: torch.Tensor,
    group_size: int,
    beta: float = 0.0,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    raise NotImplementedError("TODO: implement masked GRPO loss")
