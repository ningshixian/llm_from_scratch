"""默写题: GRPO Loss
要求:
  1. compute_group_advantages(rewards) -> 组内标准化，rewards 支持 [B, G]（也可展平 [B*G] 配合 group_size）
  2. grpo_loss: PPO clip + Schulman k3 KL (exp(ref-theta) - (ref-theta) - 1, beta > 0 时启用)，仅对 mask==1 有效 token 求均值。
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
