"""默写题: GAE (Generalized Advantage Estimation)
递推 (逆序 t = T-1 .. 0):
  non_term = 1 - done_t
  delta_t  = r_t + gamma * V_{t+1} * non_term - V_t
  gae_t    = delta_t + gamma * lam * non_term * gae_{t+1}
  returns  = advantages + values[:-1]
"""
import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("TODO: implement reverse GAE loop")
