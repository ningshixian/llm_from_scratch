"""默写题: DPO Preference Loss
公式: L = -log sigmoid(beta * ((log pi(y_w) - log pi(y_l)) - (log ref(y_w) - log ref(y_l))))
返回: (loss, chosen_reward_mean, rejected_reward_mean)，其中隐式奖励为 detach 后的 beta * (log pi - log ref) 均值
"""
import torch
import torch.nn.functional as F


def compute_dpo_loss(
    model_chosen_logprobs: torch.Tensor,
    model_rejected_logprobs: torch.Tensor,
    reference_chosen_logprobs: torch.Tensor,
    reference_rejected_logprobs: torch.Tensor,
    beta: float = 0.1,
):
    raise NotImplementedError("TODO: implement DPO loss and detached implicit rewards")
