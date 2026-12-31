
import torch
import torch.nn.functional as F

"""
DPO的核心思想：增大策略模型对优质回答的概率，同时减小对低质量回答的概率
"""

def compute_dpo_loss(
      model_chosen_logprobs,
      model_rejected_logprobs,
      reference_chosen_logprobs,
      reference_rejected_logprobs,
      beta=0.1,
    ):
    # 策略模型相对于参考模型对好/坏回答的提升
    model_logratios = model_chosen_logprobs - model_rejected_logprobs
    reference_logratios = reference_chosen_logprobs.detach() - reference_rejected_logprobs.detach()
    logits = model_logratios - reference_logratios

    # DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
    losses = -F.logsigmoid(beta * logits)

    # Optional values to track progress during training (含 beta 缩放的隐式奖励)
    chosen_rewards = beta * (model_chosen_logprobs - reference_chosen_logprobs).detach()
    rejected_rewards = beta * (model_rejected_logprobs - reference_rejected_logprobs).detach()

    # .mean() to average over the samples in the batch
    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


# Demo
chosen = torch.tensor([0.0, 0.0])
rejected = torch.tensor([-5.0, -5.0])
ref_c = torch.tensor([-1.0, -1.0])
ref_r = torch.tensor([-1.0, -1.0])
loss, chosen_r, rejected_r = compute_dpo_loss(chosen, rejected, ref_c, ref_r, beta=0.1)
print('Loss:', loss.item(), 'Chosen:', chosen_r.item(), 'Rejected:', rejected_r.item())
