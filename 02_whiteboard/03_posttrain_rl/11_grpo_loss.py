# https://github.com/dhcode-cpp/grpo-loss

import torch
import torch.nn.functional as F
torch.manual_seed(42)

def compute_group_advantages(rewards):
    """
    rewards: (B, G)
    return:  (B, G)
    """
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    # keepdim=True 方便和rewards做广播运算，unbiased=False 使用总体(有偏)标准差 ddof=0
    return (rewards - mean) / (std + 1e-4)


def grpo_loss(
    logp_theta: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    rewards: torch.Tensor,		    # 序列级别的奖励 (Batch*G,)
    mask: torch.Tensor,   # 掩码 (Batch*G, Seq_Len)，1为有效token，0为padding
    group_size: int,
    beta: float = 0.0,			# KL 散度的系数
    clip_eps: float = 0.2		# PPO 裁剪系数
) -> torch.Tensor:

    # 1) 计算候选级组内优势: (B, G) -> (B*G, 1)
    rewards = rewards.view(-1, group_size)    # (B, G)
    advantages = compute_group_advantages(rewards)     # (B, G)
    token_advantages = advantages.reshape(-1, 1)  # 优势广播到 Token (B*G, 1)

    # 2) 计算策略比率
    ratio = torch.exp(logp_theta - logp_old.detach())  # (B*G, T)
    ratio_clip = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)

    # 3) 计算PPO-style clipped objective
    surr1 = ratio * token_advantages
    surr2 = ratio_clip * token_advantages
    per_token_loss = torch.minimum(surr1, surr2) # (Batch*G, Seq_Len)

    # 4) 计算 Per-token KL 散度
    ref_delta = logp_ref.detach() - logp_theta
    per_token_kl = torch.exp(ref_delta) - ref_delta - 1.0  # (B*G, Seq_Len)

    # 5) final token-level loss
    token_loss = -per_token_loss + beta * per_token_kl
    loss = (token_loss * mask).sum() / mask.sum().clamp_min(1.0)		# 只对有效 Token 求平均
    return loss


if __name__ == "__main__":
    B, G, T, V = 2, 3, 5, 16
    BG = B * G

    logits_theta = torch.randn(BG, T, V, requires_grad=True)
    logits_old = torch.randn(BG, T, V)
    logits_ref = torch.randn(BG, T, V)
    actions = torch.randint(0, V, (BG, T, 1))
    # 沿词表维 V 做 log_softmax，再 gather 采样 token 的 log prob: (B*G, T)
    logp_theta = F.log_softmax(logits_theta, dim=-1).gather(-1, actions).squeeze(-1)
    logp_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, actions).squeeze(-1)
    logp_old = F.log_softmax(logits_old, dim=-1).gather(-1, actions).squeeze(-1)

    rewards = torch.randn(BG)
    mask = torch.ones(BG, T)

    loss = grpo_loss(
        logp_theta=logp_theta,
        logp_old=logp_old,
        logp_ref=logp_ref,
        rewards=rewards,
        mask=mask,
        group_size=G
    )

    print("loss:", loss.item())
    
    # 检查 loss 是否正常
    assert loss.dim() == 0, f"loss 应该是标量，但现在 shape={loss.shape}"
    assert torch.isfinite(loss), "loss 出现 NaN 或 Inf"
