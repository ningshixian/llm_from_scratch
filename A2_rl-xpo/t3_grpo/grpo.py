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
    # keepdim=True 方便和rewards做广播运算，unbiased=False 使用样本标准差的无偏估计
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
    loss = (token_loss * mask).sum() / mask.sum()		# 只对有效 Token 求平均
    return loss.mean()


if __name__ == "__main__":
    B, G, T = 2, 3, 5
    BG = B * G

    pi_theta = torch.randn(BG, T, requires_grad=True)
    pi_old = torch.randn(BG, T)
    pi_ref = torch.randn(BG, T)
    # 获取log prob
    logp_theta = F.log_softmax(pi_theta, dim=-1)
    logp_ref = F.log_softmax(pi_ref, dim=-1)
    logp_old = F.log_softmax(pi_old, dim=-1)

    rewards = torch.randn(BG)
    mask = torch.ones(BG, T)

    print(kl_divergence_estimator(logp_theta, logp_ref))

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
