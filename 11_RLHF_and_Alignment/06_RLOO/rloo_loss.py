"""
RLOO (Leave-One-Out Policy Optimization) 无 Critic 组采样优化面试裸代码

核心考点：
1. 与 PPO 区别：无需 Critic 价值网络，同组生成 G 条回答直接构建基线，显存减半
2. 与 GRPO 区别：
   - GRPO: A_i = (r_i - mean(r)) / (std(r) + eps)
   - RLOO: 留一基线 b_i = (sum(r) - r_i) / (G - 1)，无偏优势 A_i = r_i - b_i
   （注：排除自身可以保证基线与动作 a_i 条件独立，真正零偏差）
"""

import torch


def compute_rloo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """计算组内留一优势：rewards 形状为 [B, G] (G >= 2)。"""
    assert rewards.ndim == 2 and rewards.size(1) >= 2
    group_size = rewards.size(1)
    group_sum = rewards.sum(dim=1, keepdim=True)
    # 留一基线: b_i = (sum_{j} r_j - r_i) / (G - 1)
    leave_one_out_baseline = (group_sum - rewards) / (group_size - 1)
    return rewards - leave_one_out_baseline


def rloo_loss(
    new_logps: torch.Tensor,
    old_logps: torch.Tensor,
    rewards: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """序列级 RLOO PPO-Clip 损失。

    Args:
        new_logps: [B, G] 当前策略对各回答的序列对数概率之和
        old_logps: [B, G] 采样时旧策略对数概率
        rewards:   [B, G] 各回答的奖励标量（含可选 KL 惩罚）
    """
    assert new_logps.shape == old_logps.shape == rewards.shape
    advantages = compute_rloo_advantages(rewards).detach()
    ratio = torch.exp(new_logps - old_logps.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.minimum(surr1, surr2).mean()


if __name__ == "__main__":
    rewards = torch.tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 7.0]])
    adv = compute_rloo_advantages(rewards)
    # 手算第 0 组: r=1 -> b=(2+4)/2=3 -> A=-2; r=2 -> b=2.5 -> A=-0.5; r=4 -> b=1.5 -> A=2.5
    assert torch.allclose(adv[0], torch.tensor([-2.0, -0.5, 2.5]))
    assert torch.allclose(adv.sum(dim=1), torch.zeros(2))

    new_lp = torch.tensor([[-1.0, -0.5, -0.2]], requires_grad=True)
    old_lp = torch.tensor([[-1.1, -0.6, -0.3]])
    loss = rloo_loss(new_lp, old_lp, rewards[:1])
    loss.backward()
    assert new_lp.grad is not None and torch.isfinite(loss)
    print("all RLOO checks passed")
