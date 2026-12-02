"""
Reward Model（Bradley-Terry 偏好奖励模型）与温度校准面试裸代码

核心考点：
1. 架构：在 Backbone 最后一个有效 token 隐状态后接 Linear(D, 1) 输出标量奖励
2. Bradley-Terry 损失：L = -log(sigmoid(r_chosen - r_rejected - margin))
3. 评估指标：排序准确率 (r_chosen > r_rejected) 与留出集 Brier Score 温度校准
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RewardHead(nn.Module):
    """提取序列最后一个有效非 PAD token 的隐状态并映射为标量奖励。"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # hidden_states: [B, T, D], attention_mask: [B, T] (1 为有效 token，0 为 PAD)
        last_idx = attention_mask.long().sum(dim=-1) - 1  # [B]
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        last_hidden = hidden_states[batch_idx, last_idx]  # [B, D]
        return self.score(last_hidden).squeeze(-1)        # [B]


def bradley_terry_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
    margin: float = 0.0,
) -> tuple[torch.Tensor, float]:
    """计算成对 Bradley-Terry 损失与排序准确率。"""
    assert chosen_rewards.shape == rejected_rewards.shape and chosen_rewards.ndim == 1
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins - margin).mean()
    accuracy = float((margins > 0).float().mean().item())
    return loss, accuracy


def select_reward_temperature(
    margins: torch.Tensor,
    labels: torch.Tensor,
    candidate_temperatures: list[float],
) -> float:
    """在留出偏好集上按最低 Brier Score 选择概率校准温度（并列时取较小温度）。"""
    best_temp = None
    best_brier = float("inf")
    for temp in sorted(candidate_temperatures):
        assert temp > 0
        probs = torch.sigmoid(margins / temp)
        brier = float(((probs - labels) ** 2).mean().item())
        if brier < best_brier:
            best_brier = brier
            best_temp = temp
    return best_temp


if __name__ == "__main__":
    torch.manual_seed(42)
    head = RewardHead(hidden_size=8)
    h = torch.randn(4, 6, 8)
    mask = torch.tensor([
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0],
    ])
    rewards = head(h, mask)
    assert rewards.shape == (4,)

    chosen = torch.tensor([2.0, 1.5, 0.2])
    rejected = torch.tensor([0.5, 0.5, 0.8])
    loss, acc = bradley_terry_loss(chosen, rejected, margin=0.1)
    assert torch.isfinite(loss) and abs(acc - 2 / 3) < 1e-6

    cal_temp = select_reward_temperature(
        margins=torch.tensor([2.0, -2.0, 1.0, -1.0]),
        labels=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        candidate_temperatures=[0.5, 1.0, 2.0],
    )
    assert cal_temp == 0.5
    print("all reward model checks passed")
