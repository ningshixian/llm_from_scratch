"""
KTO (Kahneman-Tversky Optimization) 二元反馈对齐面试裸代码

核心考点：
1. 与 DPO 的区别：不需要成对 (chosen, rejected)，只需单条回答的二元标签 (desirable: 1/0)
2. 独立 KL 基线 z_0 = max(0, mean(log π_θ - log π_ref))，且必须 stop-gradient
3. 正负样本非对称价值函数（前景理论损失厌恶）：
   - desirable (y=1):   L = λ_D * (1 - σ(β * (r_θ - z_0)))
   - undesirable (y=0): L = λ_U * (1 - σ(β * (z_0 - r_θ)))
   其中 r_θ = log π_θ(y|x) - log π_ref(y|x)
"""

import torch


def estimate_kl_baseline(policy_logps: torch.Tensor, reference_logps: torch.Tensor) -> torch.Tensor:
    """估计非负且停止梯度的 KL 基线 z_0。"""
    with torch.no_grad():
        kl = (policy_logps - reference_logps).mean().clamp_min(0.0)
    return kl.detach()


def kto_loss(
    policy_logps: torch.Tensor,
    reference_logps: torch.Tensor,
    desirable: torch.Tensor,
    kl_baseline: torch.Tensor | float = 0.0,
    beta: float = 0.1,
    desirable_weight: float = 1.0,
    undesirable_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 KTO 损失与隐式奖励（reference 与 kl_baseline 均不回传梯度）。"""
    assert policy_logps.shape == reference_logps.shape == desirable.shape
    labels = desirable.bool()

    log_ratios = policy_logps - reference_logps.detach()
    z0 = torch.as_tensor(kl_baseline, device=policy_logps.device, dtype=policy_logps.dtype).detach().clamp_min(0.0)

    implicit_rewards = beta * log_ratios.detach()
    pos_loss = desirable_weight * (1.0 - torch.sigmoid(beta * (log_ratios - z0)))
    neg_loss = undesirable_weight * (1.0 - torch.sigmoid(beta * (z0 - log_ratios)))

    losses = torch.where(labels, pos_loss, neg_loss)
    return losses.mean(), implicit_rewards


if __name__ == "__main__":
    torch.manual_seed(42)
    policy = torch.tensor([-1.0, -3.0, -0.8, -2.8], requires_grad=True)
    ref = torch.full((4,), -2.0, requires_grad=True)
    labels = torch.tensor([1, 0, 1, 0])

    z0 = estimate_kl_baseline(policy, ref)
    assert not z0.requires_grad

    loss, rewards = kto_loss(policy, ref, labels, kl_baseline=z0, beta=0.1, desirable_weight=1.0, undesirable_weight=1.33)
    loss.backward()
    assert policy.grad is not None and ref.grad is None
    assert torch.all(policy.grad[labels.bool()] < 0)   # 鼓励正样本概率上升
    assert torch.all(policy.grad[~labels.bool()] > 0)  # 抑制负样本概率
    print("all KTO checks passed")
