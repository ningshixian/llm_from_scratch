"""
知识蒸馏与 On-Policy Distillation (GKD) 面试裸代码

核心考点：
1. Forward KL (mean-seeking / mode-covering): D_KL(P_teacher || P_student)
2. Reverse KL (mode-seeking):                D_KL(P_student || P_teacher)
3. Generalized JSD(β): β=0 退化为 Forward KL，β=1 退化为 Reverse KL（GKD Eq. 3）
   JSD_β = β * D_KL(P_t || M) + (1 - β) * D_KL(P_s || M), M = β P_t + (1 - β) P_s
4. 注意：教师 logits 必须 detach() 冻结，且只对回答区（排除 prompt / pad / tool）计算损失
"""

import torch
import torch.nn.functional as F


def generalized_jsd_per_token(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    beta: float = 0.5,
    eps: float = 1e-8,
) -> torch.Tensor:
    """计算逐 token 广义 JSD（支持 Forward KL / Reverse KL 端点）。"""
    assert student_logits.shape == teacher_logits.shape and 0.0 <= beta <= 1.0
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.detach(), dim=-1)
    student_probs = student_log_probs.exp()
    teacher_probs = teacher_log_probs.exp()

    if beta == 0.0:
        # Forward KL: sum P_t * (log P_t - log P_s)
        return (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    if beta == 1.0:
        # Reverse KL: sum P_s * (log P_s - log P_t)
        return (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)

    # GKD Eq. 3: M = β P_t + (1 - β) P_s，β→0 逼近 Forward KL，β→1 逼近 Reverse KL
    mixture_probs = (beta * teacher_probs + (1.0 - beta) * student_probs).clamp_min(eps)
    mixture_log_probs = mixture_probs.log()
    kl_teacher = (teacher_probs * (teacher_log_probs - mixture_log_probs)).sum(dim=-1)
    kl_student = (student_probs * (student_log_probs - mixture_log_probs)).sum(dim=-1)
    return beta * kl_teacher + (1.0 - beta) * kl_student


def masked_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    completion_mask: torch.Tensor,
    beta: float = 0.5,
    temperature: float = 1.0,
) -> torch.Tensor:
    """按回答掩码归约蒸馏损失（含温度缩放 T^2 梯度补偿）。"""
    assert temperature > 0
    per_token = generalized_jsd_per_token(
        student_logits / temperature,
        teacher_logits / temperature,
        beta=beta,
    )
    mask = completion_mask.to(per_token.dtype)
    valid_tokens = mask.sum().clamp_min(1.0)
    return ((per_token * mask).sum() / valid_tokens) * (temperature ** 2)


if __name__ == "__main__":
    torch.manual_seed(0)
    s_logits = torch.randn(2, 5, 8, requires_grad=True)
    t_logits = torch.randn(2, 5, 8, requires_grad=True)
    mask = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 1, 1, 1]], dtype=torch.bool)

    # 验证 beta=0 / beta=1 端点与 Forward / Reverse KL 一致
    s_p = F.softmax(s_logits, dim=-1)
    t_p = F.softmax(t_logits, dim=-1)
    fwd_ref = (t_p * (t_p.log() - s_p.log())).sum(dim=-1)
    rev_ref = (s_p * (s_p.log() - t_p.log())).sum(dim=-1)
    assert torch.allclose(generalized_jsd_per_token(s_logits, t_logits, beta=0.0), fwd_ref, atol=1e-6)
    assert torch.allclose(generalized_jsd_per_token(s_logits, t_logits, beta=1.0), rev_ref, atol=1e-6)

    # 验证 beta→0+ 与 beta→1- 的趋势（JSD/beta -> Forward KL, JSD/(1-beta) -> Reverse KL）
    eps_b = 1e-3
    assert torch.allclose(generalized_jsd_per_token(s_logits, t_logits, beta=eps_b) / eps_b, fwd_ref, atol=5e-2, rtol=5e-2)
    assert torch.allclose(generalized_jsd_per_token(s_logits, t_logits, beta=1.0 - eps_b) / eps_b, rev_ref, atol=5e-2, rtol=5e-2)

    loss = masked_distillation_loss(s_logits, t_logits, mask, beta=0.5)
    loss.backward()
    assert s_logits.grad is not None and t_logits.grad is None
    print("all distillation checks passed")
