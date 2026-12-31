"""
RLVR 变体对照白板手撕：GRPO / Dr. GRPO / DAPO / GSPO / CISPO

面试高频 4 个设计开关（都在同一个骨架里）：
1. 优势归一化（Adv Norm）：
   - GRPO:     (r - mean) / (std + eps)
   - Dr. GRPO: (r - mean)，去掉 std 消除“简单/困难题”权重失真
2. 长度聚合（Loss Aggregation）：
   - GRPO:     seq-mean-token-mean（每条先除自身长度，导致负优势长回答被稀释）
   - Dr. GRPO: seq-mean-token-sum-norm（统一除固定常数 max_len，消除错误长推理膨胀）
   - DAPO:     token-mean（全局按有效 token 总数平均，避免长思维链梯度被压扁）
3. 比率粒度（Ratio Level）：
   - Token-level:    exp(new_logp - old_logp)
   - GSPO (Seq-level): exp(mean_t (new_logp - old_logp))，与序列级奖励对齐，适合 MoE/长推理
4. 裁剪与目标（Clipping & Surrogate）：
   - DAPO:  Clip-Higher（clip_high=0.28 > clip_low=0.2），放宽低概率探索 token 上升空间
   - CISPO: clamp(ratio, max=1+clip_high).detach() * adv * new_logp，梯度直接作用在 logp
"""

from typing import Literal

import torch


def group_advantages(rewards: torch.Tensor, group_size: int, scale_std: bool = True, eps: float = 1e-4) -> torch.Tensor:
    r = rewards.view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale_std:
        adv = adv / (r.std(dim=1, unbiased=False, keepdim=True) + eps)
    return adv.reshape(-1)


def k3_kl(new_logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """Schulman 非负无偏 KL 估计：exp(ref - new) - (ref - new) - 1。"""
    diff = ref_logp.detach() - new_logp
    return torch.exp(diff) - diff - 1.0


def rlvr_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    variant: Literal["grpo", "dr_grpo", "dapo", "gspo", "cispo"] = "grpo",
    max_len: int | None = None,
) -> tuple[torch.Tensor, float]:
    m = mask.float()
    kl = k3_kl(new_logp, ref_logp)

    if variant == "gspo":
        tok_cnt = m.sum(dim=-1).clamp(min=1.0)
        seq_ratio = torch.exp(((new_logp - old_logp.detach()) * m).sum(dim=-1) / tok_cnt)
        surr = torch.min(seq_ratio * adv, torch.clamp(seq_ratio, 1.0 - 3e-4, 1.0 + 4e-4) * adv)
        seq_kl = (kl * m).sum(dim=-1) / tok_cnt
        loss = -(surr - 0.02 * seq_kl).mean()
        clipfrac = ((seq_ratio < 1.0 - 3e-4) | (seq_ratio > 1.0 + 4e-4)).float().mean().item()
        return loss, clipfrac

    ratio = torch.exp(new_logp - old_logp.detach())
    a = adv[:, None]
    clip_low, clip_high = 0.2, (0.28 if variant in {"dapo", "cispo"} else 0.2)
    kl_coef = 0.0 if variant == "dapo" else 0.04

    if variant == "cispo":
        w = torch.clamp(ratio, max=1.0 + clip_high).detach()
        surr = w * a * new_logp
        clipfrac = ((ratio > 1.0 + clip_high).float() * m).sum().item() / m.sum().clamp(min=1.0).item()
    else:
        surr = torch.min(ratio * a, torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * a)
        clipfrac = (((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float() * m).sum().item() / m.sum().clamp(min=1.0).item()

    term = surr - kl_coef * kl
    if variant == "dapo":
        loss = -(term * m).sum() / m.sum().clamp(min=1.0)
    elif variant == "dr_grpo":
        denom = float(max_len or new_logp.size(-1))
        loss = -((term * m).sum(dim=-1) / denom).mean()
    else:
        per_seq = (term * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        loss = -per_seq.mean()
    return loss, clipfrac


if __name__ == "__main__":
    torch.manual_seed(0)
    B, G, T = 2, 4, 6
    new_lp = torch.full((B * G, T), -1.2, requires_grad=True)
    old_lp = torch.full((B * G, T), -1.6)  # 模拟多步 inner-update 后策略偏移，使 ratio != 1
    ref_lp = torch.full((B * G, T), -1.5)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]] * (B * G), dtype=torch.bool)
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # DAPO 过滤组内零方差样本（第 2 组全 0）
    r_groups = rewards.view(B, G)
    keep = (r_groups.std(dim=1, unbiased=False) > 1e-6).repeat_interleave(G)
    assert keep.sum().item() == G

    for v in ("grpo", "dr_grpo", "dapo", "gspo", "cispo"):
        new_lp.grad = None
        adv = group_advantages(rewards, G, scale_std=(v != "dr_grpo"))
        loss, cf = rlvr_loss(new_lp, old_lp, ref_lp, adv, mask, variant=v, max_len=T)  # type: ignore[arg-type]
        loss.backward()
        assert torch.isfinite(loss) and new_lp.grad is not None
        print(f"{v:7s} | loss={loss.item():.4f} | clipfrac={cf:.2f}")
