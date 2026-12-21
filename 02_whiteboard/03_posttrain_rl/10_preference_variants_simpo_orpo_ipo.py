"""
偏好对齐变体对比白板手撕：IPO / SimPO / ORPO

核心考点对比：
1. IPO (Identity PO):   将每 token 对数概率差回归到固定常数 1/(2*beta)，缓解 DPO 过拟合与边界坍缩。
2. SimPO (Simple PO):   无需 Reference Model（省 50% 显存），用长度归一化平均 logp + 目标边际 gamma。
3. ORPO (Odds Ratio):   无需 Reference Model，单阶段合并 SFT NLL(chosen) + 胜率比惩罚。
"""

import torch
import torch.nn.functional as F


def ipo_loss(
    pi_c_logp: torch.Tensor,
    pi_r_logp: torch.Tensor,
    ref_c_logp: torch.Tensor,
    ref_r_logp: torch.Tensor,
    c_len: torch.Tensor,
    r_len: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    nc, nr = c_len.clamp(min=1.0), r_len.clamp(min=1.0)
    h = (pi_c_logp / nc - pi_r_logp / nr) - (ref_c_logp / nc - ref_r_logp / nr)
    return ((h - 1.0 / (2.0 * beta)) ** 2).mean()


def simpo_loss(
    pi_c_logp: torch.Tensor,
    pi_r_logp: torch.Tensor,
    c_len: torch.Tensor,
    r_len: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
) -> torch.Tensor:
    c_avg = pi_c_logp / c_len.clamp(min=1.0)
    r_avg = pi_r_logp / r_len.clamp(min=1.0)
    return -F.logsigmoid(beta * (c_avg - r_avg) - gamma).mean()


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """数值稳定计算 log(1 - exp(x))，其中 x < 0 为平均 log-prob。"""
    x = x.clamp(max=-1e-6)
    return torch.where(x > -0.6931, torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


def orpo_loss(
    pi_c_logp: torch.Tensor,
    pi_r_logp: torch.Tensor,
    c_len: torch.Tensor,
    r_len: torch.Tensor,
    lam: float = 1.0,
) -> torch.Tensor:
    c_avg = pi_c_logp / c_len.clamp(min=1.0)
    r_avg = pi_r_logp / r_len.clamp(min=1.0)
    log_odds = (c_avg - _log1mexp(c_avg)) - (r_avg - _log1mexp(r_avg))
    return -c_avg.mean() + lam * (-F.logsigmoid(log_odds).mean())


if __name__ == "__main__":
    pi_c = torch.tensor([-4.0, -5.0], requires_grad=True)
    pi_r = torch.tensor([-9.0, -8.0], requires_grad=True)
    ref_c = torch.tensor([-5.0, -5.5])
    ref_r = torch.tensor([-7.0, -7.0])
    c_len = torch.tensor([10.0, 12.0])
    r_len = torch.tensor([12.0, 12.0])

    for name, fn in [
        ("IPO", lambda: ipo_loss(pi_c, pi_r, ref_c, ref_r, c_len, r_len)),
        ("SimPO", lambda: simpo_loss(pi_c, pi_r, c_len, r_len)),
        ("ORPO", lambda: orpo_loss(pi_c, pi_r, c_len, r_len)),
    ]:
        pi_c.grad = pi_r.grad = None
        loss = fn()
        loss.backward()
        assert torch.isfinite(loss) and pi_c.grad is not None and pi_r.grad is not None
        print(f"{name:5s} loss={loss.item():.4f} | d_c={pi_c.grad.mean().item():.4f} | d_r={pi_r.grad.mean().item():.4f}")
