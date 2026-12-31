"""
量化基础与 QAT (Quantization-Aware Training) 面试裸代码

覆盖高频考点：
1. 对称量化 (Symmetric):     scale = absmax / qmax, zp = 0
2. 非对称量化 (Asymmetric):  scale = (max - min) / (qmax - qmin), zp = clamp(round(-min / scale) + qmin)
3. 粒度权衡：Per-Tensor / Per-Channel / Per-Group（越细误差越低，但 scale 元数据越大）
4. QAT 直通估计器 (STE):     前向使用离散量化值，反向梯度绕过 round() 直接传递 (x + (x_q - x).detach())
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def calc_qparams(x: torch.Tensor, bits: int = 8, symmetric: bool = True, eps: float = 1e-8):
    """计算对称或非对称量化的 (scale, zero_point, qmin, qmax)。"""
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        qmin = -qmax
        absmax = x.detach().float().abs().max().clamp_min(eps)
        scale = absmax / qmax
        zp = torch.zeros_like(scale)
        return scale, zp, qmin, qmax

    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    x_min = x.detach().float().min().clamp_max(0.0)
    x_max = x.detach().float().max().clamp_min(0.0)
    scale = (x_max - x_min).clamp_min(eps) / (qmax - qmin)
    zp = torch.clamp(torch.round(qmin - x_min / scale), qmin, qmax)
    return scale, zp, qmin, qmax


def quantize_weight_group(
    weight: torch.Tensor, group_size: int | None = None, bits: int = 8, symmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按 Per-Channel (group_size=None) 或 Per-Group 量化 2D 权重 [out_features, in_features]。"""
    out_f, in_f = weight.shape
    gs = in_f if group_size is None else group_size
    n_groups = math.ceil(in_f / gs)

    q_w = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty((out_f, n_groups), dtype=torch.float32, device=weight.device)
    zps = torch.empty((out_f, n_groups), dtype=torch.float32, device=weight.device)

    for r in range(out_f):
        for g in range(n_groups):
            s, e = g * gs, min((g + 1) * gs, in_f)
            scale, zp, qmin, qmax = calc_qparams(weight[r, s:e], bits=bits, symmetric=symmetric)
            q_w[r, s:e] = torch.clamp(torch.round(weight[r, s:e] / scale + zp), qmin, qmax).to(torch.int8)
            scales[r, g] = scale
            zps[r, g] = zp
    return q_w, scales, zps


def dequantize_weight_group(q_w: torch.Tensor, scales: torch.Tensor, zps: torch.Tensor, group_size: int | None = None) -> torch.Tensor:
    """将量化整数权重与 group scales/zps 恢复为浮点矩阵。"""
    out_f, in_f = q_w.shape
    gs = in_f if group_size is None else group_size
    restored = torch.empty_like(q_w, dtype=torch.float32)
    for r in range(out_f):
        for g in range(scales.shape[1]):
            s, e = g * gs, min((g + 1) * gs, in_f)
            restored[r, s:e] = (q_w[r, s:e].float() - zps[r, g]) * scales[r, g]
    return restored


class FakeQuantizerSTE(nn.Module):
    """QAT 伪量化器：EMA Observer 更新动态范围 + STE 传递梯度。"""

    def __init__(self, qmax: int = 127, momentum: float = 0.9, eps: float = 1e-8):
        super().__init__()
        self.qmax = qmax
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("observed_absmax", torch.tensor(-1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            cur = x.detach().float().abs().max().clamp_min(self.eps)
            if self.observed_absmax < 0:
                self.observed_absmax.copy_(cur)
            else:
                self.observed_absmax.mul_(self.momentum).add_(cur * (1.0 - self.momentum))

        if not self.training and self.observed_absmax < 0:
            raise RuntimeError("FakeQuantizerSTE 尚未校准，请先在 train() 模式下运行至少一次前向")
        absmax = self.observed_absmax.to(device=x.device, dtype=x.dtype).clamp_min(self.eps)
        scale = absmax / self.qmax  # 与 calc_qparams 口径统一：step size = absmax / qmax
        clipped = torch.clamp(x, -absmax, absmax)
        dequant = torch.round(clipped / scale) * scale
        # 核心 STE 技巧：前向返回离散值 dequant，反向梯度按 clipped 恒等传回（范围外被 clamp 截断为 0）
        return clipped + (dequant - clipped).detach()


if __name__ == "__main__":
    torch.manual_seed(42)
    w = torch.randn(16, 64)
    x = torch.randn(4, 64)

    q_ch, s_ch, z_ch = quantize_weight_group(w, group_size=None, bits=8)
    q_gp, s_gp, z_gp = quantize_weight_group(w, group_size=16, bits=8)
    mse_ch = F.mse_loss(dequantize_weight_group(q_ch, s_ch, z_ch, None), w)
    mse_gp = F.mse_loss(dequantize_weight_group(q_gp, s_gp, z_gp, 16), w)
    assert mse_gp <= mse_ch, "更细粒度的 Per-Group 量化误差通常不应高于 Per-Channel"

    # STE 梯度检查：范围内梯度为 1，范围外饱和梯度为 0
    fq = FakeQuantizerSTE()
    fq.train()
    _ = fq(torch.tensor([-1.0, 1.0]))
    fq.eval()
    inp = torch.tensor([-2.0, 0.5], requires_grad=True)
    fq(inp).sum().backward()
    assert inp.grad.tolist() == [0.0, 1.0]
    print("all quantization basics and QAT-STE checks passed")
