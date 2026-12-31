"""
SmoothQuant (W8A8 激活异常值迁移) 与 KV Cache 异轴量化面试裸代码

核心考点：
1. SmoothQuant: LLM 激活中少数通道存在极大异常值 (Outliers)，导致 W8A8 激活量化误差巨大。
   等价变换: Y = X W^T = (X diag(s)^-1) (W diag(s))^T  (W 形状 [C_out, C_in])
   其中 s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)
   将激活量化难度“平滑迁移”到更易量化的权重上，保证浮点结果严格等价而大幅降低 W8A8 误差。
2. KV Cache 异轴量化 (KIVI 思路):
   - Key 存在通道维异常值 -> 沿 token 维聚合（Per-Channel 量化, scale shape [B, H, 1, D]）
   - Value 无明显通道异常 -> 沿 head_dim 聚合（Per-Token 量化, scale shape [B, H, T, 1]）
   - 最新若干 token 保留高精度残差窗口 (Residual Window)，溢出后批量转存量化分段
"""

import torch


def smoothquant_migrate(
    activations: torch.Tensor,
    weight: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算逐输入通道平滑因子 s，并返回迁移后的 (X / s, W * s, s)。"""
    assert activations.shape[-1] == weight.shape[-1] and 0.0 <= alpha <= 1.0
    reduce_dims = tuple(range(activations.ndim - 1))
    act_max = activations.detach().float().abs().amax(dim=reduce_dims).clamp_min(eps)
    weight_max = weight.detach().float().abs().amax(dim=0).clamp_min(eps)

    scale = (act_max.pow(alpha) / weight_max.pow(1.0 - alpha)).clamp_min(eps)
    smooth_x = activations.float() / scale
    smooth_w = weight.float() * scale.unsqueeze(0)
    return smooth_x, smooth_w, scale


def sym_int8_fake_quant(tensor: torch.Tensor, qmax: int = 127, eps: float = 1e-8) -> torch.Tensor:
    """逐张量对称 INT8 量化-反量化模拟（用于对比 SmoothQuant 前后 W8A8 误差）。"""
    scale = tensor.detach().float().abs().max().clamp_min(eps) / qmax
    q = torch.clamp(torch.round(tensor.float() / scale), -qmax, qmax)
    return q * scale


def quantize_kv_asymmetric_axes(
    key: torch.Tensor, value: torch.Tensor, qmax: int = 7, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """KIVI 异轴量化（如 4-bit qmax=7）：Key 按 Per-Channel，Value 按 Per-Token。

    输入形状: [B, H, T, D]
    返回: (key_q, key_scale[B,H,1,D], value_q, value_scale[B,H,T,1])
    """
    assert key.ndim == 4 and key.shape == value.shape
    k_scale = (key.abs().amax(dim=-2, keepdim=True) / qmax).clamp_min(eps)
    v_scale = (value.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(eps)

    k_q = torch.clamp(torch.round(key / k_scale), -qmax, qmax).to(torch.int8)
    v_q = torch.clamp(torch.round(value / v_scale), -qmax, qmax).to(torch.int8)
    return k_q, k_scale, v_q, v_scale


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. SmoothQuant 验证：含显著激活异常通道时大幅降低 W8A8 误差
    x = torch.tensor([
        [1.0, 120.0, 0.5, -1.0],
        [2.0, -90.0, -0.5, 0.5],
        [-1.0, 80.0, 1.5, 2.0],
    ])
    w = torch.tensor([
        [1.0, 0.25, -2.0, 0.5],
        [-0.5, 0.50, 1.0, -1.5],
    ])
    ref = x @ w.t()
    sx, sw, _ = smoothquant_migrate(x, w, alpha=0.5)
    assert torch.allclose(sx @ sw.t(), ref, atol=1e-5)

    raw_w8a8 = sym_int8_fake_quant(x) @ sym_int8_fake_quant(w).t()
    smooth_w8a8 = sym_int8_fake_quant(sx) @ sym_int8_fake_quant(sw).t()
    assert (ref - smooth_w8a8).pow(2).mean() < (ref - raw_w8a8).pow(2).mean()

    # 2. KV Cache 异轴量化形状验证
    k = torch.randn(2, 4, 16, 8)
    v = torch.randn(2, 4, 16, 8)
    k_q, k_s, v_q, v_s = quantize_kv_asymmetric_axes(k, v, qmax=7)
    assert k_s.shape == (2, 4, 1, 8) and v_s.shape == (2, 4, 16, 1)
    assert torch.isfinite(k_q.float() * k_s).all() and torch.isfinite(v_q.float() * v_s).all()
    print("all SmoothQuant and KV quantization checks passed")
