"""
手写反向传播面试裸代码：ReLU / Softmax+CrossEntropy / RMSNorm / Scaled Dot-Product Attention

覆盖高频考点：
1. ReLU 门控反向: dx = dy * (x > 0)
2. Softmax + CrossEntropy 融合梯度: dL/dz = (softmax(z) - one_hot(y)) / N_valid (忽略 ignore_index)
3. RMSNorm 前向与反向: 归一化缩放 + 方差均值项耦合梯度
4. Attention 反向链路 + torch.autograd.Function:
   O = P @ V -> dV = P^T @ dO, dP = dO @ V^T
   P = softmax(S) -> dS = P * (dP - sum(P * dP, dim=-1, keepdim=True))
   S = Q @ K^T / sqrt(d) -> dQ = dS @ K / sqrt(d), dK = dS^T @ Q / sqrt(d)
"""

import math
import torch
import torch.nn.functional as F


def relu_backward(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """ReLU 反向传播（约定 x == 0 时梯度为 0）。"""
    return grad_out * (x > 0).to(grad_out.dtype)


def softmax_ce_loss_and_grad(
    logits: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """数值稳定的 Softmax + CrossEntropy 前向损失与对 logits 的精确梯度。

    Args:
        logits: [N, C] 未归一化分数
        labels: [N] 整数类别标签，支持 ignore_index
    """
    assert logits.ndim == 2 and labels.ndim == 1 and logits.size(0) == labels.size(0)
    assert reduction in ("mean", "sum")

    valid_mask = labels != ignore_index
    valid_count = valid_mask.sum()
    if valid_count.item() == 0:
        raise ValueError("当前 batch 没有有效监督样本")

    # log_softmax 减去行最大值防止 exp 溢出
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    safe_labels = labels.masked_fill(~valid_mask, 0)
    nll = -log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    nll = nll * valid_mask.to(logits.dtype)

    one_hot = F.one_hot(safe_labels, num_classes=logits.size(-1)).to(logits.dtype)
    one_hot = one_hot * valid_mask.unsqueeze(-1).to(logits.dtype)

    # 核心公式: dL/dz = p - y（有效样本），忽略位置梯度为 0
    grad = (probs - one_hot) * valid_mask.unsqueeze(-1).to(logits.dtype)
    loss = nll.sum()
    if reduction == "mean":
        loss = loss / valid_count
        grad = grad / valid_count
    return loss, grad


def rmsnorm_forward_backward(
    x: torch.Tensor, weight: torch.Tensor, dout: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RMSNorm 手写前向与反向传播。

    前向:
        rms_inv = 1 / sqrt(mean(x^2, dim=-1, keepdim=True) + eps)
        x_hat = x * rms_inv
        y = x_hat * weight
    反向:
        dw = sum(dout * x_hat, dim=除最后一维外)
        dx_hat = dout * weight
        dx = rms_inv * (dx_hat - x_hat * mean(dx_hat * x_hat, dim=-1, keepdim=True))
    """
    rms_inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_hat = x * rms_inv
    y = x_hat * weight

    reduce_dims = tuple(range(x.ndim - 1))
    dweight = (dout * x_hat).sum(dim=reduce_dims) if reduce_dims else (dout * x_hat)
    dx_hat = dout * weight
    # 减去沿着归一化方向的投影分量
    dx = rms_inv * (dx_hat - x_hat * (dx_hat * x_hat).mean(dim=-1, keepdim=True))
    return y, dx, dweight


def attention_backward_manual(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, p: torch.Tensor, dout: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """单头 Attention 反向传播：[B, N, d] -> (dq, dk, dv)。"""
    scale = 1.0 / math.sqrt(q.size(-1))
    dv = torch.matmul(p.transpose(-2, -1), dout)
    dp = torch.matmul(dout, v.transpose(-2, -1))
    # Softmax 反向: dS_ij = P_ij * (dP_ij - sum_k P_ik * dP_ik)
    row_dot = (p * dp).sum(dim=-1, keepdim=True)
    ds = p * (dp - row_dot)
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-2, -1), q) * scale
    return dq, dk, dv


class CustomAttention(torch.autograd.Function):
    """自定义 Autograd 算子封装单头缩放点积 Attention。"""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(q.size(-1))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        p = F.softmax(scores, dim=-1)
        out = torch.matmul(p, v)
        ctx.save_for_backward(q, k, v, p)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, p = ctx.saved_tensors
        return attention_backward_manual(q, k, v, p, dout)


if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. ReLU & CrossEntropy 反向验证
    x_relu = torch.tensor([-1.5, 0.0, 2.0], requires_grad=True)
    up = torch.tensor([0.5, 1.0, -0.4])
    F.relu(x_relu).backward(up)
    assert torch.allclose(x_relu.grad, relu_backward(up, x_relu.detach()))

    logits = torch.randn(4, 5, requires_grad=True)
    labels = torch.tensor([1, -100, 3, 0])
    loss_m, grad_m = softmax_ce_loss_and_grad(logits.detach(), labels, reduction="mean")
    ref_loss = F.cross_entropy(logits, labels, ignore_index=-100)
    ref_loss.backward()
    assert torch.allclose(loss_m, ref_loss.detach(), atol=1e-6)
    assert torch.allclose(grad_m, logits.grad, atol=1e-6)
    assert torch.count_nonzero(grad_m[1]) == 0

    # 2. RMSNorm 反向验证
    x_norm = torch.randn(2, 4, 8, requires_grad=True)
    w_norm = torch.randn(8, requires_grad=True)
    dout_norm = torch.randn(2, 4, 8)
    y_ref = x_norm * torch.rsqrt(x_norm.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w_norm
    y_ref.backward(dout_norm)
    y_m, dx_m, dw_m = rmsnorm_forward_backward(x_norm.detach(), w_norm.detach(), dout_norm)
    assert torch.allclose(y_m, y_ref.detach(), atol=1e-6)
    assert torch.allclose(dx_m, x_norm.grad, atol=1e-5)
    assert torch.allclose(dw_m, w_norm.grad, atol=1e-5)

    # 3. Attention gradcheck（需 float64）
    q = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    v = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(CustomAttention.apply, (q, k, v), eps=1e-6, atol=1e-4)
    print("all manual backward checks passed")
