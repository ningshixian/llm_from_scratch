"""
训练控制面试手写题：Warmup + Cosine LR / 梯度裁剪 / 梯度累积 / 激活检查点

覆盖高频考点：
1. Warmup + Cosine Annealing 学习率调度
2. 全局 L2 范数梯度裁剪 (clip_grad_norm_)
3. 梯度累积 (Gradient Accumulation) 与大 Batch 更新等价性
4. 激活检查点 (Activation Checkpointing): 前向不存中间激活，反向重算
"""

import math
import torch
import torch.nn as nn


def get_cosine_warmup_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    """线性 Warmup + 余弦退火学习率计算公式。"""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine_decay


def clip_grad_norm_manual(parameters, max_norm: float, eps: float = 1e-6) -> float:
    """手写全局 L2 范数梯度裁剪（等价于 torch.nn.utils.clip_grad_norm_）。"""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_norm = torch.sqrt(sum(g.detach().pow(2).sum() for g in grads))
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for g in grads:
            g.detach().mul_(clip_coef)
    return float(total_norm.item())


def train_with_grad_accumulation(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    micro_batches: list[tuple[torch.Tensor, torch.Tensor]],
    loss_fn,
    max_grad_norm: float = 1.0,
) -> float:
    """使用梯度累积模拟等效大 Batch 更新：每个 micro-batch 的 loss 除以累积步数。"""
    accum_steps = len(micro_batches)
    assert accum_steps > 0
    optimizer.zero_grad()
    total_loss = 0.0

    for x, y in micro_batches:
        pred = model(x)
        loss = loss_fn(pred, y)
        total_loss += float(loss.item())
        # 关键：除以 accum_steps，使累积后的梯度等于大 Batch 的均值梯度
        (loss / accum_steps).backward()

    clip_grad_norm_manual(model.parameters(), max_norm=max_grad_norm)
    optimizer.step()
    return total_loss / accum_steps


class SimpleCheckpointFn(torch.autograd.Function):
    """极简激活检查点：前向仅保存输入，反向重新运行前向以构造局部计算图。"""

    @staticmethod
    def forward(ctx, run_fn, x: torch.Tensor, *params: torch.Tensor) -> torch.Tensor:
        ctx.run_fn = run_fn
        ctx.save_for_backward(x, *params)
        with torch.no_grad():
            return run_fn(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, *params = ctx.saved_tensors
        x_re = x.detach().requires_grad_(x.requires_grad)
        with torch.enable_grad():
            out_re = ctx.run_fn(x_re)
        inputs = (x_re, *params)
        req_inputs = [t for t in inputs if t.requires_grad]
        if not req_inputs:
            return (None,) * (1 + len(inputs))
        req_grads = torch.autograd.grad(
            out_re,
            req_inputs,
            grad_outputs=grad_out,
            allow_unused=True,
        )
        grad_iter = iter(req_grads)
        grads = [next(grad_iter) if t.requires_grad else None for t in inputs]
        return (None, *grads)


def checkpoint(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """对任意子模块启用激活检查点（用额外一次前向计算换显存）。"""
    return SimpleCheckpointFn.apply(module, x, *module.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. Warmup + Cosine LR 检查
    lrs = [get_cosine_warmup_lr(s, warmup_steps=2, total_steps=6, max_lr=1e-3, min_lr=1e-4) for s in range(7)]
    assert abs(lrs[0] - 5e-4) < 1e-12 and abs(lrs[1] - 1e-3) < 1e-12
    assert abs(lrs[6] - 1e-4) < 1e-12

    # 2. 梯度累积与完整大 Batch 更新数值等价性
    x_full = torch.randn(8, 4)
    y_full = torch.randn(8, 2)
    loss_fn = nn.MSELoss()

    m1 = nn.Linear(4, 2)
    m2 = nn.Linear(4, 2)
    m2.load_state_dict(m1.state_dict())

    opt1 = torch.optim.SGD(m1.parameters(), lr=0.1)
    opt2 = torch.optim.SGD(m2.parameters(), lr=0.1)

    opt1.zero_grad()
    loss_fn(m1(x_full), y_full).backward()
    clip_grad_norm_manual(m1.parameters(), max_norm=0.5)
    opt1.step()

    micros = [(x_full[i:i + 2], y_full[i:i + 2]) for i in range(0, 8, 2)]
    train_with_grad_accumulation(m2, opt2, micros, loss_fn, max_grad_norm=0.5)
    assert torch.allclose(m1.weight, m2.weight, atol=1e-6)

    # 3. Activation Checkpointing 梯度等价性
    block = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 4))
    x_ckpt = torch.randn(2, 4, requires_grad=True)
    x_ref = x_ckpt.detach().clone().requires_grad_(True)

    y_ref = block(x_ref).sum()
    y_ref.backward()
    ref_w_grad = block[0].weight.grad.clone()
    block.zero_grad()

    y_ckpt = checkpoint(block, x_ckpt).sum()
    y_ckpt.backward()
    assert torch.allclose(x_ckpt.grad, x_ref.grad, atol=1e-6)
    assert torch.allclose(block[0].weight.grad, ref_w_grad, atol=1e-6)
    print("all training control checks passed")
