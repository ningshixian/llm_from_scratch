"""
Optimizers & Learning-Rate Schedules (nanochat / Moonlight / train-llm-from-scratch style):
- Muon: Momentum Orthogonalized by Newton-Schulz for 2D Transformer hidden weight matrices,
  paired with AdamW for embeddings, lm_head, routers, scalar heads, norms, and biases.
- Schedules: Warmup-Stable-Decay (WSD), Cosine Annealing with Linear Warmup, and Constant.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonalization (UV^T) of a 2D matrix via 5-step quintic Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    """MomentUm Orthogonalized by Newton-schulz for 2D hidden matrix parameters."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                if group["nesterov"]:
                    g = g.add(buf, alpha=beta)
                else:
                    g = buf
                orth = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                scale = max(1.0, p.size(0) / max(1, p.size(1))) ** 0.5
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * scale)
        return loss


_NON_MUON_SUBSTRINGS = ("embed", "lm_head", "router", "reward_head", "value_head")


class HybridMuonAdamW:
    """Wraps Muon (2D Transformer block matrices) + AdamW (embeddings/norms/heads/1D params)."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        muon_lr: float | None = None,
        weight_decay: float = 0.01,
    ) -> None:
        matrix_params: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_no_decay: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and not any(tok in name for tok in _NON_MUON_SUBSTRINGS):
                matrix_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_no_decay.append(p)

        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": weight_decay})
        if adam_no_decay:
            adam_groups.append({"params": adam_no_decay, "weight_decay": 0.0})
        self.adamw = torch.optim.AdamW(adam_groups, lr=lr) if adam_groups else None
        self.muon = Muon(matrix_params, lr=muon_lr or (lr * 10.0), weight_decay=weight_decay) if matrix_params else None
        self.optimizers = [opt for opt in (self.adamw, self.muon) if opt is not None]
        self.base_lrs = [g["lr"] for opt in self.optimizers for g in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, factor: float) -> None:
        idx = 0
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = self.base_lrs[idx] * factor
                idx += 1


def build_optimizer(
    model: nn.Module,
    kind: Literal["adamw", "muon"] = "adamw",
    lr: float = 1e-3,
    weight_decay: float = 0.01,
) -> HybridMuonAdamW | torch.optim.AdamW:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if kind == "muon":
        return HybridMuonAdamW(model, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)


def lr_multiplier(
    step: int,
    total_steps: int,
    schedule: Literal["cosine", "wsd", "constant"] = "cosine",
    warmup_frac: float = 0.05,
    decay_frac: float = 0.2,
    min_ratio: float = 0.1,
) -> float:
    """Compute LR multiplier in [min_ratio, 1.0] for Cosine, Warmup-Stable-Decay (WSD), or Constant."""
    if total_steps <= 0:
        return 1.0
    if schedule == "constant":
        return 1.0
    warmup = max(1, int(total_steps * warmup_frac))
    if step <= warmup:
        return max(0.0, step / warmup)
    if schedule == "wsd":
        decay_steps = max(1, int(total_steps * decay_frac))
        stable_end = max(warmup, total_steps - decay_steps)
        if step <= stable_end:
            return 1.0
        progress = min(1.0, (step - stable_end) / decay_steps)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    # cosine
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def apply_lr_schedule(
    opt,
    step: int,
    total_steps: int,
    base_lr: float,
    schedule: Literal["cosine", "wsd", "constant"] = "cosine",
) -> float:
    mult = lr_multiplier(step, total_steps, schedule=schedule)
    if isinstance(opt, HybridMuonAdamW):
        opt.set_lr_scale(mult)
        return base_lr * mult
    for g in opt.param_groups:
        g["lr"] = base_lr * mult
    return base_lr * mult
