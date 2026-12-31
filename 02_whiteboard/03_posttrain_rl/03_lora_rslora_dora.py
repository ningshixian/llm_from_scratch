"""
LoRA 变体面试手写对比：LoRA vs rsLoRA vs DoRA + 参数预算反推

核心考点：
1. LoRA:   s = alpha / r,       W' = W + s * (B @ A)
2. rsLoRA: s = alpha / sqrt(r), 解决大 rank 下梯度/增量尺度衰减问题
3. DoRA:   W' = m * (W + s * B @ A) / ||W + s * B @ A||_{2, row}
           将权重分解为幅度 m (out_features,) 与方向矩阵，逼近全参数微调行为
4. 参数预算反推: DoRA 需额外扣除每个输出通道的幅度参数 out_features
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAVariantLinear(nn.Module):
    """统一封装 LoRA / rsLoRA / DoRA 三种线性适配器前向。"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        variant: str = "lora",
    ):
        super().__init__()
        assert variant in ("lora", "rslora", "dora")
        assert rank > 0 and alpha > 0
        self.variant = variant
        self.rank = rank
        self.scaling = alpha / math.sqrt(rank) if variant == "rslora" else alpha / rank

        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad = False

        # 注意 nn.Linear.weight 形状为 (out_features, in_features)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        if variant == "dora":
            # 初始化幅度向量 m 为基座权重每行的 L2 范数，保证初始前向等价于基座模型
            row_norm = self.base.weight.detach().norm(p=2, dim=1)
            self.magnitude = nn.Parameter(row_norm)
        else:
            self.register_parameter("magnitude", None)

    def effective_weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scaling
        adapted = self.base.weight + delta
        if self.variant != "dora":
            return adapted
        # 逐输出通道（行）L2 归一化方向，再乘可学习幅度 m（PEFT 省显存版常对 row_norm 做 detach()）
        row_norm = adapted.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
        return self.magnitude.unsqueeze(1) * (adapted / row_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight())


def qlora_forward(
    x: list[list[float]],
    quantized_W: list[list[int]],
    scale: float,
    zero_point: float,
    A: list[list[float]],
    B: list[list[float]],
    alpha: float = 1.0
) -> list[list[float]]:
    """
    QLoRA forward pass with 4-bit quantized frozen weights.
    
    Args:
        x: Input matrix (batch_size x in_features)
        quantized_W: 4-bit quantized weights (in_features x out_features)
            Values are integers that need to be dequantized
        scale: Quantization scale factor
        zero_point: Quantization zero point for dequantization
        A: LoRA matrix A (rank x out_features) - full precision
        B: LoRA matrix B (in_features x rank) - full precision
        alpha: LoRA scaling factor
        
    Returns:
        Output matrix (batch_size x out_features)
    """
    x = np.array(x, dtype=float)
    quantized_W = np.array(quantized_W, dtype=float)
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)

    # 1. dequantize frozen weight
    W = scale * (quantized_W - zero_point)

    # 2. base output + LoRA update
    base = x @ W
    lora = x @ B @ A

    out = base + alpha * lora
    return out.tolist()


def count_adapter_parameters(
    module_shapes: dict[str, tuple[int, int]],
    target_modules: list[str],
    rank: int,
    use_dora: bool = False,
) -> int:
    """计算目标模块上 LoRA / DoRA 的可训练参数总量。"""
    total = 0
    for name in target_modules:
        in_f, out_f = module_shapes[name]
        total += rank * (in_f + out_f) + (out_f if use_dora else 0)
    return total


def max_rank_for_budget(
    module_shapes: dict[str, tuple[int, int]],
    target_modules: list[str],
    max_trainable_params: int,
    use_dora: bool = False,
) -> int:
    """在固定可训练参数上限内反推最大可用 rank。"""
    rank_unit = sum(in_f + out_f for in_f, out_f in (module_shapes[n] for n in target_modules))
    fixed_params = sum(module_shapes[n][1] for n in target_modules) if use_dora else 0
    if max_trainable_params <= fixed_params:
        return 0
    return (max_trainable_params - fixed_params) // rank_unit


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    for v in ("lora", "rslora", "dora"):
        layer = LoRAVariantLinear(16, 12, rank=4, alpha=8.0, variant=v)
        # 初始 B=0 时三种变体输出都应与冻结基座完全一致
        assert torch.allclose(layer(x), layer.base(x), atol=1e-5)

    shapes = {"q_proj": (16, 16), "v_proj": (16, 8)}
    assert count_adapter_parameters(shapes, ["q_proj", "v_proj"], 4, use_dora=False) == 224
    assert count_adapter_parameters(shapes, ["q_proj", "v_proj"], 4, use_dora=True) == 248
    assert max_rank_for_budget(shapes, ["q_proj", "v_proj"], 224, use_dora=True) == 3
    print("all lora variants checks passed")
