import math
import torch
import torch.nn as nn
from functools import partial

"""在线性层旁路中加入可训练低秩增量的 LoRA 模块。
https://datawhalechina.github.io/llm-algo-leetcode/02_PyTorch_Algorithms/14_LoRA_Tutorial.html
"""

# 将每个线性层替换为新的 LinearWithLoRA 层
class LoRALayer(torch.nn.Module):
    def __init__(self, in_dim, out_dim, rank, lora_alpha):
        super().__init__()
        self.rank = rank
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.rank   # 关键：LoRA 一般用 alpha / rank
        self.merged = False
        
        # TODO 1：建立冻结基座与可训练低秩旁路。
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.linear.weight.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(in_dim, rank))
        self.lora_B = nn.Parameter(torch.empty(rank, out_dim))
        # 骨架初始化：B 为零，保证训练开始时 ΔW = BA = 0。
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))    # 随机初始化
        nn.init.zeros_(self.lora_B)                              # 零初始化

    def forward(self, x):
        """计算基础线性层输出，并在未 merge 时叠加 LoRA 增量。"""
        # TODO 2：计算未合并状态的低秩旁路增量。
        result = self.linear(x)
        if self.merged:
            return result
        adapter_delta = self.scaling * (x @ self.lora_A @ self.lora_B)
        return result + adapter_delta

    def merge_weights(self):
        """将 LoRA 增量合并到基础权重，并保证重复调用安全。"""
        if self.merged:
            return
        # TODO 3：生成与基座同形状的合并增量。nn.Linear.weight 形状为 (out_dim, in_dim)
        delta_weight = (self.lora_A @ self.lora_B).T * self.scaling
        with torch.no_grad():
            self.linear.weight.add_(delta_weight)
        self.merged = True

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


in_dim, out_dim = 128, 256
layer = LoRALayer(in_dim, out_dim, rank=8, lora_alpha=16)
x = torch.randn(32, 10, in_dim)
assert not layer.linear.weight.requires_grad, "主权重应该被冻结"
assert count_trainable_parameters(layer) == 8 * (in_dim + out_dim), "LoRA 可训练参数量统计错误"
assert layer.lora_A.shape == (in_dim, 8), "lora_A 形状错误"
assert layer.lora_B.shape == (8, out_dim), "lora_B 形状错误"
assert torch.allclose(layer.lora_B, torch.zeros_like(layer.lora_B)), "lora_B 初始应为 0"
# 写入非零增量以真正验证 merge_weights 转置方向是否正确
with torch.no_grad():
    layer.lora_B.normal_(0, 0.05)
out_before_merge = layer(x)
layer.merge_weights()
out_after_merge = layer(x)
assert torch.allclose(out_before_merge, out_after_merge, atol=1e-5), "merge_weights 前后输出不一致"


"""
使用 peft 实现 LoRA 微调
"""

# import torch.nn as nn
# from transformers import AutoTokenizer, AutoModel
# from peft import get_peft_model, LoraConfig, TaskType, PeftModel
# from transformers import Trainer

# # 加载基座模型
# MODEL_PATH = "qwen-1.5b"
# tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
# model = AutoModel.from_pretrained(
#     MODEL_PATH, trust_remote_code=True
# )

# # 设定 peft 参数：
# peft_config = LoraConfig(
#         task_type=TaskType.CAUSAL_LM,
#         inference_mode=False,
#         r=8,
#         lora_alpha=32,
#         lora_dropout=0.1,
#     )

# # 获取 LoRA 模型
# model = get_peft_model(model, peft_config)

# # 训练
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset= IterableWrapper(train_dataset),
#     tokenizer=tokenizer
# )
# trainer.train()
