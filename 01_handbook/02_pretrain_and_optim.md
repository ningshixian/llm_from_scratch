# 02 · 预训练基础、分词与优化器（八股速查卡）

> 对应白板代码：[02_whiteboard/01_primitives/](../02_whiteboard/01_primitives/) ｜ 详尽笔记：[raw_notes/01_optimizers_summary.md](raw_notes/01_optimizers_summary.md) ｜ 实验台：[optim.py](../04_posttrain_lab/optim.py)

---

## 1. 分词器：BPE（Byte Pair Encoding）
- **核心流程**：统计相邻 pair 频次 → 合并最高频 pair 为新 token → 重复直至达到目标词表大小。
- **Byte-level BPE 优势**：从 256 个字节出发，彻底消除 `<unk>`（OOV），跨语种鲁棒；中文/代码常见高频词会占用整词 token，影响压缩率与推理成本。
- **高频追问**：为什么数字分词常做单数字切分？——避免多位数切分不一致破坏算术进位规律。
- **对应代码**：[06_bpe_minimal.py](../02_whiteboard/01_primitives/06_bpe_minimal.py) · [07_minbpe.py](../02_whiteboard/01_primitives/07_minbpe.py) · [tokenizer_libs/](../02_whiteboard/01_primitives/tokenizer_libs/) ｜ 默写题：`bpe`

## 2. 损失函数与手写反向传播
- **数值稳定 Softmax / CE**：先减去每行最大值 $m = \max(x)$ 再 `exp`，防止上溢。
- **Causal LM Shift 约定**：
  - `shift_logits = logits[:, :-1, :]`（预测下一个 token）
  - `shift_labels = labels[:, 1:]`
  - 展平为 `[B*(T-1), V]` 与 `[B*(T-1)]`，padding 与 prompt 位置置 `ignore_index=-100`。
- **CE + Softmax 合并梯度**：$\frac{\partial \mathcal{L}}{\partial z} = p - y$（简洁且避免单独对 Softmax 求雅可比）。
- **对应代码**：[08_cross_entropy_loss.py](../02_whiteboard/01_primitives/08_cross_entropy_loss.py) · [09_sft_causal_lm_loss.py](../02_whiteboard/01_primitives/09_sft_causal_lm_loss.py) · [10_manual_backward_ce_rmsnorm_attn.py](../02_whiteboard/01_primitives/10_manual_backward_ce_rmsnorm_attn.py)

## 3. 优化器：AdaGrad → AdamW → Muon
| 优化器 | 核心更新 | 显存状态（每参数） | 关键特性 |
|---|---|---|---|
| **AdaGrad** | 累积梯度平方和 | 1 份（$G$） | 学习率单调衰减，易过早停滞 |
| **AdamW** | 解耦权重衰减 + 一二阶矩 + 偏差修正 | 2 份（$m, v$，FP32 共 8B/param） | 现代 LLM 基准；不对 `norm`/`bias`/1D 参数做 weight decay |
| **Muon** | 对 2D 权重梯度动量做 **Newton-Schulz 正交化** | 1 份动量 | 等价于谱范数约束下的最速下降；通常只用于隐藏层 2D 矩阵，Embedding/LM Head/1D 参数仍用 AdamW |

- **混合精度显存账本（以参数量 $\Psi$ 计）**：AdamW + BF16 混合精度训练，静态状态 ≈ 模型 BF16（2$\Psi$）+ 梯度 BF16（2$\Psi$）+ 优化器 FP32 副本与 $m, v$（12$\Psi$）= **16$\Psi$ Bytes**（7B 模型约 112GB，不含激活）。
- **对应代码**：[11_adagrad.py](../02_whiteboard/01_primitives/11_adagrad.py) · [12_adam.py](../02_whiteboard/01_primitives/12_adam.py) · [13_muon.py](../02_whiteboard/01_primitives/13_muon.py)

## 4. 训练控制：LR 调度 / 梯度累积 / 裁剪 / 激活重计算
- **Cosine vs WSD（Warmup-Stable-Decay）**：WSD 在 Stable 阶段保持恒定高学习率，随时可接一段 Decay 分支做退火和高质量数据回火（mid-training），无需提前定死总步数。
- **梯度累积陷阱**：
  - 按 token 数正确加权平均（而非无脑除以 `accum_steps`），否则变长/不等有效 token 的 micro-batch 会导致梯度偏差。
  - 只在累积边界执行 `clip_grad_norm_`、`optimizer.step()` 和 `zero_grad(set_to_none=True)`。
- **Activation Checkpointing（梯度检查点）**：前向只存层边界激活、反向时重算中间激活，以约 +33% 计算开销换取大幅激活显存下降。
- **对应代码**：[14_lr_schedule_grad_accum_ckpt.py](../02_whiteboard/01_primitives/14_lr_schedule_grad_accum_ckpt.py) · [optim.py](../04_posttrain_lab/optim.py)
