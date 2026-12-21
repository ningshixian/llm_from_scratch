# 03 · 后训练、PEFT、RLHF 与蒸馏（八股速查卡）

> 对应白板代码：[02_whiteboard/03_posttrain_rl/](../02_whiteboard/03_posttrain_rl/) ｜ 详尽笔记：[raw_notes/03_llm_training_practice.md](raw_notes/03_llm_training_practice.md) ｜ 实验台：[04_posttrain_lab/](../04_posttrain_lab/)

---

## 1. SFT 数据掩码与 Sequence Packing
- **Assistant-Only Loss Mask**：Prompt 与 `<tool_response>` 等观察 token 设 `label=-100`（不参与策略梯度或 CE 损失），只对模型生成的 assistant token 计算 loss。
- **Sequence Packing 核心风险与修复**：
  1. **跨样本注意力泄漏**：必须构造 4D block-diagonal causal mask（同 `doc_id` 且 $i \ge j$ 才可见）。
  2. **位置编码错位**：每段样本的 `position_ids` 必须从 0 重新重置。
- **对应代码**：[01_sft_mask_and_training_loop.py](../02_whiteboard/03_posttrain_rl/01_sft_mask_and_training_loop.py) · [04_sft_end_to_end.py](../02_whiteboard/03_posttrain_rl/04_sft_end_to_end.py) · [05_sft_packing_4d_mask.py](../02_whiteboard/03_posttrain_rl/05_sft_packing_4d_mask.py) ｜ 默写题：`sft_packing`

## 2. PEFT：LoRA / rsLoRA / DoRA / QLoRA
- **LoRA 公式**：$W' = W_0 + \frac{\alpha}{r} B A$，初始化 $A \sim \mathcal{N}(0, \sigma^2)$、$B = 0$，保证训练起始点与原模型完全等价。推理前可合并权重，**零推理延迟**。
- **变体对比**：
  - **rsLoRA**：缩放系数改为 $\frac{\alpha}{\sqrt{r}}$，高秩 $r$ 下梯度更稳定不塌缩。
  - **DoRA**：将权重分解为幅值 $m$ 和方向 $V/\|V\|$，仅对方向做低秩更新，效果逼近全参微调。
  - **QLoRA**：基座 4-bit NF4 量化 + 双重量化 + 分页优化器，显著降低显存。
- **对应代码**：[02_lora_and_weight_merge.py](../02_whiteboard/03_posttrain_rl/02_lora_and_weight_merge.py) · [03_lora_rslora_dora.py](../02_whiteboard/03_posttrain_rl/03_lora_rslora_dora.py) ｜ 默写题：`lora`

## 3. 偏好对齐：RM / PPO / DPO 家族
- **Reward Model（Bradley-Terry）**：$\mathcal{L}_{\text{RM}} = -\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$，通常取序列最后一个有效 token（EOS）的隐状态过线性头。
- **4-Model RLHF-PPO**：Actor / Ref / Critic / Reward。要点：Token 级 reward 仅在 EOS 给标量，其余位置加 $-\beta \cdot \text{KL}$ 惩罚；GAE 递推 `delta = r_t + gamma * V_{t+1} * (1-done) - V_t`；对有效 response token 做 Masked Advantage Whiten。
- **离线/无 Critic 偏好优化对比**：
| 算法 | 是否需要 Ref | 核心公式/差异 |
|---|---|---|
| **DPO** | 需要（存 logp 离线化可省显存） | $-\log \sigma(\beta (\Delta \log \pi_w - \Delta \log \pi_l))$ |
| **IPO** | 需要 | 用平方回归损失替换 log-sigmoid，缓解 DPO 过拟合与 margin 无限放大 |
| **SimPO** | **不需要** | 用平均 logprob 替代 sum logprob 并减去 target margin $\gamma$，省 50% 模型显存 |
| **ORPO** | **不需要** | 将 SFT loss 与 odds ratio 偏好惩罚合并为单阶段训练 |
| **KTO** | 需要 | 只需二元好坏标签（无需成对 chosen/rejected），适合真实用户点踩/点赞 |

- **对应代码**：[06_bradley_terry_reward_model.py](../02_whiteboard/03_posttrain_rl/06_bradley_terry_reward_model.py) · [07_ppo_clip_gae.py](../02_whiteboard/03_posttrain_rl/07_ppo_clip_gae.py) · [08_rlhf_ppo_4model.py](../02_whiteboard/03_posttrain_rl/08_rlhf_ppo_4model.py) · [09_dpo_loss.py](../02_whiteboard/03_posttrain_rl/09_dpo_loss.py) · [10_preference_variants_simpo_orpo_ipo.py](../02_whiteboard/03_posttrain_rl/10_preference_variants_simpo_orpo_ipo.py) · [13_kto_loss.py](../02_whiteboard/03_posttrain_rl/13_kto_loss.py) ｜ 默写题：`ppo_gae`, `dpo_simpo`

## 4. 推理强化学习（RLVR）：GRPO → Dr.GRPO / DAPO / GSPO / CISPO
- **GRPO**：去掉 Critic，对同一 prompt 采样 $G$ 条回答，用组内相对奖励标准化做优势：$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$；KL 常用无偏非负 Schulman k3 估计：$\exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$。
- **常见病灶与演进方案**：
  - **Dr. GRPO**：去掉除以 `std`（避免极易/极难题目梯度爆炸）和序列长度均值归一化（避免错误长回答被惩罚变轻导致长度膨胀）。
  - **DAPO**：`clip_high=0.28`（Clip-Higher 保护低概率探索词不早衰）+ Dynamic Sampling 过滤全对/全错零方差组 + Token-level loss + Overlong 奖励塑形。
  - **GSPO**：将重要性比率从 token 级提升到 sequence 级（几何平均），对 MoE 与长推理链更稳。
  - **CISPO**：直接对重要性采样权重做截断并 `detach`，保留所有 token 的策略梯度信号（避免 PPO 硬裁导致熵坍塌）。
- **RLOO / REINFORCE++**：RLOO 使用 Leave-One-Out 组基线（低方差无偏）；REINFORCE++ 使用全 batch 优势标准化并结合逐 token KL 惩罚。
- **对应代码**：[11_grpo_loss.py](../02_whiteboard/03_posttrain_rl/11_grpo_loss.py) · [12_rlvr_variants_drgrpo_dapo_gspo_cispo.py](../02_whiteboard/03_posttrain_rl/12_rlvr_variants_drgrpo_dapo_gspo_cispo.py) · [14_rloo_loss.py](../02_whiteboard/03_posttrain_rl/14_rloo_loss.py) · [15_train_reinforce_pp.py](../02_whiteboard/03_posttrain_rl/15_train_reinforce_pp.py) · [dapo/](../02_whiteboard/03_posttrain_rl/dapo/) ｜ 默写题：`grpo_dapo`

## 5. 知识蒸馏与 On-Policy Distillation（GKD/OPD）
- **Forward KL**（mode-covering，覆盖教师全分布，适合离线 SFT 蒸馏）vs **Reverse KL**（mode-seeking，聚焦教师主峰，避免学生分配概率到低质长尾）vs **Generalized JSD($\beta$)**（两者平滑插值）。
- **On-Policy Distillation**：让学生自己采样轨迹，再由教师在学生分布上给逐 token logprob 指导，显著减轻暴露偏差（exposure bias）。
- **对应代码**：[16_kd_and_on_policy_distillation.py](../02_whiteboard/03_posttrain_rl/16_kd_and_on_policy_distillation.py) · [stage_distill.py](../04_posttrain_lab/stage_distill.py)
