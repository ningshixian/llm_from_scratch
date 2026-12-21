# 实验战报 01：Full SFT vs LoRA（及 Sequence Packing 4D Mask）

> 对应运行：`bash ../scripts/week1_ablation.sh`

## 实验配置
- 硬件 / 设备：`mps` / `cuda` / `cpu`
- 模型配置：`d_model=`, `n_layers=`, `n_heads=`, `n_kv_heads=`
- 优化器与调度：`Muon + WSD` / `AdamW + Cosine`
- 数据与 Packing：`max_len=`, `packing=True/False`

## 指标对比
| 方法 | 可训练参数占比 | 峰值显存 | 吞吐 (tok/s) | 最终 Val Loss | Pass@1 (`/think`) | Pass@1 (`/no_think`) |
|---|---|---|---|---|---|---|
| Full SFT (Unpacked) | 100% | - | - | - | - | - |
| Full SFT (4D Packed) | 100% | - | - | - | - | - |
| LoRA (`r=8, alpha=16`) | - | - | - | - | - | - |

## 关键发现与面试话术
- 跨文档注意力隔离与 `position_ids` 重置对 loss 收敛的影响：
- 全参 vs LoRA 在小数据/小模型上的泛化与遗忘对比：
- 踩坑记录：
