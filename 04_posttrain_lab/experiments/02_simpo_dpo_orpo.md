# 实验战报 02：SimPO vs DPO / IPO / ORPO 偏好对齐消融

> 对应运行：`bash ../scripts/week1_ablation.sh`

## 实验配置
- 起点模型：`checkpoints/sft.pt`
- 超参数：`beta=`, `gamma=`, `lr=`, `epochs=`

## 指标对比
| 算法 | 是否需要 Ref 模型 | 峰值显存 | 选中/拒绝 Margin | 响应平均长度 | Pass@1 | 备注 |
|---|---|---|---|---|---|---|
| DPO | 是 | - | - | - | - | - |
| IPO | 是 | - | - | - | - | - |
| SimPO | 否 | - | - | - | - | - |
| ORPO | 否 | - | - | - | - | - |

## 关键发现与面试话术
- SimPO 省去 Reference Model 的显存/耗时收益：
- 长度偏置与过拟合现象观察：
