# 实验战报 03：PPO vs GRPO / Dr.GRPO / DAPO / GSPO 消融

> 对应运行：`bash ../scripts/week1_ablation.sh`

## 实验配置
- 起点模型：`checkpoints/sft.pt`
- 课程阶段：Level 1 → Level 3
- 采样组大小 `G=`，KL 系数 `beta=`

## 指标对比
| 算法 | Critic | Pass@1 | Pass@4 | KL 散度 | 平均回复长度 | 零方差组比例 |
|---|---|---|---|---|---|---|
| PPO (RM) | 有 | - | - | - | - | - |
| GRPO | 无 | - | - | - | - | - |
| Dr. GRPO | 无 | - | - | - | - | - |
| DAPO (`clip_high=0.28`) | 无 | - | - | - | - | - |
| GSPO | 无 | - | - | - | - | - |

## 关键发现与面试话术
- 为什么小模型 RLVR 必须配课程学习：
- Dr. GRPO 如何抑制错误长回复膨胀：
- DAPO `filter_groups` + `clip_high=0.28` 对训练后期探索坍塌的改善：
