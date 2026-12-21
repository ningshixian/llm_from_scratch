# 实验战报 04：知识蒸馏（JSD）与多轮 Agentic RL（CISPO）

> 对应运行：`bash ../scripts/week2_3_advanced.sh`

## 实验 A：Teacher → Student 知识蒸馏（JSD）
| 配置 | `jsd_beta` | Val Loss | Pass@1 | 吞吐 / 耗时 |
|---|---|---|---|---|
| Forward KL | 0.0 | - | - | - |
| JSD | 0.5 | - | - | - |
| Reverse KL | 1.0 | - | - | - |

## 实验 B：多轮 Tool-Use Agentic RL
| 算法 | Tool 调用成功率 | `<tool_response>` Mask 校验 | 最终任务准确率 |
|---|---|---|---|
| SFT Baseline | - | - | - |
| GRPO | - | `mask=0` | - |
| CISPO | - | `mask=0` | - |

## 关键发现与面试话术
- `<tool_response>` 未设 `mask=0` 会引发什么梯度污染：
- Forward KL vs Reverse KL vs JSD 在小模型蒸馏中的表现差异：
