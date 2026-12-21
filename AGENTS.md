# 项目定位

这是一个用于准备 LLM 算法岗技术面试的统一 **Interview OS Monorepo**，将**八股速查、白板手撕、默写刷题、端到端后训练实验台、推导 Notebook** 收拢在同一个仓库中，外部开源参考库物理隔离在同级 `../llm-references/` 目录。

## 目录职责

- `01_handbook/`：面向考前速刷的 5 份结构化八股速查卡（`01_*.md` ~ `05_*.md`），以及保留的原始长文笔记 `raw_notes/`。
- `02_whiteboard/`：按 5 大考点域归类的纯净手撕参考实现（`01_primitives/` ~ `05_rag_agent_eval/`）。
- `03_drill/` + `tools/`：TorchCode 风格的默写刷题引擎（`python -m tools.drill_cli list/start/check/diff/reset/status`），`03_drill/workspace/*.py` 已被 `.gitignore` 忽略。
- `04_posttrain_lab/`：纯 PyTorch 端到端现代后训练实验台（原 `train_from_scratch` / `modern_posttrain_lab`）及 `experiments/` 消融战报模板。
- `05_notebooks/`：按专题归档的探索/可视化 Jupyter Notebook，不干扰白板代码区。
- `tests/`：仓库级烟雾测试（全量 AST 解析 + 纯 PyTorch 白板脚本运行校验）。

## 核心保护约定（MUST）

- **严禁擅自删除或复杂化 `02_whiteboard/` 中已有的注释、简化写法或留白占位**：这些代码是作者多轮学习与刻意简化后的沉淀。若发现仅影响运行的笔误，先向用户说明，不要悄悄重写。
- 保留从零实现的核心计算步骤，不要为了代码短而替换成高级封装。
- 新增或讲解代码时，注释使用中文为主，明确张量形状符号（`B/T/S/D/H/Dh`）、掩码方向、归一化维度、`eps` 与 dtype。
- 测试和示例优先使用 tiny config、小词表、短序列和少量层，不默认下载大模型或启动长训练。
- 设备选择优先遵循 `CUDA → MPS → CPU`，并设置随机种子。

## 面试讲解标准

讲解或整理面试题时，尽量包含：
1. 一句话定义
2. 核心公式或伪代码
3. 张量形状或数据流
4. 设计动机与解决的问题
5. 时间/空间/KV Cache 复杂度
6. 与相近方法的对比
7. 常见实现陷阱
8. 高频追问与简洁答案
9. 本仓库中对应的 `01_handbook/`、`02_whiteboard/`、`03_drill/`、`04_posttrain_lab/` 路径
