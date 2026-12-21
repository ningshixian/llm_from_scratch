# LLM Interview OS · 大模型面试备考一体化仓库

面向 LLM 算法岗技术面试的统一 Monorepo：**八股速查 → 白板手撕 → 默写自测 → 端到端后训练消融实验** 四层闭环。  
所有核心白板与实验代码均可在 Apple Silicon (MPS) / CUDA / CPU 上轻量运行；外部大型开源参考仓已物理隔离至同级目录 `../llm-references/`，保持主工作区纯净高信噪比。

---

## 目录总览

```text
白板面试编程/
├── 01_handbook/           # 【八股区】5 份考前速刷卡 + raw_notes/ 原始长文笔记
├── 02_whiteboard/         # 【手撕区】5 大领域纯净实现（保留多轮学习沉淀注释）
├── 03_drill/              # 【刷题区】Top 15 高频默写模板、黄金单测与 progress.json
├── 04_posttrain_lab/      # 【实验台】Modern LLM + 4 周工业后训练闭环 + experiments/ 战报模板
├── 05_notebooks/          # 【笔记区】按专题归档的探索/推导 Jupyter Notebook
├── tools/                 # TorchCode 风格 drill CLI 引擎
├── tests/                 # 仓库级白板烟雾测试
├── pyproject.toml         # 统一 Python/uv/pytest 环境
└── Makefile               # 常用命令快捷入口
```

---

## 面试考点全景看板（八股 ↔ 手撕 ↔ 默写 ↔ 实验）

| 板块 | 八股速查卡 | 白板实现目录 | Drill 默写 ID | 端到端实验台 |
|---|---|---|---|---|
| **模型架构与组件** | [01_architecture.md](01_handbook/01_architecture.md) | [01_primitives/](02_whiteboard/01_primitives/) · [02_attention_arch/](02_whiteboard/02_attention_arch/) | `swiglu` · `rmsnorm` · `rope` · `gqa` · `mla` · `flash_attn` · `moe_router` | [model.py](04_posttrain_lab/model.py) |
| **预训练、分词与优化器** | [02_pretrain_and_optim.md](01_handbook/02_pretrain_and_optim.md) | [01_primitives/](02_whiteboard/01_primitives/) | `bpe` | [optim.py](04_posttrain_lab/optim.py) · [data.py](04_posttrain_lab/data.py) |
| **SFT / PEFT / RLHF / 蒸馏** | [03_posttrain_and_rlhf.md](01_handbook/03_posttrain_and_rlhf.md) | [03_posttrain_rl/](02_whiteboard/03_posttrain_rl/) | `lora` · `sft_packing` · `dpo_simpo` · `ppo_gae` · `grpo_dapo` | [pipeline.py](04_posttrain_lab/pipeline.py) · [losses.py](04_posttrain_lab/losses.py) · [stage_ppo.py](04_posttrain_lab/stage_ppo.py) · [stage_distill.py](04_posttrain_lab/stage_distill.py) |
| **推理、量化与分布式并行** | [04_inference_and_systems.md](01_handbook/04_inference_and_systems.md) | [04_systems_serving/](02_whiteboard/04_systems_serving/) | `kvcache_paged` · `tp_megatron` | [model.py](04_posttrain_lab/model.py) (KV Cache) |
| **RAG、Agent 与评测** | [05_rag_agent_eval.md](01_handbook/05_rag_agent_eval.md) | [05_rag_agent_eval/](02_whiteboard/05_rag_agent_eval/) | — | [stage_agent_rl.py](04_posttrain_lab/stage_agent_rl.py) · [eval_suite.py](04_posttrain_lab/eval_suite.py) |

---

## 快速上手

```bash
# 1. 安装/同步统一环境
uv sync

# 2. 运行全套验证（白板烟雾测试 + 后训练实验台单测）
uv run pytest

# 3. 刷题默写（TorchCode 风格）
uv run python -m tools.drill_cli list          # 查看 15 道高频题
uv run python -m tools.drill_cli start rmsnorm # 生成默写草稿 03_drill/workspace/rmsnorm.py
uv run python -m tools.drill_cli check rmsnorm # 跑黄金单测并自动记录进度
uv run python -m tools.drill_cli diff rmsnorm  # 对比参考实现
uv run python -m tools.drill_cli status        # 查看复习进度

# 4. 启动本地学习与刷题 Web UI（零额外依赖）
uv run python -m tools.ui_server              # 或 make ui，默认打开 http://127.0.0.1:8765

# 5. 后训练实验台（4 周消融脚本见 04_posttrain_lab/README.md）
uv run python 04_posttrain_lab/pipeline.py --device mps
```

---

## 外部只读参考库（已隔离至 `../llm-references/`）

- `diy-llm-cs336/` — [datawhalechina/diy-llm](https://github.com/datawhalechina/diy-llm)（斯坦福 CS336 中文课程）
- `minimind/` — MiniMind 中文小模型从零训练
- `nanochat/` — nanochat
- `nanowhale-deepseek-v4/` — 原 `09_DeepSeek_V4` 参考子项目
- `raschka-from-scratch/` — [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch) & `LLMs-from-scratch`（含原 `ch08_distillation`）
- `smollm3/` — [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
- `train-llm-from-scratch-khan/` — FareedKhan `train-llm-from-scratch`
- `pdf-cheatsheets/` — PyTorch 手册与 `makeMoE.pdf`

## 在线参考链接（原 `ref.md`）

- [TrenTorch](https://trentorch.com/) · [Problemset](https://trentorch.com/problemset) · [AI Sys RL](https://trentorch.com/modules/aisys/reinforcement-learning)
- [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch)
- [datawhalechina/hugging-infra (llm-algo-leetcode)](https://github.com/datawhalechina/hugging-infra)
- [datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm)
- [xiaodongguan/MA-RLHF](https://github.com/dhcode-cpp/MA-RLHF/tree/main/lecture)
- [duoan/TorchCode](https://github.com/duoan/TorchCode)
