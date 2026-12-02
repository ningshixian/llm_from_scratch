# LLM From Scratch · 大模型面试白板复习与实验仓库

面向 LLM 算法岗技术面试的极简手撕与原理实验仓库，按 **00 → 18** 面试考点顺序组织，聚焦**模型架构、后训练对齐、推理加速、量化与分布式并行、RAG 与 Agent 工程**五大核心板块。所有核心白板脚本均保持零冗余依赖、结构清晰，可在 CPU 上秒级运行验证。

---

## 高频面试白板速查索引

### 1. 基础组件与训练控制 (`00_Prerequisites/` ~ `02_Transformer/`)
| 高频考点 | 核心内容 | 代码路径 |
|---|---|---|
| PyTorch 速查 | PyTorch 常用算子与张量操作手册 | `00_Prerequisites/Pytorch/` |
| 激活函数 | SwiGLU、Softmax、常见激活函数对比 | `01_Foundation/01_activations/swiglu.py` |
| 归一化 | LayerNorm、RMSNorm 手写实现与对比 | `01_Foundation/02_normalization/layernorm_and_rmsnorm.py` |
| 位置编码 | Sin-Cos PE、RoPE（奇偶配对版 / 半维旋转 `rotate_half` 版）、YaRN | `01_Foundation/03_position_encoding/rope_interleaved.py`, `rope_rotate_half.py`, `sin_cos_pe.py` |
| 分词器 | BPE 从零手撕与最小实现 | `01_Foundation/04_tokenization/bpe/bpe_minimal.py`, `minbpe.py` |
| 损失与反向传播 | CrossEntropy、SFT Loss、手写 ReLU/CE/RMSNorm/Attention Backward (`autograd.Function`) | `01_Foundation/05_loss_and_backward/cross_entropy_loss.py`, `sft_causal_lm_loss.py`, `manual_backward_ce_rmsnorm_attn.py` |
| 优化器与训练控制 | AdaGrad、Adam、Muon；Warmup+Cosine LR、梯度裁剪、梯度累积、Activation Checkpointing | `01_Foundation/06_optimizers_and_training/adam.py`, `adagrad.py`, `muon/muon.py`, `lr_schedule_grad_accum_ckpt.py` |
| Transformer 主干 | Self-Attention、Causal Mask、MHA、LayerNorm、FFN、Transformer Block 与玩具 LM 训练 | `02_Transformer/01_self_attention.py` ~ `07_train_toy_lm.py` |

### 2. 注意力与主流模型架构 (`03_Attention/` ~ `09_DeepSeek_V4/`)
| 高频考点 | 核心内容 | 代码路径 |
|---|---|---|
| 注意力演进 | MHA / MQA / GQA / MLA（含 RoPE + KV Cache） | `03_Attention/01_MHA/mha.py`, `02_MQA/mqa.py`, `03_GQA/gqa.py`, `04_MLA/mla_rope_kvcache.py` |
| 高效注意力 | FlashAttention（Online Softmax + 分块前向）、Sliding Window Attention、Linear Attention | `03_Attention/05_Flash_Attention/online_softmax_flash_attention.py`, `06_Sliding_Window_Attention/sliding_window_attention.py`, `07_Linear_Attention/linear_attention.py` |
| 经典与前沿架构 | BERT、GPT-2 (KV Cache)、Llama 3、DeepSeek-V3/V4 | `04_BERT/`, `05_GPT2/gpt_with_kv_cache.py`, `06_Llama3/transformer.py`, `08_DeepSeek_V3/deepseek_v3_model.py`, `09_DeepSeek_V4/` |
| 混合专家 (MoE) | Top-K 稀疏路由、Auxiliary Load Balancing Loss | `07_MoE/sparse_moe_topk_router.py`, `07_MoE/moe_load_balancing_loss.py` |

### 3. 后训练：SFT / PEFT / RLHF / 蒸馏 (`10_SFT_and_PEFT/` ~ `12_Distillation_OPD/`)
| 高频考点 | 核心内容 | 代码路径 |
|---|---|---|
| SFT 与参数高效微调 | SFT 数据掩码 (`-100`) 与训练循环、Sequence Packing 4D 掩码与位置重置、LoRA 旁路与权重合并、rsLoRA / DoRA 与参数预算 | `10_SFT_and_PEFT/01_sft_mask_and_training_loop.py`, `05_sft_packing_4d_mask.py`, `02_lora_and_weight_merge.py`, `03_lora_rslora_dora.py`, `04_sft_end_to_end.py` |
| 奖励模型 (RM) | Last-Token RewardHead、Bradley-Terry 成对损失、Brier 温度校准 | `11_RLHF_and_Alignment/01_Reward_Model/bradley_terry_reward_model.py` |
| 在线 RLHF (PPO) | 标准 PPO-Clip + GAE、4-Model RLHF-PPO（动态 `<eos>` 掩码、Masked Whiten、GAE 边界阻断） | `11_RLHF_and_Alignment/02_PPO/ppo_clip_gae.py`, `rlhf_ppo_4model.py` |
| 偏好对齐与无 Critic 优化 | DPO / IPO / SimPO / ORPO、GRPO / Dr. GRPO / DAPO / GSPO / CISPO、KTO、RLOO、REINFORCE++ | `11_RLHF_and_Alignment/03_DPO/dpo_loss.py`, `preference_variants_simpo_orpo_ipo.py`, `04_GRPO/grpo_loss.py`, `rlvr_variants_drgrpo_dapo_gspo_cispo.py`, `05_KTO/kto_loss.py`, `06_RLOO/rloo_loss.py`, `07_REINFORCE_PlusPlus/`, `08_DAPO/` |
| 知识蒸馏与 OPD | Forward KL / Reverse KL / Generalized JSD 与 On-Policy Distillation (GKD/OPD) | `12_Distillation_OPD/01_kd_and_on_policy_distillation.py`, `02_opd_loss_notebook.ipynb` |

### 4. 推理、评测、量化与分布式 (`13_Inference_and_Serving/` ~ `16_Distributed_Parallelism/`)
| 高频考点 | 核心内容 | 代码路径 |
|---|---|---|
| 解码与投机采样 | Greedy、Temperature、Top-K、Top-P、Repetition Penalty、Beam Search、贪心/概率拒绝采样版 Speculative Decoding | `13_Inference_and_Serving/01_decoding_and_speculative_sampling.py` |
| KV Cache 与复用 | MHA/GQA/MLA KV Cache、预分配 Cache、vLLM PagedAttention、Prefix Cache、SGLang RadixAttention | `13_Inference_and_Serving/02_kvcache_mha_gqa_mla.py`, `03_vllm_paged_attention.py`, `04_prefix_cache_matching.py`, `05_sglang_radix_attention.py` |
| 推理调度 | Continuous Batching + Chunked Prefill 调度 | `13_Inference_and_Serving/06_continuous_batching_chunked_prefill.py` |
| 模型评测 | 手写 BLEU / ROUGE / Perplexity，LightEval / Ragas / DeepEval / LLM-as-a-Judge | `14_Evaluation/metrics/`, `14_Evaluation/` |
| 模型量化与 QAT | 对称/非对称量化与反量化 (Per-Tensor / Per-Channel / Per-Group)、EMA Observer + STE 伪量化 | `15_Quantization/01_quantization_w8a16_and_qat_ste.py` |
| 大模型激活与 KV 量化 | SmoothQuant 通道平滑迁移激活异常值、KIVI KV Cache 异轴量化 | `15_Quantization/02_smoothquant_and_kv_quantization.py` |
| 张量并行 (TP) | Megatron-LM Column/Row Parallel、配对 MLP 单次 All-Reduce、GQA Head TP 规划 | `16_Distributed_Parallelism/01_tensor_parallel_megatron.py` |
| ZeRO 与流水线并行 | ZeRO-1/2/3 显存账本对比、GPipe (Fill-Drain) vs 1F1B 调度气泡率与峰值激活 | `16_Distributed_Parallelism/02_zero_and_pipeline_1f1b.py` |
| 序列并行 (CP) | Ring Attention 序列切分与 Online Softmax 环形归并 | `16_Distributed_Parallelism/03_context_parallel_ring_attention.py` |

### 5. RAG 与 Agent 工程 (`17_RAG/`, `18_Agent/`)
| 高频考点 | 核心内容 | 代码路径 |
|---|---|---|
| 分块与检索评测 | 滑动窗口与递归语义分块、Recall@K / MRR@K / NDCG@K | `17_RAG/01_chunking_and_retrieval_metrics.py` |
| 混合检索与重排 | Okapi BM25 从零实现、Dense Cosine 检索、RRF 倒数排序融合、MMR 多样性重排 | `17_RAG/02_hybrid_retrieval_bm25_rrf_mmr.py` |
| Agent 工具与循环 | Tool Schema 注册校验、ReAct (`Thought/Action/Observation`) 调度与容错闭环 | `18_Agent/01_react_and_tool_calling.py` |
| 记忆管理与 Agentic RL | 上下文滑动窗口摘要压缩、多轮轨迹 Action Mask（排除 Tool Observation）、折扣回报归因 | `18_Agent/02_context_memory_and_agentic_rl.py` |

---

## 参考资料

1. [datawhalechina/llm-algo-leetcode](https://github.com/datawhalechina/llm-algo-leetcode)
2. [datawhalechina/happy-llm](https://github.com/datawhalechina/happy-llm)（从零构建大模型）
3. [datawhalechina/diy-llm](https://github.com/datawhalechina/diy-llm)（斯坦福 CS336 中文课程）
4. [xiaodongguan/MA-RLHF](https://github.com/dhcode-cpp/MA-RLHF/tree/main/lecture)
5. [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
6. [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)
7. [duoan/TorchCode](https://github.com/duoan/TorchCode)（白板手撕 Transformer 面试刷题）
