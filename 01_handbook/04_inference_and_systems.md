# 04 · 推理加速、量化与分布式并行（八股速查卡）

> 对应白板代码：[02_whiteboard/04_systems_serving/](../02_whiteboard/04_systems_serving/)

---

## 1. 解码与投机采样（Speculative Decoding）
- **采样控制**：Temperature（缩放 logits）、Top-K（截断前 K）、Top-P（核采样，截断累积概率达 P）、Repetition Penalty（抑制已出现 token）。
- **Speculative Decoding**：小模型（Draft）串行生成 $\gamma$ 个候选 token → 大模型（Target）单次前向并行验证 → 概率拒绝采样接受条件 $\min(1, p(x)/q(x))$，拒绝时从 $\text{norm}(\max(0, p - q))$ 重采样，**数学上严格无损保持 Target 分布**。
- **对应代码**：[01_decoding_and_speculative_sampling.py](../02_whiteboard/04_systems_serving/01_decoding_and_speculative_sampling.py)

## 2. KV Cache、PagedAttention 与 RadixAttention
- **显存公式**：$2 \times L \times H_{kv} \times D_h \times T \times B \times \text{bytes}$（MLA 用 $d_c + d_R$ 替代 $2 H_{kv} D_h$）。
- **vLLM PagedAttention**：借鉴 OS 虚拟内存分页，逻辑 KV 块通过 Block Table 映射到非连续物理块，几乎消除外部碎片并支持 Copy-on-Write 前缀共享。
- **SGLang RadixAttention**：用基数树（Radix Tree）管理所有请求的 KV 前缀，自动实现多轮对话 / Few-shot / Tree-of-Thought 共享前缀复用与 LRU 驱逐。
- **Continuous Batching & Chunked Prefill**：迭代级调度（谁结束谁退出、新请求立刻插槽）；把长 Prefill 拆 chunk 与 Decode 混合组批，消除 Decode 尾延迟毛刺（TPOT）。
- **对应代码**：[02_kvcache_mha_gqa_mla.py](../02_whiteboard/04_systems_serving/02_kvcache_mha_gqa_mla.py) · [03_vllm_paged_attention.py](../02_whiteboard/04_systems_serving/03_vllm_paged_attention.py) · [04_prefix_cache_matching.py](../02_whiteboard/04_systems_serving/04_prefix_cache_matching.py) · [05_sglang_radix_attention.py](../02_whiteboard/04_systems_serving/05_sglang_radix_attention.py) · [06_continuous_batching_chunked_prefill.py](../02_whiteboard/04_systems_serving/06_continuous_batching_chunked_prefill.py) ｜ 默写题：`kvcache_paged`

## 3. 模型量化：W8A16 / QAT-STE / SmoothQuant / KIVI
- **对称 vs 非对称量化**：$q = \text{clip}(\text{round}(x/s) + z, q_{\min}, q_{\max})$；粒度 Per-Tensor → Per-Channel → Per-Group（越细精度越高、元信息略增）。
- **QAT 与 STE**：`round` 导数几乎处处为 0，前向取整、反向用直通估计器（Straight-Through Estimator）近似梯度为 1。
- **SmoothQuant**：激活存在跨通道异常值（outliers）难量化、权重平滑易量化，乘以平衡因子 $s_j = \max|X_j|^\alpha / \max|W_j|^{1-\alpha}$ 将量化难度从激活迁移到权重，支持 W8A8。
- **KIVI（KV Cache 量化）**：Key 沿 **per-channel** 量化（异常值固定在特定通道），Value 沿 **per-token** 量化。
- **对应代码**：[07_quantization_w8a16_and_qat_ste.py](../02_whiteboard/04_systems_serving/07_quantization_w8a16_and_qat_ste.py) · [08_smoothquant_and_kv_quantization.py](../02_whiteboard/04_systems_serving/08_smoothquant_and_kv_quantization.py)

## 4. 分布式并行：TP / ZeRO / PP-1F1B / CP
| 并行维度 | 切分对象 | 核心通信原语 | 典型适用场景 |
|---|---|---|---|
| **TP（Megatron-LM）** | 权重矩阵（Column → Row 配对） | 每块前向/反向各 2 次 All-Reduce（MLP 1 次 + Attn 1 次） | 机内 NVLink 高带宽 |
| **ZeRO-1 / 2 / 3** | 优化器状态 / +梯度 / +参数 | Reduce-Scatter + All-Gather | 消除数据并行内存冗余 |
| **PP（GPipe vs 1F1B）** | 按层切分 stage | 点对点 P2P 传激活/梯度 | 跨机低带宽；1F1B 峰值激活显存仅 $O(P)$（优于 GPipe 的 $O(M)$），气泡率 $\frac{P-1}{M+P-1}$ |
| **CP（Ring Attention）** | 长序列维 $T$ | 环形 P2P 传递 KV 块 + Online Softmax 归并 | 百万上下文训练 |

- **GQA + TP 陷阱**：当 `tp_size > num_kv_heads` 时，KV head 无法均匀分片，需要在部分 rank 间复制。
- **对应代码**：[09_tensor_parallel_megatron.py](../02_whiteboard/04_systems_serving/09_tensor_parallel_megatron.py) · [10_zero_and_pipeline_1f1b.py](../02_whiteboard/04_systems_serving/10_zero_and_pipeline_1f1b.py) · [11_context_parallel_ring_attention.py](../02_whiteboard/04_systems_serving/11_context_parallel_ring_attention.py) ｜ 默写题：`tp_megatron`
