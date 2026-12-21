# 01 · 模型架构与核心组件（八股速查卡）

> 对应白板代码：[02_whiteboard/01_primitives/](../02_whiteboard/01_primitives/) & [02_whiteboard/02_attention_arch/](../02_whiteboard/02_attention_arch/) ｜ 端到端实现：[model.py](../04_posttrain_lab/model.py)

---

## 1. 激活函数：SwiGLU
- **一句话定义**：用 SiLU 门控分支替换传统 FFN 单非线性投影，提升表达能力与训练收敛速度。
- **核心公式**：$\text{SwiGLU}(x) = (\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}) W_{\text{down}}$。
- **参数量对齐**：由于多了门控矩阵，隐藏维度通常取 $\frac{8}{3} D$（并对齐到 256/128 的倍数），使总参数量与传统 $4D$ 双层 FFN 持平。
- **高频追问**：为什么现代 LLM（Llama/Qwen/DeepSeek）都用 SwiGLU 而不是 ReLU/GELU？——门控机制实现逐元素动态筛选信息，梯度更平滑、相同 FLOPs 下困惑度更低。
- **对应代码**：[01_swiglu.py](../02_whiteboard/01_primitives/01_swiglu.py) ｜ 默写题：`swiglu`

## 2. 归一化：LayerNorm vs RMSNorm（Pre-Norm vs Post-Norm）
- **核心公式**：
  - LayerNorm：$\frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta$
  - RMSNorm：$\frac{x}{\sqrt{\frac{1}{D}\sum x_i^2 + \epsilon}} \cdot \gamma$（去掉减均值与 $\beta$）
- **张量形状**：`[B, T, D]` → 沿最后一维 `dim=-1` 归一化，保持 `[B, T, D]`。
- **为什么用 RMSNorm**：实验表明重缩放不变性是主要贡献，去掉均值中心化节省约 10%~15% 归一化开销，且数值更稳。
- **Pre-Norm vs Post-Norm**：Pre-Norm 保留无障碍残差主干，深层梯度流不爆炸不消失，但浅层表示方差略大（常配合 QK-Norm 稳定 Attention logits）。
- **对应代码**：[02_layernorm_and_rmsnorm.py](../02_whiteboard/01_primitives/02_layernorm_and_rmsnorm.py) ｜ 默写题：`rmsnorm`

## 3. 位置编码：Sin-Cos / RoPE / YaRN
- **核心思想**：RoPE 对 Q、K 每对维度旋转 $m\theta_i$，使内积 $q_m^\top k_n$ 仅依赖相对位置 $m - n$。
- **两种等价实现**：
  - Interleaved（奇偶配对）：`(x0, x1), (x2, x3)...`（原论文 / Llama 原始实现）
  - `rotate_half`（前后半维配对）：`x[:Dh/2], x[Dh/2:]`（HuggingFace Transformers 通用）
- **外推与长上下文**：NTK-aware 缩放基频（高频保持局部精度，低频拉长周期）→ YaRN 按波长分段插值 + 注意力温度缩放。
- **常见坑**：RoPE **只加在 Q、K 上，不加在 V 上**；Decode 阶段必须传入正确的 `position_ids` / `offset`。
- **对应代码**：[03_sin_cos_pe.py](../02_whiteboard/01_primitives/03_sin_cos_pe.py) · [04_rope_interleaved.py](../02_whiteboard/01_primitives/04_rope_interleaved.py) · [05_rope_rotate_half.py](../02_whiteboard/01_primitives/05_rope_rotate_half.py) ｜ 默写题：`rope`

## 4. 注意力演进：MHA → MQA → GQA → MLA
| 方法 | KV 头数 | 单 token KV Cache 显存（每层） | 核心权衡 |
|---|---|---|---|
| **MHA** | $H$ | $2 \cdot H \cdot D_h$ | 表达力最强，但 Decode 访存瓶颈严重 |
| **MQA** | $1$ | $2 \cdot D_h$ | KV 最小，极长文本/高并发可能掉点 |
| **GQA** | $H_{kv}$ ($H \% H_{kv}=0$) | $2 \cdot H_{kv} \cdot D_h$ | 表达与显存最佳折中（Llama3/Qwen 主流） |
| **MLA** | 低秩潜向量 $c_t^{KV}$ | $d_c + d_R$（远小于 GQA） | 推理时将 $W_{UK}, W_{UV}$ 矩阵吸收进 Q/O，只缓存潜向量 + 解耦 RoPE key |

- **MLA 解耦 RoPE 的原因**：如果对压缩后的 $c_t^{KV}$ 直接加 RoPE，矩阵 $W_{UK}$ 与旋转矩阵 $R_{m-n}$ 夹在中间无法提前吸收合并，因此必须单独留一小段 `d_R`（如 64 维）存带 RoPE 的 key。
- **对应代码**：[01_mha.py](../02_whiteboard/02_attention_arch/01_mha.py) · [02_mqa.py](../02_whiteboard/02_attention_arch/02_mqa.py) · [03_gqa.py](../02_whiteboard/02_attention_arch/03_gqa.py) · [04_mla.py](../02_whiteboard/02_attention_arch/04_mla.py) · [05_mla_rope_kvcache.py](../02_whiteboard/02_attention_arch/05_mla_rope_kvcache.py) ｜ 默写题：`gqa`, `mla`

## 5. 高效注意力：FlashAttention / SWA / Linear Attention
- **FlashAttention 核心**：不是减少 FLOPs，而是通过**分块 Tiling + Online Softmax**避免把 $O(T^2)$ 注意力矩阵写回 HBM，把显存降到 $O(T)$，显著降低访存（IO-aware）。
- **Online Softmax 关键递推**：新块最大值 $m_{\text{new}} = \max(m, m_{\text{blk}})$，缩放旧累积和 $l_{\text{new}} = l e^{m-m_{\text{new}}} + l_{\text{blk}} e^{m_{\text{blk}}-m_{\text{new}}}$，同步重缩放输出分子 $O$。
- **Sliding Window / Linear Attention**：SWA 把局部计算降到 $O(TW)$；Linear Attention 利用核函数 $\phi(Q)(\phi(K)^\top V)$ 将结合律转为 $O(TD^2)$。
- **对应代码**：[06_online_softmax_flash_attention.py](../02_whiteboard/02_attention_arch/06_online_softmax_flash_attention.py) · [07_sliding_window_attention.py](../02_whiteboard/02_attention_arch/07_sliding_window_attention.py) · [08_linear_attention.py](../02_whiteboard/02_attention_arch/08_linear_attention.py) ｜ 默写题：`flash_attn`

## 6. 混合专家（MoE）与负载均衡
- **核心机制**：Router 对 `[B*T, D]` 计算门控 logits，取 `topk` 专家并归一化权重，仅激活稀疏子集专家（总参大、激活参小）。
- **负载均衡**：
  - 辅助损失（Aux Loss）：$\mathcal{L}_{\text{aux}} = \alpha N \sum_{i=1}^N f_i \cdot P_i$（$f_i$ 为实际路由 token 占比，$P_i$ 为平均路由概率）。
  - DeepSeek-V3 无辅助损失均衡：引入可动态微调的 bias 项调节路由，避免 aux loss 干扰主语言模型梯度。
  - Shared Expert（共享专家）：捕获通用知识，减少路由专家间的参数冗余。
- **对应代码**：[09_sparse_moe_topk_router.py](../02_whiteboard/02_attention_arch/09_sparse_moe_topk_router.py) · [10_moe_load_balancing_loss.py](../02_whiteboard/02_attention_arch/10_moe_load_balancing_loss.py) · [13_deepseek_v3_model.py](../02_whiteboard/02_attention_arch/13_deepseek_v3_model.py) ｜ 默写题：`moe_router`

## 7. 完整模型骨架对照
- **Toy Transformer**：[toy_transformer/](../02_whiteboard/01_primitives/toy_transformer/)
- **GPT-2 (含 KV Cache)**：[11_gpt2.py](../02_whiteboard/02_attention_arch/11_gpt2.py) · [12_gpt2_with_kv_cache.py](../02_whiteboard/02_attention_arch/12_gpt2_with_kv_cache.py)
- **Llama 3**：[llama3/](../02_whiteboard/02_attention_arch/llama3/)
- **DeepSeek-V3**：[13_deepseek_v3_model.py](../02_whiteboard/02_attention_arch/13_deepseek_v3_model.py)
- **BERT 笔记**：[raw_notes/02_bert_notes.md](raw_notes/02_bert_notes.md)
