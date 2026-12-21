# 05 · RAG、Agent 工程与评测（八股速查卡）

> 对应白板代码：[02_whiteboard/05_rag_agent_eval/](../02_whiteboard/05_rag_agent_eval/) ｜ 多轮 Tool-Use RL：[stage_agent_rl.py](../04_posttrain_lab/stage_agent_rl.py)

---

## 1. RAG：分块、混合检索、融合与重排
- **分块策略**：固定滑动窗口（带 overlap 防语义截断）vs 递归语义分块（按段落/标题/句子优先级切分）。
- **检索评测指标**：
  - **Recall@K**：Top-K 命中的相关文档占比。
  - **MRR@K**：首个相关文档排名的倒数均值（关注“第一条是否对”）。
  - **NDCG@K**：考虑多级相关度与位置折损（关注整体排序质量）。
- **BM25 vs Dense + 混合融合**：
  - **BM25**（词频饱和 + 文档长度惩罚）：擅长专有名词、错误码、编号精确匹配。
  - **Dense Cosine**：擅长同义改写与语义泛化。
  - **RRF（Reciprocal Rank Fusion）**：$\text{score}(d) = \sum_i \frac{1}{k + \text{rank}_i(d)}$（无量纲，无需分数归一化，默认 $k=60$）。
  - **MMR（Maximal Marginal Relevance）**：$\lambda \cdot \text{Sim}(q, d) - (1-\lambda) \cdot \max_{s \in S} \text{Sim}(d, s)$，兼顾相关性与多样性、去冗余。
- **对应代码**：[01_chunking_and_retrieval_metrics.py](../02_whiteboard/05_rag_agent_eval/01_chunking_and_retrieval_metrics.py) · [02_hybrid_retrieval_bm25_rrf_mmr.py](../02_whiteboard/05_rag_agent_eval/02_hybrid_retrieval_bm25_rrf_mmr.py)

## 2. Agent：Tool Calling、记忆管理与 Agentic RL
- **ReAct 循环**：`Thought → Action (JSON Tool Call) → Observation → ... → Final Answer`。工程核心：严格 Schema 参数校验、超时/异常信息回填为 Observation 供模型自愈、最大步数熔断。
- **上下文记忆管理**：滑动窗口保留近期原文 + 超窗历史压缩为结构化摘要（关键事实/已完成步骤/约束），避免 context 膨胀稀释注意力。
- **Agentic RL 最关键实现细节**：
  - **Action Mask**：多轮轨迹中 `<tool_response>` / 环境返回的 Observation token **必须设 `mask=0`**，只对模型自主生成的 Thought / Tool Call / Answer token 算策略梯度，否则模型会把环境噪声当成自身策略去强化。
  - **信用分配**：用折扣回报或阶段验证奖励回传至多步决策。
- **对应代码**：[03_react_and_tool_calling.py](../02_whiteboard/05_rag_agent_eval/03_react_and_tool_calling.py) · [04_context_memory_and_agentic_rl.py](../02_whiteboard/05_rag_agent_eval/04_context_memory_and_agentic_rl.py) · [stage_agent_rl.py](../04_posttrain_lab/stage_agent_rl.py)

## 3. 模型评测指标
- **PPL（Perplexity）**：$\exp(\text{CE})$，衡量语言模型对参考语料的预测不确定性；只适合同词表模型间横向比较。
- **BLEU / ROUGE**：BLEU 偏重精确率 + 短句惩罚（BP），ROUGE 偏重召回率（LCS/N-gram 重叠）。
- **Pass@k 无偏估计**：$1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$（区分“会做但不稳”与“完全不会”，监控 RL 探索坍塌的关键指标）。
- **LLM-as-a-Judge 常见偏置**：位置偏置（swap 位置双向打分）、长度偏置（倾向更长回答）、自我偏置（优先选同系列模型输出）。
- **对应代码**：[eval/metrics/](../02_whiteboard/05_rag_agent_eval/eval/metrics/) · [eval/](../02_whiteboard/05_rag_agent_eval/eval/) · [eval_suite.py](../04_posttrain_lab/eval_suite.py)
