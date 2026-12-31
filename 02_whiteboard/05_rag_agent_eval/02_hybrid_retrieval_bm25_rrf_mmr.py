"""
RAG 核心检索与重排算法面试裸代码：BM25 + Dense Cosine + RRF + MMR

覆盖高频考点：
1. Okapi BM25: IDF 平滑 + TF 饱和项 (k1) + 文档长度归一化 (b)
2. Dense Cosine 检索: L2 归一化后点积等价余弦相似度
3. RRF (Reciprocal Rank Fusion): score(d) = sum_r 1 / (k + rank_r(d))，无需对齐不同检索器分数尺度
4. MMR (Maximal Marginal Relevance): 兼顾相关性与去重多样性
   argmax [λ * Sim(q, d_i) - (1 - λ) * max_{d_j in S} Sim(d_i, d_j)]
"""

import math
from collections import Counter
import torch
import torch.nn.functional as F


class BM25Retriever:
    """从零实现 Okapi BM25 稀疏检索。"""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.N = len(corpus_tokens)
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, self.N)
        self.tf = [Counter(doc) for doc in corpus_tokens]

        df = Counter()
        for tf_doc in self.tf:
            for term in tf_doc:
                df[term] += 1
        # Lucene/BM25+ 常见非负 IDF 写法
        self.idf = {
            term: math.log(1.0 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = []
        for idx, tf_doc in enumerate(self.tf):
            dl = self.doc_lens[idx]
            norm_len = 1.0 - self.b + self.b * (dl / max(1e-8, self.avgdl))
            s = 0.0
            for q in query_tokens:
                if q not in tf_doc:
                    continue
                f = tf_doc[q]
                s += self.idf[q] * (f * (self.k1 + 1.0)) / (f + self.k1 * norm_len)
            scores.append(s)
        return scores

    def search(self, query_tokens: list[str], top_k: int = 3) -> list[int]:
        scores = self.score(query_tokens)
        return sorted(range(self.N), key=lambda i: scores[i], reverse=True)[:top_k]


def dense_cosine_search(
    query_vec: torch.Tensor, doc_vecs: torch.Tensor, top_k: int = 3
) -> list[int]:
    """向量余弦相似度检索: query_vec [D], doc_vecs [N, D]。"""
    q_norm = F.normalize(query_vec.unsqueeze(0), p=2, dim=-1)
    d_norm = F.normalize(doc_vecs, p=2, dim=-1)
    sims = (q_norm @ d_norm.t()).squeeze(0)
    return torch.topk(sims, k=min(top_k, doc_vecs.size(0))).indices.tolist()


def reciprocal_rank_fusion(ranked_lists: list[list[int]], k: int = 60, top_n: int | None = None) -> list[int]:
    """RRF 倒数排序融合：对多路召回结果按 1 / (k + rank) 累加，rank 从 1 开始。"""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    merged = sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)
    return merged[:top_n] if top_n is not None else merged


def mmr_rerank(
    query_vec: torch.Tensor,
    doc_vecs: torch.Tensor,
    candidate_ids: list[int],
    top_k: int,
    lambda_mult: float = 0.7,
) -> list[int]:
    """MMR 最大边际相关性重排：在相关度与已选集合冗余度之间折中。"""
    assert 0.0 <= lambda_mult <= 1.0
    if not candidate_ids or top_k <= 0:
        return []
    q_norm = F.normalize(query_vec.unsqueeze(0), p=2, dim=-1)
    c_vecs = F.normalize(doc_vecs[candidate_ids], p=2, dim=-1)
    q_sims = (q_norm @ c_vecs.t()).squeeze(0)  # [M]
    doc_sims = c_vecs @ c_vecs.t()             # [M, M]

    selected_local = []
    remaining = list(range(len(candidate_ids)))
    while remaining and len(selected_local) < top_k:
        best_idx, best_score = None, float("-inf")
        for idx in remaining:
            rel = float(q_sims[idx].item())
            if not selected_local:
                score = rel  # 首篇固定按最大相关性选取（避免 lambda=0 时全 0 退化）
            else:
                red = max(float(doc_sims[idx, s].item()) for s in selected_local)
                score = lambda_mult * rel - (1.0 - lambda_mult) * red
            if score > best_score:
                best_score = score
                best_idx = idx
        selected_local.append(best_idx)
        remaining.remove(best_idx)
    return [candidate_ids[i] for i in selected_local]


if __name__ == "__main__":
    corpus = [
        ["llm", "kv", "cache", "paged", "attention"],
        ["bm25", "sparse", "retrieval", "rag"],
        ["llm", "rag", "hybrid", "retrieval", "rrf"],
        ["agent", "react", "tool", "calling"],
    ]
    bm25 = BM25Retriever(corpus)
    sparse_rank = bm25.search(["rag", "retrieval"], top_k=3)
    assert sparse_rank[0] in (1, 2)

    doc_vecs = torch.tensor([
        [0.1, 0.9, 0.0],
        [0.8, 0.2, 0.0],
        [0.81, 0.19, 0.0],  # 与 doc 1 高度相似（模拟重复片段）
        [0.0, 0.0, 1.0],
    ])
    q_vec = torch.tensor([0.8, 0.2, 0.0])
    dense_rank = dense_cosine_search(q_vec, doc_vecs, top_k=3)
    fused = reciprocal_rank_fusion([sparse_rank, dense_rank], k=60, top_n=3)
    assert len(fused) == 3

    # 验证 MMR 在存在高度相似候选 (1 和 2) 时，优先补充非冗余文档 3
    reranked = mmr_rerank(q_vec, doc_vecs, candidate_ids=[1, 2, 3], top_k=2, lambda_mult=0.3)
    assert reranked == [1, 3]
    print("all RAG hybrid retrieval checks passed")
