"""
RAG 文本分块 (Chunking) 与检索评估指标 (Recall@K / MRR / NDCG@K) 面试裸代码

覆盖高频考点：
1. 滑动窗口分块 + 递归语义分块（优先按段落/换行/句号切分，控制 chunk_size 与 overlap）
2. 检索指标：
   - Recall@K = |pred[:K] ∩ gold| / |gold|
   - MRR@K (Mean Reciprocal Rank) = 1 / first_relevant_rank
   - NDCG@K = DCG@K / IDCG@K，其中 DCG@K = sum_{i=1}^K rel_i / log2(i + 1)（线性增益；sklearn/TREC 也常用 2^rel_i - 1）
"""

import math


def sliding_window_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    """按固定字符窗口与重叠步长切分文本。"""
    assert chunk_size > overlap >= 0
    if not text:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def recursive_text_split(
    text: str,
    chunk_size: int,
    overlap: int = 0,
    separators: tuple[str, ...] = ("\n\n", "\n", "。", ". ", " "),
) -> list[str]:
    """递归分隔符分块：优先保留语义边界，仅在片段超长时降级到更细分隔符。"""
    assert chunk_size > overlap >= 0
    if len(text) <= chunk_size:
        return [text] if text else []

    sep = next((s for s in separators if s in text), "")
    if not sep:
        return sliding_window_chunk(text, chunk_size, overlap)

    pieces = [p for p in text.split(sep) if p]
    chunks, current = [], ""
    for piece in pieces:
        candidate = piece if not current else f"{current}{sep}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size:
                next_seps = separators[separators.index(sep) + 1:]
                chunks.extend(recursive_text_split(piece, chunk_size, overlap, next_seps))
                current = ""
            else:
                # 若允许 overlap，可保留上一块尾部字符作为新块前缀
                tail = current[-overlap:] if overlap > 0 and current else ""
                current = f"{tail}{sep}{piece}" if tail and len(f"{tail}{sep}{piece}") <= chunk_size else piece
    if current:
        chunks.append(current)
    return chunks


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def mrr_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[int], relevance_scores: dict[int, float], k: int) -> float:
    """计算 NDCG@K，支持二值或分级相关性分数（对 retrieved[:k] 去重防止重复 ID 使 NDCG > 1）。"""
    seen = set()
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        dcg += relevance_scores.get(doc_id, 0.0) / math.log2(rank + 1)
    ideal_rels = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0


if __name__ == "__main__":
    doc = "第一段介绍注意力机制。\n\n第二段介绍 KV Cache 分页管理与前缀缓存复用。\n\n第三段介绍强化学习。"
    chunks = recursive_text_split(doc, chunk_size=22, overlap=4)
    assert all(len(c) <= 22 for c in chunks) and len(chunks) >= 3

    retrieved = [5, 2, 8, 1]
    relevant = {2, 1}
    assert abs(recall_at_k(retrieved, relevant, k=2) - 0.5) < 1e-6
    assert abs(mrr_at_k(retrieved, relevant, k=4) - 0.5) < 1e-6
    assert abs(ndcg_at_k([1, 2], {1: 3.0, 2: 1.0}, k=2) - 1.0) < 1e-6
    print("all RAG chunking and evaluation checks passed")
