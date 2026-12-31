from collections import Counter

def rouge_1_score(reference: str, candidate: str) -> dict:
    """
    Compute ROUGE-1 score between reference and candidate texts.
    
    Returns a dictionary with precision, recall, and f1.
    """
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()

    ref_counter = Counter(ref_tokens)
    cand_counter = Counter(cand_tokens)

    # Count overlapping unigrams
    overlap = sum(min(ref_counter[w], cand_counter[w]) for w in cand_counter)

    precision = overlap / len(cand_tokens) if cand_tokens else 0.0
    recall = overlap / len(ref_tokens) if ref_tokens else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_l_score(reference: str, candidate: str) -> dict:
    """基于最长公共子序列 (LCS) 二维 DP 的 ROUGE-L 实现，返回 precision / recall / f1。"""
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()
    m, n = len(ref_tokens), len(cand_tokens)
    if m == 0 or n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == cand_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[m][n]
    precision = lcs / n
    recall = lcs / m
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}