import numpy as np


def calculate_perplexity(probabilities: list[float]) -> float:
    """
    Calculate the perplexity of a language model given token probabilities.
    PPL = exp(-(1 / N) * sum_{i=1}^N log(p_i))
    """
    if not probabilities:
        raise ValueError("probabilities must not be empty")
    log_sum = 0.0
    n = len(probabilities)

    for p in probabilities:
        if p <= 0 or p > 1:
            raise ValueError("each probability must be in (0, 1]")
        log_sum += np.log(p)

    return float(np.exp(-log_sum / n))


def calculate_perplexity_from_logits(logits, labels, ignore_index: int = -100) -> float:
    """LLM 面试标准版：logits [B, T, V] 与 labels [B, T] 做 next-token shift 后算 exp(CE)。"""
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    nll = F.cross_entropy(shift_logits, shift_labels, ignore_index=ignore_index, reduction="mean")
    return float(torch.exp(nll).item())
