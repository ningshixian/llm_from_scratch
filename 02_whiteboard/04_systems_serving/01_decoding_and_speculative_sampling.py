"""
LLM 推理解码面试手写题 · 裸代码速查（不含 KV Cache）

覆盖：greedy、temperature、top-k、top-p、重复惩罚、批量 EOS、beam search、
speculative decoding。

约定：B=batch size，T=序列长度，V=词表大小；logits 形状为 (B, V)。
"""

import torch
import torch.nn.functional as F


# 1. Greedy decoding：每步选择概率最大的 token
def apply_greedy(logits):
    return logits.argmax(dim=-1, keepdim=True)  # (B, V) -> (B, 1)


# 2. Temperature sampling：p_i = softmax(logit_i / temperature)
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """在概率归一化前缩放词表分数。"""
    assert temperature > 0
    scaled_logits = logits / temperature
    return scaled_logits

# 3. Top-k：只保留 logit 最大的 k 个 token，再归一化采样
def apply_top_k(logits, k, temperature=1.0):
    assert temperature > 0 and 1 <= k <= logits.size(-1)
    logits = logits / temperature
    kth_values = logits.topk(k, dim=-1).values[..., -1:]  # (B, 1)
    filtered_logits = torch.where(logits < kth_values, torch.full_like(logits, float("-inf")), logits)
    return filtered_logits


# 4. Top-p / nucleus：保留累计概率刚好覆盖 p 的最小 token 集合
def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """保留累计概率首次达到阈值的最小候选集合。"""
    assert 0 < top_p <= 1
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove_mask = cumulative_probs > top_p
    shifted_mask = remove_mask[..., :-1].clone()  # 右移：保留首个使累计概率超过 p 的 token
    remove_mask[..., 1:] = shifted_mask
    remove_mask[..., 0] = False
    sorted_logits[remove_mask] = float("-inf")
    restored_logits = torch.zeros_like(logits).scatter_(-1, sorted_indices, sorted_logits)
    return restored_logits


# 5. Repetition penalty（Hugging Face 常见规则）：正数除 penalty，负数乘 penalty
def apply_repetition_penalty(logits, input_ids, penalty=1.0):
    assert penalty > 0
    logits = logits.clone()
    seen_logits = logits.gather(1, input_ids)   # (B, T)，同一 token 重复出现不影响正确性
    seen_logits = torch.where(seen_logits < 0, seen_logits * penalty,
                              seen_logits / penalty)
    return logits.scatter(1, input_ids, seen_logits)


# 6. 无 KV Cache 的批量生成：已结束样本持续填 pad，直到全部 EOS
@torch.no_grad()
def generate(model, input_ids, max_new_tokens, eos_id, pad_id, sample_fn=apply_greedy):
    finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
    for _ in range(max_new_tokens):
        logits = model(input_ids)[:, -1, :]      # (B, T, V) -> (B, V)
        next_token = sample_fn(logits).squeeze(-1)
        next_token = torch.where(finished, pad_id, next_token)
        input_ids = torch.cat([input_ids, next_token[:, None]], dim=1)
        finished |= next_token.eq(eos_id)
        if finished.all():
            break
    return input_ids


# 7. Beam search（单样本裸版）：累计 log 概率；长度惩罚只用于最终排序
@torch.no_grad()
def beam_search(model, input_ids, beam_size, max_new_tokens, eos_id, length_penalty=1.0):
    assert input_ids.shape[0] == 1 and beam_size >= 1
    beams = [(input_ids, 0.0, False)]  # (tokens[1,T], sum_log_prob, finished)

    for _ in range(max_new_tokens):
        candidates = []
        for tokens, score, finished in beams:
            if finished:
                candidates.append((tokens, score, True))
                continue
            log_probs = F.log_softmax(model(tokens)[:, -1, :], dim=-1)
            values, indices = log_probs.topk(beam_size, dim=-1)
            for log_p, token_id in zip(values[0], indices[0]):
                new_tokens = torch.cat([tokens, token_id.view(1, 1)], dim=1)
                # Beam Search 目标是找到联合概率最大的一条路径, 可以取log转化为求和
                candidates.append((new_tokens, score + log_p.item(), token_id.item() == eos_id))

        # 搜索过程中按未归一化累计分数剪枝；避免长度惩罚破坏可加性
        beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]
        # 如果所有beam都已完成，则停止生成
        if all(finished for _, _, finished in beams):
            break

    def normalized_score(beam):
        tokens, score, _ = beam
        generated_len = max(tokens.size(1) - input_ids.size(1), 1)
        return score / (generated_len ** length_penalty)

    return max(beams, key=normalized_score)[0]


# 8. Speculative decoding（greedy 裸版）
# draft 连续提议 gamma 个 token；target 一次验证，接受最长相同前缀，分歧处用 target。
@torch.no_grad()
def speculative_greedy(target, draft, input_ids, max_new_tokens, gamma=4):
    assert input_ids.shape[0] == 1 and gamma >= 1  # batch 内接受长度不同，裸版仅写 B=1
    generated = 0
    while generated < max_new_tokens:
        prefix_len = input_ids.size(1)
        proposal = input_ids
        steps = min(gamma, max_new_tokens - generated)

        for _ in range(steps):
            draft_token = draft(proposal)[:, -1, :].argmax(-1, keepdim=True)
            proposal = torch.cat([proposal, draft_token], dim=1)

        # target 对 proposal 中每个草稿 token 及末尾 bonus 位做并行验证。
        target_all = target(proposal)[:, prefix_len - 1:, :].argmax(-1)  # [1, steps + 1]
        target_pred = target_all[:, :steps]
        draft_tokens = proposal[:, prefix_len:]
        mismatch = target_pred.ne(draft_tokens)
        accepted = steps if not mismatch.any() else mismatch[0].nonzero()[0].item()

        if accepted:
            input_ids = torch.cat([input_ids, draft_tokens[:, :accepted]], dim=1)
            generated += accepted
        if generated < max_new_tokens:
            # 未全接受取修正 token；全接受取 bonus token（与概率版 K+1 机制一致）
            next_tok = target_all[:, accepted:accepted + 1]
            input_ids = torch.cat([input_ids, next_tok], dim=1)
            generated += 1

    return input_ids


# 9. 概率版 Speculative Decoding（Leviathan et al. 无损拒绝采样）
# 接受概率 alpha = min(1, p(x)/q(x))；首次拒绝时从 norm(max(0, p - q)) 重采样修正，全接受时从 bonus 位采样。
def speculative_sampling_step(
    draft_probs: torch.Tensor,   # [K, V]
    target_probs: torch.Tensor,  # [K + 1, V]
    draft_tokens: list[int],     # 长度为 K
    generator=None,
) -> tuple[list[int], int]:
    K = len(draft_tokens)
    assert draft_probs.shape[0] == K and target_probs.shape[0] == K + 1
    accepted = []
    for i, tok in enumerate(draft_tokens):
        p = target_probs[i, tok]
        q = draft_probs[i, tok]
        alpha = torch.tensor(1.0) if q == 0 else torch.minimum(torch.tensor(1.0), p / q)
        if torch.rand((), generator=generator).item() < alpha.item():
            accepted.append(int(tok))
        else:
            residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
            residual = residual / residual.sum()
            correction = int(torch.multinomial(residual, 1, generator=generator).item())
            return accepted + [correction], len(accepted)
    bonus = int(torch.multinomial(target_probs[K], 1, generator=generator).item())
    return accepted + [bonus], K


if __name__ == "__main__":
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 4.0, 2.0, -1.0]])
    assert apply_greedy(logits).item() == 1
    assert apply_top_k(logits, k=1).argmax(dim=-1).item() == 1
    assert apply_top_p(logits, top_p=0.1).argmax(dim=-1).item() == 1

    penalized = apply_repetition_penalty(
        torch.tensor([[2.0, -2.0, 1.0]]), torch.tensor([[0, 1]]), penalty=2.0
    )
    assert torch.equal(penalized, torch.tensor([[1.0, -4.0, 1.0]]))

    class NextTokenModel:
        def __init__(self, vocab_size=6):
            self.vocab_size = vocab_size

        def __call__(self, ids):
            B, T = ids.shape
            out = torch.full((B, T, self.vocab_size), -100.0, device=ids.device)
            out.scatter_(2, ((ids + 1) % self.vocab_size).unsqueeze(-1), 100.0)
            return out

    model = NextTokenModel()
    prompt = torch.tensor([[0]])
    assert generate(model, prompt, 5, eos_id=3, pad_id=5).tolist() == [[0, 1, 2, 3]]
    assert beam_search(model, prompt, 2, 3, eos_id=3).tolist() == [[0, 1, 2, 3]]
    assert speculative_greedy(model, model, prompt, 5, gamma=3).tolist() == [[0, 1, 2, 3, 4, 5]]

    # 概率版投机采样：第 1 位拒绝并从残差采样，全接受追加 bonus
    d_probs = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    t_probs = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    toks, n_acc = speculative_sampling_step(d_probs, t_probs, [0, 1])
    assert toks == [0, 2] and n_acc == 1
    print("all decoding checks passed")
