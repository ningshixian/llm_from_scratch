"""
Data Utilities for Weeks 1-4:
- 3-Level Curriculum Arithmetic with Genuine Step-by-Step CoT Decomposition
- Canonical Leakage-Free Train / Eval Splits across all stages
- Diverse Preference Pair Builder (wrong trace + wrong answer + format negatives)
- Sequence Packing (flat concatenation & 4D block-diagonal mask + position reset)
- JSONL Dataset Loader & Anti-Hacking RLVR Verifier
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from tokenizer_chat import ByteChatTokenizer


@dataclass
class TaskItem:
    prompt: str
    gold: int
    think_trace: str
    level: int = 1


def _decompose_two_digit_add(a: int, b: int) -> str:
    t1, o1 = divmod(a, 10)
    t2, o2 = divmod(b, 10)
    tens = (t1 + t2) * 10
    ones = o1 + o2
    return f"{t1 * 10}+{t2 * 10}={tens}; {o1}+{o2}={ones}; {tens}+{ones}={a + b}"


def _decompose_two_digit_sub(hi: int, lo: int) -> str:
    t1, o1 = divmod(hi, 10)
    t2, o2 = divmod(lo, 10)
    if o1 >= o2:
        tens = (t1 - t2) * 10
        ones = o1 - o2
        return f"{t1 * 10}-{t2 * 10}={tens}; {o1}-{o2}={ones}; {tens}+{ones}={hi - lo}"
    mid = hi - t2 * 10
    return f"{hi}-{t2 * 10}={mid}; {mid}-{o2}={hi - lo}"


def build_curriculum_dataset(n_per_level: int = 200, seed: int = 42) -> dict[int, list[TaskItem]]:
    """
    3-level reasoning curriculum:
    - Level 1: 1-digit add/sub (warm-up; unique space has 126 prompts, sampled without replacement first)
    - Level 2: 2-digit add/sub with place-value CoT decomposition
    - Level 3: 2-step arithmetic (a + b - c)
    """
    rng = random.Random(seed)
    levels: dict[int, list[TaskItem]] = {1: [], 2: [], 3: []}

    # Level 1 full unique pool (9*9 adds + 45 subs = 126 distinct prompts) to avoid train/eval leakage
    l1_pool: list[TaskItem] = []
    for a in range(1, 10):
        for b in range(1, 10):
            l1_pool.append(TaskItem(f"Compute: {a} + {b}", a + b, f"{a} + {b} = {a + b}", level=1))
            if a >= b:
                l1_pool.append(TaskItem(f"Compute: {a} - {b}", a - b, f"{a} - {b} = {a - b}", level=1))
    rng.shuffle(l1_pool)
    levels[1] = l1_pool[:n_per_level]

    seen_l2: set[str] = set()
    while len(levels[2]) < n_per_level:
        a2, b2 = rng.randint(10, 99), rng.randint(10, 99)
        if rng.random() < 0.5:
            it = TaskItem(f"Compute: {a2} + {b2}", a2 + b2, _decompose_two_digit_add(a2, b2), level=2)
        else:
            hi2, lo2 = max(a2, b2), min(a2, b2)
            it = TaskItem(f"Compute: {hi2} - {lo2}", hi2 - lo2, _decompose_two_digit_sub(hi2, lo2), level=2)
        if it.prompt not in seen_l2:
            seen_l2.add(it.prompt)
            levels[2].append(it)

    seen_l3: set[str] = set()
    while len(levels[3]) < n_per_level:
        x, y, z = rng.randint(10, 49), rng.randint(10, 49), rng.randint(1, 20)
        mid = x + y
        ans = mid - z
        trace = f"{x} + {y} = {mid}; {mid} - {z} = {ans}"
        it = TaskItem(f"Compute: {x} + {y} - {z}", ans, trace, level=3)
        if it.prompt not in seen_l3:
            seen_l3.add(it.prompt)
            levels[3].append(it)

    return levels


def build_curriculum_splits(
    n_per_level: int = 200,
    eval_per_level: int = 30,
    seed: int = 42,
) -> tuple[dict[int, list[TaskItem]], dict[int, list[TaskItem]]]:
    """
    Canonical leakage-free train/eval split across all 3 difficulty levels.
    Every stage (Pretrain, SFT, Preference, RM/PPO, Distill, Agent RL, Eval) shares this split.
    """
    assert eval_per_level > 0
    levels = build_curriculum_dataset(n_per_level=n_per_level, seed=seed)
    train_by_level: dict[int, list[TaskItem]] = {}
    eval_by_level: dict[int, list[TaskItem]] = {}
    for lvl, items in levels.items():
        assert eval_per_level < len(items), f"eval_per_level={eval_per_level} >= unique pool {len(items)} for L{lvl}"
        cut = len(items) - eval_per_level
        train_by_level[lvl] = items[:cut]
        eval_by_level[lvl] = items[cut:]
    return train_by_level, eval_by_level


def load_jsonl_tasks(path: str | Path) -> list[TaskItem]:
    """Load custom JSONL rows with keys {'prompt', 'gold', optional 'think_trace', optional 'level'}."""
    items: list[TaskItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            items.append(TaskItem(
                prompt=row["prompt"],
                gold=int(row["gold"]),
                think_trace=row.get("think_trace", str(row["gold"])),
                level=int(row.get("level", 2)),
            ))
    return items


def pack_sft_examples(
    examples: list[tuple[list[int], list[int]]],
    context_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Concatenate variable-length SFT examples and slice into dense (N, context_length) blocks.
    Note: Prefer pack_sft_with_positions() + build_packing_mask() to avoid cross-document attention leakage.
    """
    flat_ids: list[int] = []
    flat_mask: list[int] = []
    for ids, mask in examples:
        flat_ids.extend(ids)
        flat_mask.extend(mask)

    n_rows = len(flat_ids) // context_length
    if n_rows == 0:
        raise ValueError(f"Total tokens ({len(flat_ids)}) < context_length ({context_length}); cannot pack.")
    used = n_rows * context_length
    tok_tensor = torch.tensor(flat_ids[:used], dtype=torch.long).view(n_rows, context_length)
    mask_tensor = torch.tensor(flat_mask[:used], dtype=torch.float32).view(n_rows, context_length)
    return tok_tensor, mask_tensor


def pack_sft_with_positions(
    examples: list[tuple[list[int], list[int]]],
    context_length: int,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack SFT conversations into (N, context_length) blocks with per-doc position_ids and doc_ids."""
    rows_x, rows_m, rows_p, rows_d = [], [], [], []
    cur_x: list[int] = []
    cur_m: list[int] = []
    cur_p: list[int] = []
    cur_d: list[int] = []
    doc_idx = 0

    def flush() -> None:
        pad_len = context_length - len(cur_x)
        rows_x.append(cur_x + [pad_id] * pad_len)
        rows_m.append(cur_m + [0] * pad_len)
        rows_p.append(cur_p + [0] * pad_len)
        rows_d.append(cur_d + [0] * pad_len)

    for ids, mask in examples:
        ids, mask = ids[:context_length], mask[:context_length]
        if cur_x and len(cur_x) + len(ids) > context_length:
            flush()
            cur_x, cur_m, cur_p, cur_d = [], [], [], []
            doc_idx = 0
        doc_idx += 1
        cur_x.extend(ids)
        cur_m.extend(mask)
        cur_p.extend(range(len(ids)))
        cur_d.extend([doc_idx] * len(ids))

    if cur_x:
        flush()
    return (
        torch.tensor(rows_x, dtype=torch.long),
        torch.tensor(rows_m, dtype=torch.float32),
        torch.tensor(rows_p, dtype=torch.long),
        torch.tensor(rows_d, dtype=torch.long),
    )


def build_packing_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """4D block-diagonal causal mask (B, 1, L, L); pad rows attend only to self to prevent NaN."""
    L = doc_ids.size(1)
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    valid_q = (doc_ids > 0)[:, :, None]
    valid_k = (doc_ids > 0)[:, None, :]
    causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=doc_ids.device))[None, :, :]
    diag = torch.eye(L, dtype=torch.bool, device=doc_ids.device)[None, :, :]
    return ((same_doc & valid_q & valid_k & causal) | ((~valid_q) & diag)).unsqueeze(1)


def build_sft_examples(
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    dual_mode: bool = True,
) -> list[tuple[list[int], list[int]]]:
    examples: list[tuple[list[int], list[int]]] = []
    for idx, it in enumerate(items):
        if not dual_mode or idx % 2 == 0:
            content = f"<think>{it.think_trace}</think><answer>{it.gold}</answer>"
        else:
            content = f"<think></think><answer>{it.gold}</answer>"
        ids, mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": content},
        ])
        examples.append((ids, mask))
    return examples


def build_preference_pairs(
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    seed: int = 42,
    include_format_negatives: bool = False,
) -> list[tuple[list[int], list[int], list[int], list[int]]]:
    """
    Build (chosen_ids, chosen_mask, rejected_ids, rejected_mask) preference pairs.
    Mixes three realistic failure modes so preference optimization/RM does not overfit to 1-token diffs:
    1) Perturbed final answer (sharp outcome boundary)
    2) Wrong intermediate arithmetic trace + wrong answer (reasoning faithfulness)
    3) Optional malformed / missing tag structure (for RM robustness against reward hacking)
    """
    rng = random.Random(seed)
    pairs: list[tuple[list[int], list[int], list[int], list[int]]] = []
    for idx, it in enumerate(items):
        delta = rng.choice([-10, -2, -1, 1, 2, 10])
        wrong = it.gold + delta
        c_content = f"<think>{it.think_trace}</think><answer>{it.gold}</answer>"

        mode = idx % (3 if include_format_negatives else 2)
        if mode == 0:
            r_content = f"<think>{it.think_trace}</think><answer>{wrong}</answer>"
        elif mode == 1:
            wrong_trace = it.think_trace.replace(f"={it.gold}", f"={wrong}").replace(f"= {it.gold}", f"= {wrong}")
            if wrong_trace == it.think_trace:
                wrong_trace = f"{it.think_trace}; adjust = {wrong}"
            r_content = f"<think>{wrong_trace}</think><answer>{wrong}</answer>"
        else:
            r_content = f"<think>{it.think_trace}</think>{wrong}"

        c_ids, c_mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": c_content},
        ])
        r_ids, r_mask = tok.encode_chat([
            {"role": "user", "content": it.prompt},
            {"role": "assistant", "content": r_content},
        ])
        pairs.append((c_ids, c_mask, r_ids, r_mask))
    return pairs


_ANSWER_RE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>")


def extract_answer(text: str) -> int | None:
    matches = _ANSWER_RE.findall(text)
    if len(matches) != 1:
        return None
    try:
        return int(matches[0])
    except ValueError:
        return None


def verify_details(text: str, gold: int) -> dict[str, float]:
    """Decomposed RLVR reward into correctness and bounded format compliance."""
    pred = extract_answer(text)
    correct = 1.0 if (pred is not None and pred == gold) else 0.0
    fmt = 0.0
    has_single_ans = text.count("<answer>") == 1 and text.count("</answer>") == 1
    has_single_think_end = text.count("</think>") == 1
    if has_single_ans:
        ans_pos = text.find("<answer>")
        think_end_pos = text.find("</think>")
        if think_end_pos == -1 or think_end_pos < ans_pos:
            fmt += 0.2
    if has_single_think_end:
        fmt += 0.1
    return {"correct": correct, "format": fmt, "total": min(correct + fmt, 1.3)}


def verify_reward(text: str, gold: int) -> float:
    """Correctness-dominant RLVR reward + small bounded format bonus."""
    return verify_details(text, gold)["total"]
