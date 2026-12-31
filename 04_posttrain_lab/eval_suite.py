"""
Week 4 Evaluation Suite:
- Cross-stage benchmark table (Base -> SFT -> LoRA -> SimPO/DPO -> PPO -> GRPO/DAPO -> Distill)
- Leakage-free evaluation across all 3 curriculum levels (L1 / L2 / L3)
- Unbiased Pass@1 (greedy) & Pass@k (sampled) estimator: 1 - C(n-c, k) / C(n, k)
- Dual-mode (/think vs /no_think) accuracy & average token length comparison
- Exports JSONL metrics under logs/eval_table.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from data import TaskItem, build_curriculum_splits, extract_answer
from model import ModernLLM, load_checkpoint
from tokenizer_chat import ByteChatTokenizer
from utils import resolve_device, set_seed


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. (Codex) unbiased Pass@k estimator."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


@torch.no_grad()
def eval_checkpoint(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    eval_items: list[TaskItem],
    device: str,
    enable_thinking: bool = True,
    num_samples: int = 4,
    k: int = 4,
    max_new_tokens: int = 64,
) -> dict[str, float]:
    model.eval()
    greedy_ok = 0
    fmt_ok = 0
    total_len = 0
    pass_k_sum = 0.0
    lvl_ok: dict[int, int] = {1: 0, 2: 0, 3: 0}
    lvl_n: dict[int, int] = {1: 0, 2: 0, 3: 0}

    for it in eval_items:
        p_ids, _ = tok.encode_chat(
            [{"role": "user", "content": it.prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)

        g_seqs, g_mask, _ = model.generate_with_logprobs(
            p_t, max_new_tokens=max_new_tokens, eos_id=tok.eos_id, pad_id=tok.pad_id, greedy=True
        )
        g_text = tok.decode(g_seqs[0, len(p_ids) :].tolist())
        ok = extract_answer(g_text) == it.gold
        greedy_ok += int(ok)
        lvl_ok[it.level] = lvl_ok.get(it.level, 0) + int(ok)
        lvl_n[it.level] = lvl_n.get(it.level, 0) + 1
        if "<answer>" in g_text and "</answer>" in g_text:
            fmt_ok += 1
        total_len += int(g_mask[0, len(p_ids) :].sum().item())

        if num_samples > 1:
            s_seqs, _, _ = model.generate_with_logprobs(
                p_t.repeat(num_samples, 1),
                max_new_tokens=max_new_tokens,
                eos_id=tok.eos_id,
                pad_id=tok.pad_id,
                temperature=0.8,
            )
            c = sum(
                1
                for i in range(num_samples)
                if extract_answer(tok.decode(s_seqs[i, len(p_ids) :].tolist())) == it.gold
            )
            pass_k_sum += pass_at_k(num_samples, c, min(k, num_samples))
        else:
            pass_k_sum += float(ok)

    n = max(len(eval_items), 1)
    return {
        "pass@1": greedy_ok / n,
        f"pass@{k}": pass_k_sum / n,
        "format_rate": fmt_ok / n,
        "avg_tokens": total_len / n,
        "L1": lvl_ok[1] / max(lvl_n[1], 1),
        "L2": lvl_ok[2] / max(lvl_n[2], 1),
        "L3": lvl_ok[3] / max(lvl_n[3], 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Stage Post-Training Evaluation Suite")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["base", "sft", "sft_lora", "simpo", "dpo", "orpo", "ppo", "dapo", "grpo", "dr_grpo", "gspo", "cispo", "distill"],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_jsonl", default="logs/eval_table.jsonl")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    tok = ByteChatTokenizer()
    _, eval_by_lvl = build_curriculum_splits(n_per_level=200, eval_per_level=30, seed=args.seed)
    eval_items = eval_by_lvl[1] + eval_by_lvl[2] + eval_by_lvl[3]

    rows: list[dict] = []
    for stage in args.stages:
        path = Path(args.ckpt_dir) / f"{stage}.pt"
        if not path.exists():
            continue
        model, _ = load_checkpoint(path, device=device)
        think_res = eval_checkpoint(model, tok, eval_items, device, enable_thinking=True, num_samples=args.num_samples, k=args.num_samples)
        nothink_res = eval_checkpoint(model, tok, eval_items, device, enable_thinking=False, num_samples=1, k=1)
        row = {
            "stage": stage,
            "think_pass1": think_res["pass@1"],
            f"think_pass{args.num_samples}": think_res[f"pass@{args.num_samples}"],
            "L1": think_res["L1"],
            "L2": think_res["L2"],
            "L3": think_res["L3"],
            "think_fmt": think_res["format_rate"],
            "think_len": think_res["avg_tokens"],
            "nothink_pass1": nothink_res["pass@1"],
            "nothink_len": nothink_res["avg_tokens"],
        }
        rows.append(row)

    if not rows:
        print(f"No checkpoints found in {args.ckpt_dir}/. Run pipeline.py first.")
        return

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    k_col = f"Pass@{args.num_samples}"
    print(f"\n| Stage | Think Pass@1 | Think {k_col} | L1 | L2 | L3 | Format | AvgLen | NoThink Pass@1 | NoThink Len |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        print(
            f"| {r['stage']} | {r['think_pass1']:.1%} | {r[f'think_pass{args.num_samples}']:.1%} | "
            f"{r['L1']:.0%} | {r['L2']:.0%} | {r['L3']:.0%} | "
            f"{r['think_fmt']:.1%} | {r['think_len']:.1f} | {r['nothink_pass1']:.1%} | {r['nothink_len']:.1f} |"
        )
    print(f"\nSaved evaluation report -> {out_path}")


if __name__ == "__main__":
    main()
