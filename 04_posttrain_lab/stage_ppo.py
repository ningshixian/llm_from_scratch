"""
Week 1/2 Stage: Bradley-Terry Reward Model + Classic RLHF PPO (GAE + Batch Whitening + Clipped Policy/Value Loss).
Supports both --reward_source rm (trained RewardModel) and --reward_source verifier (RLVR).
"""

from __future__ import annotations

import argparse
import copy
import random

import torch

from data import TaskItem, build_curriculum_splits, build_preference_pairs, verify_details
from losses import (
    bradley_terry_loss,
    compute_gae,
    compute_token_logprobs_and_entropy,
    k3_kl,
    logits_to_logprobs_and_entropy,
    ppo_losses,
    whiten,
)
from model import (
    ActorCritic,
    ModernLLM,
    ModernLLMConfig,
    RewardModel,
    build_left_pad_causal_mask,
    load_checkpoint,
    save_checkpoint,
)
from pipeline import evaluate
from tokenizer_chat import ByteChatTokenizer
from utils import pad_sequences, resolve_device, set_seed


def train_reward_model(
    sft_model: ModernLLM,
    tok: ByteChatTokenizer,
    train_items: list[TaskItem],
    eval_items: list[TaskItem],
    device: str,
    steps: int = 90,
    batch_size: int = 12,
    lr: float = 2e-4,
    seed: int = 42,
) -> RewardModel:
    print(f"\n[Reward Model] Bradley-Terry pairwise training | steps={steps}")
    rm = RewardModel(copy.deepcopy(sft_model)).to(device)
    train_pairs = build_preference_pairs(tok, train_items, seed=seed, include_format_negatives=True)
    eval_pairs = build_preference_pairs(tok, eval_items, seed=seed + 1, include_format_negatives=True)
    max_len = min(sft_model.cfg.context_length, max(max(len(p[0]), len(p[2])) for p in train_pairs))
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.01)

    def _strip_trailing_nl(ids: list[int]) -> list[int]:
        nl_id = tok.encode("\n")[0]
        return ids[:-1] if len(ids) > 1 and ids[-1] == nl_id else ids

    rm.train()
    for step in range(1, steps + 1):
        batch = random.choices(train_pairs, k=batch_size)
        # 去掉 encode_chat 末尾 '\n'，使 RM 打分位置与 PPO rollout 的 '<|im_end|>' 严格对齐
        cx, _, clens = pad_sequences([_strip_trailing_nl(b[0]) for b in batch], pad_id=tok.pad_id, device=device, max_len=max_len)
        rx, _, rlens = pad_sequences([_strip_trailing_nl(b[2]) for b in batch], pad_id=tok.pad_id, device=device, max_len=max_len)
        rc = rm(cx, clens)
        rr = rm(rx, rlens)
        loss = bradley_terry_loss(rc, rr)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()

        if step % 30 == 0 or step == steps:
            train_acc = (rc > rr).float().mean().item()
            with torch.no_grad():
                rm.eval()
                ecx, _, ecl = pad_sequences([_strip_trailing_nl(b[0]) for b in eval_pairs], pad_id=tok.pad_id, device=device, max_len=max_len)
                erx, _, erl = pad_sequences([_strip_trailing_nl(b[2]) for b in eval_pairs], pad_id=tok.pad_id, device=device, max_len=max_len)
                val_acc = (rm(ecx, ecl) > rm(erx, erl)).float().mean().item()
                rm.train()
            print(f"  step {step:3d}/{steps} | bt_loss={loss.item():.4f} | train_acc={train_acc:.2f} | val_acc={val_acc:.2f}")
    return rm


def run_ppo(
    sft_model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    reward_source: str = "rm",
    rm: RewardModel | None = None,
    iterations: int = 30,
    batch_prompts: int = 8,
    ppo_epochs: int = 2,
    max_new_tokens: int = 56,
    rollout_temp: float = 0.9,
    kl_coef: float = 0.04,
    lr: float = 4e-5,
) -> ModernLLM:
    print(f"\n[PPO] reward_source={reward_source} | iters={iterations}, B={batch_prompts}, ppo_epochs={ppo_epochs}")
    if rm is not None:
        rm.eval()
    ref_model = copy.deepcopy(sft_model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ac = ActorCritic(copy.deepcopy(sft_model)).to(device)
    opt = torch.optim.AdamW(ac.parameters(), lr=lr, weight_decay=0.0)

    for it in range(1, iterations + 1):
        batch_items = random.choices(items, k=batch_prompts)
        prompt_seqs = [
            tok.encode_chat([{"role": "user", "content": item.prompt}], add_generation_prompt=True)[0]
            for item in batch_items
        ]
        # Left-pad prompts so the entire batch rolls out in a single vectorized pass
        p_t, p_mask, p_lens = pad_sequences(prompt_seqs, pad_id=tok.pad_id, device=device, left_pad=True)
        P_pad = p_t.size(1)

        with torch.no_grad():
            seqs, full_mask, _ = ac.backbone.generate_with_logprobs(
                p_t, max_new_tokens=max_new_tokens, eos_id=tok.eos_id, pad_id=tok.pad_id,
                temperature=rollout_temp, prompt_mask=p_mask,
            )
            seq_valid = torch.cat([p_mask, full_mask[:, P_pad:]], dim=1)
            pos_ids = (seq_valid.long().cumsum(dim=1) - 1).clamp(min=0)
            attn_mask = build_left_pad_causal_mask(seq_valid)

            ac_logits, vals = ac(seqs, position_ids=pos_ids, attn_mask=attn_mask)
            old_logp, _, resp_mask = logits_to_logprobs_and_entropy(ac_logits, seqs, full_mask, temperature=rollout_temp)
            ref_logp, _, _ = compute_token_logprobs_and_entropy(
                ref_model, seqs, full_mask, temperature=rollout_temp, position_ids=pos_ids, attn_mask=attn_mask
            )
            v_cur = vals[:, :-1]
            v_nxt = vals[:, 1:]

            rewards = -kl_coef * k3_kl(old_logp, ref_logp) * resp_mask.float()
            correct_cnt = 0
            raw_rews: list[float] = []
            for b, item in enumerate(batch_items):
                text = tok.decode(seqs[b, P_pad:].tolist())
                det = verify_details(text, item.gold)
                correct_cnt += int(det["correct"] > 0.5)
                if reward_source == "rm" and rm is not None:
                    real_toks = torch.cat([
                        seqs[b, P_pad - int(p_lens[b].item()) : P_pad],
                        seqs[b, P_pad : P_pad + int(full_mask[b, P_pad:].sum().item())],
                    ]).unsqueeze(0)
                    r_scalar = float(rm(real_toks).item())
                else:
                    r_scalar = det["total"]
                raw_rews.append(r_scalar)
                if resp_mask[b].any():
                    last_idx = int(resp_mask[b].nonzero(as_tuple=False)[-1].item())
                    rewards[b, last_idx] += r_scalar

            # Batch-level GAE and batch-level advantage whitening across all B trajectories
            adv, ret = compute_gae(rewards, v_cur, v_nxt, resp_mask)
            adv = whiten(adv, resp_mask)

        ac.train()
        agg_loss, agg_clip, agg_vf, agg_ent = 0.0, 0.0, 0.0, 0.0
        for _ in range(ppo_epochs):
            new_logits, new_vals = ac(seqs, position_ids=pos_ids, attn_mask=attn_mask)
            new_logp, tok_ent, _ = logits_to_logprobs_and_entropy(new_logits, seqs, full_mask, temperature=rollout_temp)
            loss, stats = ppo_losses(
                new_logp, old_logp, adv, new_vals[:, :-1], v_cur, ret, resp_mask, entropy=tok_ent
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
            opt.step()
            agg_loss += loss.item() / ppo_epochs
            agg_clip += stats["clipfrac"] / ppo_epochs
            agg_vf += stats["vf_loss"] / ppo_epochs
            agg_ent += stats["entropy"] / ppo_epochs

        if it % 10 == 0 or it == iterations:
            print(
                f"  iter {it:3d}/{iterations} | reward={sum(raw_rews) / batch_prompts:.3f} | "
                f"pass={correct_cnt / batch_prompts:.1%} | vf={agg_vf:.4f} | "
                f"loss={agg_loss:.4f} | clip={agg_clip:.3f} | ent={agg_ent:.3f}"
            )

    return ac.backbone


def main() -> None:
    parser = argparse.ArgumentParser(description="Reward Model + PPO Stage")
    parser.add_argument("--sft_ckpt", default="checkpoints/sft.pt")
    parser.add_argument("--out_ckpt", default="checkpoints/ppo.pt")
    parser.add_argument("--reward_source", default="rm", choices=["rm", "verifier"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    train_by_lvl, eval_by_lvl = build_curriculum_splits(n_per_level=200, eval_per_level=30, seed=args.seed)
    train_items = train_by_lvl[1] + train_by_lvl[2]
    eval_items = eval_by_lvl[1] + eval_by_lvl[2]

    try:
        sft_model, _ = load_checkpoint(args.sft_ckpt, device=device)
        print(f"Loaded SFT checkpoint from {args.sft_ckpt}")
    except FileNotFoundError:
        print(f"{args.sft_ckpt} not found; initializing fresh demo model (run pipeline.py first for trained SFT).")
        sft_model = ModernLLM(ModernLLMConfig(vocab_size=tok.vocab_size, context_length=256)).to(device)

    evaluate(sft_model, tok, eval_items, device, "Pre-PPO")
    rm = train_reward_model(sft_model, tok, train_items, eval_items, device=device, seed=args.seed) if args.reward_source == "rm" else None
    ppo_model = run_ppo(sft_model, tok, train_items, device=device, reward_source=args.reward_source, rm=rm, iterations=args.iterations)
    evaluate(ppo_model, tok, eval_items, device, "Post-PPO")
    save_checkpoint(ppo_model, args.out_ckpt, stage="ppo")
    print(f"Saved PPO checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
