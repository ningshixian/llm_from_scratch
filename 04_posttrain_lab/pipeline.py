"""
End-to-End Modern LLM + Post-Training Pipeline:
  Pretrain (Muon/AdamW + WSD/Cosine + 4D Packing)
  -> Dual-Mode SFT (4D Packed or Padded, Full or LoRA/RSLoRA)
  -> Preference Alignment (SimPO / DPO / IPO / ORPO / KTO + optional NLL anchor)
  -> RLVR (GRPO / Dr. GRPO / DAPO / GSPO / CISPO with Curriculum & Temperature Consistency)
  -> Save Checkpoints & Structured JSONL Metrics

Runs natively on Apple Silicon (MPS), CUDA, or CPU.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import torch

from data import (
    TaskItem,
    build_curriculum_splits,
    build_packing_mask,
    build_preference_pairs,
    build_sft_examples,
    extract_answer,
    load_jsonl_tasks,
    pack_sft_with_positions,
    verify_details,
)
from losses import (
    compute_token_logprobs,
    compute_token_logprobs_and_entropy,
    dpo_loss,
    grpo_loss,
    group_advantages,
    ipo_loss,
    kto_loss,
    orpo_loss,
    sequence_logprobs,
    sft_loss,
    simpo_loss,
)
from model import ModernLLM, ModernLLMConfig, apply_lora, count_parameters, merge_lora, save_checkpoint
from optim import apply_lr_schedule, build_optimizer
from tokenizer_chat import ByteChatTokenizer
from utils import pad_sequences, resolve_device, set_seed


# ---------------------------------------------------------------------------
# Stage 0: Base Pretraining (4D Packed Docs + Muon/WSD)
# ---------------------------------------------------------------------------

def run_pretrain(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 160,
    batch_size: int = 12,
    lr: float = 1.2e-3,
    optimizer_kind: str = "muon",
    lr_schedule: str = "wsd",
) -> None:
    print(f"\n[Stage 0: Base Pretrain] steps={steps}, opt={optimizer_kind}, sched={lr_schedule}, device={device}")
    docs: list[tuple[list[int], list[int]]] = []
    for it in items:
        ids = tok.encode(f"Math note: {it.prompt} -> {it.think_trace}. Result is {it.gold}.<|im_end|>\n")
        # 首 token mask 置 0，防止 4D packing 时上一篇文档末尾预测下一篇文档首 token 造成跨文档 CE 泄漏
        docs.append((ids, [0] + [1] * (len(ids) - 1)))

    packed_x, packed_m, packed_pos, packed_doc = pack_sft_with_positions(
        docs, context_length=model.cfg.context_length, pad_id=tok.pad_id
    )
    n_rows = packed_x.size(0)
    opt = build_optimizer(model, kind=optimizer_kind, lr=lr, weight_decay=0.01)  # type: ignore[arg-type]
    model.train()

    for step in range(1, steps + 1):
        apply_lr_schedule(opt, step, steps, lr, schedule=lr_schedule)  # type: ignore[arg-type]
        idx = torch.randint(0, n_rows, (min(batch_size, n_rows),))
        x, m = packed_x[idx].to(device), packed_m[idx].to(device)
        pos = packed_pos[idx].to(device)
        attn_mask = build_packing_mask(packed_doc[idx].to(device))

        loss = sft_loss(model(x, position_ids=pos, attn_mask=attn_mask), x, m) + model.moe_aux_loss()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 40 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | pretrain_loss={loss.item():.4f}")


# ---------------------------------------------------------------------------
# Stage 1: Dual-Mode SFT (4D Packed or Padded, Full or LoRA/RSLoRA)
# ---------------------------------------------------------------------------

def run_sft(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    steps: int = 220,
    batch_size: int = 12,
    lr: float = 8e-4,
    use_packing: bool = True,
    lora_rank: int = 0,
    rslora: bool = False,
) -> ModernLLM:
    mode_tag = f"{'RSLoRA' if rslora else 'LoRA'}(r={lora_rank})" if lora_rank > 0 else "Full"
    print(f"\n[Stage 1: Dual-Mode SFT ({mode_tag}, packing={use_packing})] steps={steps}")
    if lora_rank > 0:
        apply_lora(model, rank=lora_rank, alpha=float(lora_rank * 2), rslora=rslora)
        total, trainable = count_parameters(model)
        print(f"  LoRA trainable params: {trainable:,} / {total:,} ({trainable / total:.1%})")

    examples = build_sft_examples(tok, items, dual_mode=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()

    if use_packing:
        packed_x, packed_m, packed_pos, packed_doc = pack_sft_with_positions(
            examples, context_length=model.cfg.context_length, pad_id=tok.pad_id
        )
        n_rows = packed_x.size(0)
        for step in range(1, steps + 1):
            apply_lr_schedule(opt, step, steps, lr, schedule="cosine")
            idx = torch.randint(0, n_rows, (min(batch_size, n_rows),))
            x, m = packed_x[idx].to(device), packed_m[idx].to(device)
            pos = packed_pos[idx].to(device)
            attn_mask = build_packing_mask(packed_doc[idx].to(device))
            loss = sft_loss(model(x, position_ids=pos, attn_mask=attn_mask), x, m) + model.moe_aux_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 55 == 0 or step == steps:
                print(f"  step {step:3d}/{steps} | sft_loss={loss.item():.4f}")
    else:
        max_len = min(model.cfg.context_length, max(len(ids) for ids, _ in examples))
        for step in range(1, steps + 1):
            apply_lr_schedule(opt, step, steps, lr, schedule="cosine")
            batch = random.choices(examples, k=batch_size)
            x, m_bool, _ = pad_sequences(
                [b[0] for b in batch], pad_id=tok.pad_id, device=device,
                masks=[b[1] for b in batch], max_len=max_len,
            )
            loss = sft_loss(model(x), x, m_bool.float()) + model.moe_aux_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 55 == 0 or step == steps:
                print(f"  step {step:3d}/{steps} | sft_loss={loss.item():.4f}")

    return merge_lora(model) if lora_rank > 0 else model


# ---------------------------------------------------------------------------
# Stage 2: Offline Preference Alignment (SimPO / DPO / IPO / ORPO / KTO)
# ---------------------------------------------------------------------------

def run_preference_alignment(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    algo: str = "simpo",
    steps: int = 80,
    batch_size: int = 12,
    lr: float = 8e-5,
    sft_coef: float = 0.15,
    seed: int = 42,
) -> None:
    print(f"\n[Stage 2: Preference Alignment ({algo.upper()}, sft_coef={sft_coef})] steps={steps}")
    needs_ref = algo in {"dpo", "ipo", "kto"}
    ref_model = None
    if needs_ref:
        ref_model = copy.deepcopy(model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    pairs = build_preference_pairs(tok, items, seed=seed, include_format_negatives=False)
    max_len = min(model.cfg.context_length, max(max(len(p[0]), len(p[2])) for p in pairs))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    for step in range(1, steps + 1):
        apply_lr_schedule(opt, step, steps, lr, schedule="cosine")
        batch = random.choices(pairs, k=batch_size)
        cx, cm, _ = pad_sequences([p[0] for p in batch], pad_id=tok.pad_id, device=device, masks=[p[1] for p in batch], max_len=max_len)
        rx, rm, _ = pad_sequences([p[2] for p in batch], pad_id=tok.pad_id, device=device, masks=[p[3] for p in batch], max_len=max_len)

        pi_c, c_len = sequence_logprobs(model, cx, cm)
        aux_c = model.moe_aux_loss()
        pi_r, r_len = sequence_logprobs(model, rx, rm)
        aux_r = model.moe_aux_loss()

        if needs_ref:
            assert ref_model is not None
            with torch.no_grad():
                ref_c, _ = sequence_logprobs(ref_model, cx, cm)
                ref_r, _ = sequence_logprobs(ref_model, rx, rm)
            if algo == "dpo":
                loss, c_rew, r_rew = dpo_loss(
                    pi_c, pi_r, ref_c, ref_r, beta=0.1, label_smoothing=0.05,
                    chosen_len=c_len, sft_coef=sft_coef,
                )
            elif algo == "ipo":
                loss, c_rew, r_rew = ipo_loss(pi_c, pi_r, ref_c, ref_r, c_len, r_len, beta=0.1)
            else:
                loss, c_rew, r_rew = kto_loss(pi_c, pi_r, ref_c, ref_r, beta=0.1)
        elif algo == "simpo":
            loss, c_rew, r_rew = simpo_loss(pi_c, pi_r, c_len, r_len, beta=2.0, gamma=0.5, sft_coef=sft_coef)
        elif algo == "orpo":
            loss, c_rew, r_rew = orpo_loss(pi_c, pi_r, c_len, r_len, orpo_lambda=0.5)
        else:
            raise ValueError(f"Unknown pref_algo: {algo}")

        loss = loss + 0.05 * (aux_c + aux_r)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 20 == 0 or step == steps:
            acc = (c_rew > r_rew).float().mean().item()
            margin = (c_rew - r_rew).mean().item()
            print(f"  step {step:3d}/{steps} | loss={loss.item():.4f} | pref_acc={acc:.2f} | margin={margin:.3f}")


# ---------------------------------------------------------------------------
# Stage 3: RLVR Reasoning RL (GRPO / Dr. GRPO / DAPO / GSPO / CISPO)
# ---------------------------------------------------------------------------

def run_grpo(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    curriculum_pools: dict[int, list[TaskItem]],
    device: str,
    variant: str = "dapo",
    iterations: int = 40,
    prompts_per_iter: int = 4,
    group_size: int = 6,
    max_new_tokens: int = 56,
    mu_iterations: int = 2,
    max_resample: int = 2,
    rollout_temp: float = 0.9,
    lr: float = 5e-5,
) -> None:
    print(f"\n[Stage 3: RLVR ({variant.upper()})] iters={iterations}, G={group_size}, mu={mu_iterations}, T={rollout_temp}")
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    use_cispo = False
    if variant == "grpo":
        adv_norm, loss_agg, ratio_level = "std", "seq-mean-token-mean", "token"
        clip, clip_high, kl_coef, filter_groups = 0.2, None, 0.04, False
    elif variant == "dr_grpo":
        adv_norm, loss_agg, ratio_level = "none", "seq-mean-token-sum-norm", "token"
        clip, clip_high, kl_coef, filter_groups = 0.2, None, 0.02, False
    elif variant == "dapo":
        adv_norm, loss_agg, ratio_level = "std", "token-mean", "token"
        clip, clip_high, kl_coef, filter_groups = 0.2, 0.28, 0.0, True
    elif variant == "gspo":
        adv_norm, loss_agg, ratio_level = "std", "token-mean", "sequence"
        clip, clip_high, kl_coef, filter_groups = 3e-4, 4e-4, 0.02, False
    elif variant == "cispo":
        adv_norm, loss_agg, ratio_level = "std", "seq-mean-token-mean", "token"
        clip, clip_high, kl_coef, filter_groups, use_cispo = 0.2, 0.28, 0.02, False, True
    else:
        raise ValueError(f"Unknown RL variant: {variant}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warm_end = max(1, iterations // 3)
    mid_end = max(warm_end + 1, (2 * iterations) // 3)

    for it in range(1, iterations + 1):
        pool = curriculum_pools[1] if it <= warm_end else (curriculum_pools[2] if it <= mid_end else curriculum_pools[3])
        sum_reward, sum_correct, n_attempts = 0.0, 0.0, 0
        informative, total_kl, total_clip, total_ent = 0, 0.0, 0.0, 0.0
        rollouts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for _ in range(prompts_per_iter):
            tries = 1 + (max_resample if filter_groups else 0)
            for _ in range(tries):
                item = random.choice(pool)
                p_ids, _ = tok.encode_chat([{"role": "user", "content": item.prompt}], add_generation_prompt=True, enable_thinking=True)
                prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device).repeat(group_size, 1)
                seqs, full_mask, _ = model.generate_with_logprobs(
                    prompt_t, max_new_tokens=max_new_tokens, eos_id=tok.eos_id, pad_id=tok.pad_id, temperature=rollout_temp
                )
                P = prompt_t.size(1)
                texts = [tok.decode(seqs[g, P:].tolist()) for g in range(group_size)]
                details = [verify_details(t, item.gold) for t in texts]
                rewards = torch.tensor([d["total"] for d in details], dtype=torch.float32, device=device)

                sum_reward += rewards.mean().item()
                sum_correct += sum(d["correct"] for d in details) / group_size
                n_attempts += 1

                has_spread = rewards.std(unbiased=False).item() > 1e-6
                if filter_groups and not has_spread:
                    continue
                informative += int(has_spread)
                adv = group_advantages(rewards, group_size, scale=adv_norm)  # type: ignore[arg-type]
                with torch.no_grad():
                    old_logp, resp_mask = compute_token_logprobs(model, seqs, full_mask, temperature=rollout_temp)
                    ref_logp, _ = compute_token_logprobs(ref_model, seqs, full_mask, temperature=rollout_temp)
                rollouts.append((seqs, full_mask, resp_mask, old_logp, ref_logp, adv))
                break

        if rollouts:
            model.train()
            for _ in range(mu_iterations):
                opt.zero_grad(set_to_none=True)
                for seqs, full_mask, resp_mask, old_logp, ref_logp, adv in rollouts:
                    new_logp, tok_ent, _ = compute_token_logprobs_and_entropy(model, seqs, full_mask, temperature=rollout_temp)
                    loss, stats = grpo_loss(
                        new_logp, old_logp, ref_logp, adv, resp_mask,
                        clip=clip, clip_high=clip_high, kl_coef=kl_coef,
                        loss_agg=loss_agg, ratio_level=ratio_level, use_cispo=use_cispo,  # type: ignore[arg-type]
                        max_len=max_new_tokens, entropy=tok_ent,
                    )
                    loss = loss + 0.05 * model.moe_aux_loss()
                    (loss / len(rollouts)).backward()
                    total_kl += stats["kl"] / (len(rollouts) * mu_iterations)
                    total_clip += stats["clipfrac"] / (len(rollouts) * mu_iterations)
                    total_ent += stats["entropy"] / (len(rollouts) * mu_iterations)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if it % 10 == 0 or it == iterations:
            avg_rew = sum_reward / max(n_attempts, 1)
            avg_pass = sum_correct / max(n_attempts, 1)
            print(
                f"  iter {it:3d}/{iterations} (L{pool[0].level}) | "
                f"reward={avg_rew:.3f} | pass={avg_pass:.1%} | info={informative}/{prompts_per_iter} | "
                f"kl={total_kl:.4f} | clip={total_clip:.3f} | ent={total_ent:.3f}"
            )


@torch.no_grad()
def evaluate(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    eval_items: list[TaskItem],
    device: str,
    label: str,
    enable_thinking: bool = True,
) -> dict[str, float]:
    model.eval()
    correct, formatted = 0, 0
    lvl_ok: dict[int, int] = {1: 0, 2: 0, 3: 0}
    lvl_n: dict[int, int] = {1: 0, 2: 0, 3: 0}

    for it in eval_items:
        p_ids, _ = tok.encode_chat(
            [{"role": "user", "content": it.prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        seqs, _, _ = model.generate_with_logprobs(
            prompt_t, max_new_tokens=64, eos_id=tok.eos_id, pad_id=tok.pad_id, greedy=True
        )
        out = tok.decode(seqs[0, len(p_ids) :].tolist())
        ok = extract_answer(out) == it.gold
        correct += int(ok)
        lvl_ok[it.level] = lvl_ok.get(it.level, 0) + int(ok)
        lvl_n[it.level] = lvl_n.get(it.level, 0) + 1
        if "<answer>" in out and "</answer>" in out:
            formatted += 1

    n = max(len(eval_items), 1)
    acc = correct / n
    fmt = formatted / n
    lvl_str = " ".join(f"L{k}={lvl_ok[k] / max(lvl_n[k], 1):.0%}" for k in sorted(lvl_n) if lvl_n[k] > 0)
    print(f"[Eval: {label:10s}] greedy_acc={acc:.2%} ({correct}/{len(eval_items)}) [{lvl_str}] | format={fmt:.2%}")
    return {"acc": acc, "format_rate": fmt, **{f"L{k}": lvl_ok[k] / max(lvl_n[k], 1) for k in sorted(lvl_n) if lvl_n[k] > 0}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern LLM Post-Training End-to-End Lab")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--optimizer", default="muon", choices=["adamw", "muon"])
    parser.add_argument("--lr_schedule", default="wsd", choices=["cosine", "wsd", "constant"])
    parser.add_argument("--lora_rank", type=int, default=0, help=">0 enables LoRA during SFT")
    parser.add_argument("--rslora", action="store_true", help="Use alpha/sqrt(r) scaling in LoRA")
    parser.add_argument("--no_packing", action="store_true")
    parser.add_argument("--n_experts", type=int, default=0, help=">0 enables Sparse MoE")
    parser.add_argument("--n_shared_experts", type=int, default=0, help="DeepSeek-style shared MoE experts")
    parser.add_argument("--pref_algo", default="simpo", choices=["simpo", "dpo", "ipo", "orpo", "kto"])
    parser.add_argument("--pref_sft_coef", type=float, default=0.15, help="NLL anchor coef for SimPO/DPO")
    parser.add_argument("--rl_variant", default="dapo", choices=["grpo", "dr_grpo", "dapo", "gspo", "cispo"])
    parser.add_argument("--jsonl_path", default="", help="Optional external JSONL dataset path")
    parser.add_argument("--ckpt_dir", default="checkpoints")
    parser.add_argument("--metrics_path", default="logs/pipeline_metrics.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    cfg = ModernLLMConfig(
        vocab_size=tok.vocab_size,
        context_length=256,
        n_embed=192,
        n_head=6,
        n_kv_head=2,
        n_layers=4,
        n_experts=args.n_experts,
        n_shared_experts=args.n_shared_experts,
    )
    model = ModernLLM(cfg).to(device)
    total_p, _ = count_parameters(model)
    print(f"Initialized ModernLLM ({total_p / 1e6:.2f}M params) on device={device}")

    if args.jsonl_path:
        all_items = load_jsonl_tasks(args.jsonl_path)
        split = int(len(all_items) * 0.85)
        train_items, eval_items = all_items[:split], all_items[split:]
        curriculum = {1: train_items, 2: train_items, 3: train_items}
    else:
        train_by_lvl, eval_by_lvl = build_curriculum_splits(n_per_level=200, eval_per_level=30, seed=args.seed)
        train_items = train_by_lvl[1] + train_by_lvl[2] + train_by_lvl[3]
        eval_items = eval_by_lvl[1] + eval_by_lvl[2] + eval_by_lvl[3]
        curriculum = train_by_lvl

    ckpt_dir = Path(args.ckpt_dir)
    metrics_rows: list[dict] = []

    run_pretrain(model, tok, train_items, device=device, optimizer_kind=args.optimizer, lr_schedule=args.lr_schedule)
    save_checkpoint(model, ckpt_dir / "base.pt", stage="base")
    metrics_rows.append({"stage": "base", **evaluate(model, tok, eval_items, device, "Base")})

    model = run_sft(
        model, tok, train_items, device=device,
        use_packing=(not args.no_packing), lora_rank=args.lora_rank, rslora=args.rslora,
    )
    sft_name = "sft_lora.pt" if args.lora_rank > 0 else "sft.pt"
    save_checkpoint(model, ckpt_dir / sft_name, stage=sft_name.removesuffix(".pt"))
    metrics_rows.append({"stage": sft_name.removesuffix(".pt"), **evaluate(model, tok, eval_items, device, sft_name.removesuffix(".pt").upper())})

    run_preference_alignment(
        model, tok, train_items, device=device, algo=args.pref_algo, sft_coef=args.pref_sft_coef, seed=args.seed
    )
    save_checkpoint(model, ckpt_dir / f"{args.pref_algo}.pt", stage=args.pref_algo)
    metrics_rows.append({"stage": args.pref_algo, **evaluate(model, tok, eval_items, device, args.pref_algo.upper())})

    run_grpo(model, tok, curriculum, device=device, variant=args.rl_variant)
    save_checkpoint(model, ckpt_dir / f"{args.rl_variant}.pt", stage=args.rl_variant)
    metrics_rows.append({"stage": args.rl_variant, **evaluate(model, tok, eval_items, device, args.rl_variant.upper())})

    metrics_file = Path(args.metrics_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text("".join(json.dumps(r) + "\n" for r in metrics_rows), encoding="utf-8")


if __name__ == "__main__":
    main()
