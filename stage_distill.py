"""
Week 2/3 Stage: Teacher -> Student Knowledge Distillation (MiniMind-3 / GKD style).
Trains (or loads) a higher-capacity Teacher model on 4D-packed reasoning SFT traces,
then distills its token probability distribution into a smaller Student model using masked KL/JSD + CE.
"""

from __future__ import annotations

import argparse

import torch

from data import build_curriculum_splits, build_packing_mask, build_sft_examples, pack_sft_with_positions
from losses import distillation_loss, sft_loss
from model import ModernLLM, ModernLLMConfig, load_checkpoint, save_checkpoint
from optim import apply_lr_schedule
from pipeline import evaluate
from tokenizer_chat import ByteChatTokenizer
from utils import resolve_device, set_seed


def run_distillation(
    teacher: ModernLLM,
    student: ModernLLM,
    tokens: torch.Tensor,
    masks: torch.Tensor,
    pos_ids: torch.Tensor,
    doc_ids: torch.Tensor,
    device: str,
    steps: int = 160,
    batch_size: int = 8,
    alpha: float = 0.3,
    temperature: float = 1.5,
    jsd_beta: float = 0.0,
    lr: float = 6e-4,
) -> ModernLLM:
    print(f"\n[Distillation] alpha={alpha}, T={temperature}, jsd_beta={jsd_beta}, steps={steps}")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    student.train()
    n_rows = tokens.size(0)

    for step in range(1, steps + 1):
        apply_lr_schedule(opt, step, steps, lr, schedule="cosine")
        idx = torch.randint(0, n_rows, (min(batch_size, n_rows),))
        x, m = tokens[idx].to(device), masks[idx].to(device)
        pos = pos_ids[idx].to(device)
        attn_mask = build_packing_mask(doc_ids[idx].to(device))

        with torch.no_grad():
            t_logits = teacher(x, position_ids=pos, attn_mask=attn_mask)
        s_logits = student(x, position_ids=pos, attn_mask=attn_mask)
        loss, stats = distillation_loss(s_logits, t_logits, x, m, alpha=alpha, temperature=temperature, jsd_beta=jsd_beta)
        loss = loss + student.moe_aux_loss()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if step % 40 == 0 or step == steps:
            print(f"  step {step:3d}/{steps} | total={loss.item():.4f} | ce={stats['ce']:.4f} | kl={stats['kl']:.4f}")
    return student


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge Distillation Stage")
    parser.add_argument("--teacher_ckpt", default="")
    parser.add_argument("--student_ckpt", default="checkpoints/sft.pt")
    parser.add_argument("--out_ckpt", default="checkpoints/distill.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--jsd_beta", type=float, default=0.5, help="0=Forward KL, 1=Reverse KL, 0.5=JSD")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    train_by_lvl, eval_by_lvl = build_curriculum_splits(n_per_level=200, eval_per_level=30, seed=args.seed)
    train_items = train_by_lvl[1] + train_by_lvl[2] + train_by_lvl[3]
    eval_items = eval_by_lvl[1] + eval_by_lvl[2] + eval_by_lvl[3]

    examples = build_sft_examples(tok, train_items, dual_mode=True)
    ctx_len = 256
    tokens, masks, pos_ids, doc_ids = pack_sft_with_positions(examples, context_length=ctx_len, pad_id=tok.pad_id)

    if args.teacher_ckpt:
        teacher, _ = load_checkpoint(args.teacher_ckpt, device=device)
        print(f"Loaded Teacher from {args.teacher_ckpt}")
    else:
        teacher_steps = 220
        print(f"Training a larger Teacher model (n_embed=256, n_layers=6) with 4D packing for {teacher_steps} steps...")
        t_cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=ctx_len, n_embed=256, n_head=8, n_kv_head=2, n_layers=6)
        teacher = ModernLLM(t_cfg).to(device)
        opt = torch.optim.AdamW(teacher.parameters(), lr=9e-4, weight_decay=0.01)
        teacher.train()
        for step in range(1, teacher_steps + 1):
            apply_lr_schedule(opt, step, teacher_steps, 9e-4, schedule="cosine")
            idx = torch.randint(0, tokens.size(0), (min(10, tokens.size(0)),))
            x, m = tokens[idx].to(device), masks[idx].to(device)
            pos = pos_ids[idx].to(device)
            attn_mask = build_packing_mask(doc_ids[idx].to(device))
            loss = sft_loss(teacher(x, position_ids=pos, attn_mask=attn_mask), x, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
            if step % 55 == 0 or step == teacher_steps:
                print(f"  teacher pre-sft step {step}/{teacher_steps} | loss={loss.item():.4f}")

    try:
        student, _ = load_checkpoint(args.student_ckpt, device=device)
        student.extend_context(ctx_len)
        print(f"Loaded Student from {args.student_ckpt}")
    except FileNotFoundError:
        s_cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=ctx_len, n_embed=192, n_head=6, n_kv_head=2, n_layers=4)
        student = ModernLLM(s_cfg).to(device)

    evaluate(teacher, tok, eval_items, device, "Teacher")
    evaluate(student, tok, eval_items, device, "Stu-Before")
    distilled = run_distillation(
        teacher, student, tokens, masks, pos_ids, doc_ids,
        device=device, steps=args.steps, jsd_beta=args.jsd_beta,
    )
    evaluate(distilled, tok, eval_items, device, "Stu-After")
    save_checkpoint(distilled, args.out_ckpt, stage="distill")
    print(f"Saved distilled student checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
