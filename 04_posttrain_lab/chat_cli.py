"""
Week 4 Inference CLI:
Load any stage checkpoint (base / sft / simpo / dpo / ppo / dapo / grpo / distill / agent_rl)
and run single-prompt generation or multi-turn interactive REPL with /think vs /no_think mode switching.
"""

from __future__ import annotations

import argparse

import torch

from model import load_checkpoint
from tokenizer_chat import ByteChatTokenizer
from utils import resolve_device


def generate_reply(
    model,
    tok: ByteChatTokenizer,
    messages: list[dict[str, str]],
    device: str,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    min_p: float | None,
    greedy: bool,
) -> str:
    p_ids, _ = tok.encode_chat(
        messages,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    seqs, _, _ = model.generate_with_logprobs(
        p_t,
        max_new_tokens=max_new_tokens,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        greedy=greedy,
    )
    return tok.decode(seqs[0, len(p_ids) :].tolist(), skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Modern LLM Inference CLI")
    parser.add_argument("--ckpt", default="checkpoints/dapo.pt")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--no_think", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--min_p", type=float, default=0.05)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    model, ckpt = load_checkpoint(args.ckpt, device=device)
    print(f"Loaded {args.ckpt} (stage={ckpt.get('stage', 'unknown')}) on {device}")

    if args.prompt:
        print(generate_reply(
            model, tok, [{"role": "user", "content": args.prompt}], device, not args.no_think,
            args.max_new_tokens, args.temperature, args.top_k, args.top_p, args.min_p, args.greedy,
        ))
        return

    print("Interactive mode (prefix '/no_think ' or '/think ', '/reset' to clear history, 'quit' to exit)")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_in = input("\nUser> ").strip()
        except EOFError:
            break
        if not user_in or user_in.lower() in {"quit", "exit"}:
            break
        if user_in == "/reset":
            history.clear()
            print("History cleared.")
            continue
        think = not args.no_think
        if user_in.startswith("/no_think "):
            think = False
            user_in = user_in[len("/no_think "):]
        elif user_in.startswith("/think "):
            think = True
            user_in = user_in[len("/think "):]
        history.append({"role": "user", "content": user_in})
        reply = generate_reply(
            model, tok, history, device, think,
            args.max_new_tokens, args.temperature, args.top_k, args.top_p, args.min_p, args.greedy,
        )
        prefix = "<think>" if think else "<think></think>"
        clean_reply = reply.removesuffix("<|im_end|>")
        if not clean_reply.lstrip().startswith("<think>"):
            clean_reply = f"{prefix}{clean_reply}"
        history.append({"role": "assistant", "content": clean_reply})
        print(f"Assistant> {reply}")


if __name__ == "__main__":
    main()
