"""
Week 2/3 Stage: Multi-Turn Agentic Tool-Use RL (MiniMind-3 / DeepSeek-R1 Agentic RL style).
- Parses <tool_call>{"name": "calc", "arguments": {"expr": "..."}}</tool_call>
- Halts generation atomically on </tool_call> stop token (prevents hallucinated <tool_response>)
- Safely evaluates arithmetic expressions via Python AST (no eval injection)
- Injects <tool_response>...</tool_response> with response_mask=0 (environment tokens excluded from RL loss)
- Supports both CISPO and GRPO updates across multi-turn rollouts with consistent sampling temperature
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import operator
import random
import re

import torch

from data import TaskItem, build_curriculum_splits, extract_answer
from losses import compute_token_logprobs, compute_token_logprobs_and_entropy, grpo_loss, group_advantages, sft_loss
from model import ModernLLM, ModernLLMConfig, load_checkpoint, save_checkpoint
from optim import apply_lr_schedule
from tokenizer_chat import ByteChatTokenizer
from utils import pad_sequences, resolve_device, set_seed

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
}


def safe_calc(expr: str) -> int | float | str:
    try:
        node = ast.parse(expr.strip(), mode="eval").body

        def _eval(n: ast.AST):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](_eval(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](_eval(n.left), _eval(n.right))
            raise ValueError("Unsupported AST node")

        return _eval(node)
    except Exception as exc:
        return f"error: {exc}"


_TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for raw in _TOOL_RE.findall(text):
        try:
            obj = json.loads(raw.strip())
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
        except json.JSONDecodeError:
            continue
    return calls


def execute_tool(call: dict) -> dict:
    name = call.get("name")
    args = call.get("arguments", {})
    if name == "calc" and isinstance(args, dict) and "expr" in args:
        return {"result": safe_calc(str(args["expr"]))}
    return {"error": f"invalid tool or args: {name}"}


SYSTEM_AGENT_PROMPT = 'You have tool calc(expr). Format: <tool_call>{"name":"calc","arguments":{"expr":"..."}}</tool_call>'


def build_agent_sft_warmup(model: ModernLLM, tok: ByteChatTokenizer, items: list[TaskItem], device: str, steps: int = 100) -> None:
    """Warm up tool-calling syntax (<tool_call> -> <tool_response> -> <answer>) via masked SFT."""
    print(f"[Agent Warmup SFT] steps={steps}")
    examples: list[tuple[list[int], list[int]]] = []
    for it in items:
        expr = it.prompt.replace("Compute:", "").strip()
        call_str = f'<think>Use calc.</think><tool_call>{{"name":"calc","arguments":{{"expr":"{expr}"}}}}</tool_call>'
        resp_str = f'\n<tool_response>{{"result": {it.gold}}}</tool_response>\n'
        ans_str = f"<answer>{it.gold}</answer>"

        p_ids, _ = tok.encode_chat(
            [{"role": "system", "content": SYSTEM_AGENT_PROMPT}, {"role": "user", "content": it.prompt}],
            add_generation_prompt=True,
            enable_thinking=None,
        )
        c_ids = tok.encode(call_str)
        r_ids = tok.encode(resp_str)
        a_ids = tok.encode(ans_str) + [tok.eos_id]

        ids = p_ids + c_ids + r_ids + a_ids
        mask = [0] * len(p_ids) + [1] * len(c_ids) + [0] * len(r_ids) + [1] * len(a_ids)
        examples.append((ids, mask))

    max_len = min(model.cfg.context_length, max(len(x[0]) for x in examples))
    lr = 6e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(1, steps + 1):
        apply_lr_schedule(opt, step, steps, lr, schedule="cosine")
        batch = random.choices(examples, k=8)
        x, m_bool, _ = pad_sequences(
            [b[0] for b in batch], pad_id=tok.pad_id, device=device, masks=[b[1] for b in batch], max_len=max_len
        )
        loss = sft_loss(model(x), x, m_bool.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def multi_turn_rollout(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    item: TaskItem,
    device: str,
    max_turns: int = 2,
    turn_tokens: int = 64,
    temperature: float = 0.85,
    greedy: bool = False,
) -> tuple[list[int], list[int], str, bool]:
    """
    Execute multi-turn tool-use rollout for one prompt.
    Halts atomically on </tool_call> or <|im_end|> so the model cannot hallucinate <tool_response>.
    Returns (full_ids, action_mask_list, assistant_text, used_valid_tool).
    """
    p_ids, _ = tok.encode_chat(
        [{"role": "system", "content": SYSTEM_AGENT_PROMPT}, {"role": "user", "content": item.prompt}],
        add_generation_prompt=True,
        enable_thinking=None,
    )

    gen_ids: list[int] = []
    gen_mask: list[int] = []
    used_tool = False
    assistant_chunks: list[str] = []
    stop_ids = [tok.eos_id, tok.tool_end_id]

    for _ in range(max_turns):
        cur = p_ids + gen_ids
        rem = model.cfg.context_length - len(cur)
        if rem <= 4:
            break
        cur_t = torch.tensor([cur], dtype=torch.long, device=device)
        seqs, full_mask, _ = model.generate_with_logprobs(
            cur_t,
            max_new_tokens=min(turn_tokens, rem),
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
            temperature=temperature,
            greedy=greedy,
            stop_ids=stop_ids,
        )
        valid_len = int(full_mask[0, len(cur) :].sum().item())
        new_toks = seqs[0, len(cur) : len(cur) + valid_len].tolist()
        gen_ids.extend(new_toks)
        gen_mask.extend([1] * len(new_toks))

        turn_text = tok.decode(new_toks)
        assistant_chunks.append(turn_text)
        calls = parse_tool_calls(turn_text)
        if not calls:
            break

        used_tool = True
        obs_str = "\n" + "".join(f"<tool_response>{json.dumps(execute_tool(c))}</tool_response>\n" for c in calls)
        obs_ids = tok.encode(obs_str)
        if len(p_ids) + len(gen_ids) + len(obs_ids) >= model.cfg.context_length:
            break
        gen_ids.extend(obs_ids)
        gen_mask.extend([0] * len(obs_ids))  # Mask out environment observation tokens

    full_ids = p_ids + gen_ids
    full_mask_list = [0] * len(p_ids) + gen_mask
    return full_ids, full_mask_list, "".join(assistant_chunks), used_tool


@torch.no_grad()
def evaluate_agent(model: ModernLLM, tok: ByteChatTokenizer, eval_items: list[TaskItem], device: str, label: str) -> float:
    model.eval()
    correct, used_tools = 0, 0
    for it in eval_items:
        _, _, text, used_tool = multi_turn_rollout(model, tok, it, device=device, greedy=True)
        correct += int(extract_answer(text) == it.gold)
        used_tools += int(used_tool)
    n = max(len(eval_items), 1)
    acc = correct / n
    print(f"[Agent Eval: {label:10s}] acc={acc:.2%} ({correct}/{len(eval_items)}) | tool_rate={used_tools / n:.2%}")
    return acc


def run_agent_rl(
    model: ModernLLM,
    tok: ByteChatTokenizer,
    items: list[TaskItem],
    device: str,
    use_cispo: bool = True,
    iterations: int = 25,
    prompts_per_iter: int = 4,
    group_size: int = 4,
    rollout_temp: float = 0.85,
    mu_iterations: int = 2,
    lr: float = 4e-5,
) -> ModernLLM:
    algo = "CISPO" if use_cispo else "GRPO"
    print(f"\n[Agentic RL ({algo})] iters={iterations}, G={group_size}, mu={mu_iterations}, T={rollout_temp}")
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    for it in range(1, iterations + 1):
        batch_items = random.choices(items, k=prompts_per_iter)
        tot_rew, tot_tool, tot_correct = 0.0, 0.0, 0.0
        n_samp = prompts_per_iter * group_size
        active_groups: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for item in batch_items:
            trajs = [multi_turn_rollout(model, tok, item, device=device, temperature=rollout_temp) for _ in range(group_size)]
            seqs, full_mask, _ = pad_sequences(
                [t[0] for t in trajs], pad_id=tok.pad_id, device=device, masks=[t[1] for t in trajs]
            )
            rewards_list: list[float] = []
            for _, _, text, used_tool in trajs:
                ok = extract_answer(text) == item.gold
                r = 1.0 if ok else 0.0
                if used_tool:
                    r += 0.2
                if text.count("<answer>") == 1 and text.count("</answer>") == 1:
                    r += 0.1
                rewards_list.append(r)
                tot_tool += float(used_tool)
                tot_correct += float(ok)

            rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            tot_rew += rewards.mean().item()
            if rewards.std(unbiased=False).item() <= 1e-6:
                continue

            adv = group_advantages(rewards, group_size, scale="std")
            with torch.no_grad():
                old_logp, resp_mask = compute_token_logprobs(model, seqs, full_mask, temperature=rollout_temp)
                ref_logp, _ = compute_token_logprobs(ref_model, seqs, full_mask, temperature=rollout_temp)
            active_groups.append((seqs, full_mask, old_logp, ref_logp, adv))

        if active_groups:
            valid_cnt = len(active_groups)
            for _ in range(mu_iterations):
                opt.zero_grad(set_to_none=True)
                model.train()
                for seqs, full_mask, old_logp, ref_logp, adv in active_groups:
                    new_logp, tok_ent, resp_mask = compute_token_logprobs_and_entropy(model, seqs, full_mask, temperature=rollout_temp)
                    loss, _ = grpo_loss(
                        new_logp, old_logp, ref_logp, adv, resp_mask,
                        clip=0.2, clip_high=0.28, kl_coef=0.02, use_cispo=use_cispo, entropy=tok_ent,
                    )
                    (loss / valid_cnt).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if it % 5 == 0 or it == iterations:
            print(
                f"  iter {it:3d}/{iterations} | reward={tot_rew / prompts_per_iter:.3f} | "
                f"pass={tot_correct / n_samp:.1%} | tool_rate={tot_tool / n_samp:.1%}"
            )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Turn Agentic RL Stage")
    parser.add_argument("--sft_ckpt", default="checkpoints/sft.pt")
    parser.add_argument("--out_ckpt", default="checkpoints/agent_rl.pt")
    parser.add_argument("--algo", default="cispo", choices=["cispo", "grpo"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = ByteChatTokenizer()
    train_by_lvl, eval_by_lvl = build_curriculum_splits(n_per_level=200, eval_per_level=30, seed=args.seed)
    train_items = train_by_lvl[2] + train_by_lvl[3]
    eval_items = eval_by_lvl[2] + eval_by_lvl[3]

    try:
        model, _ = load_checkpoint(args.sft_ckpt, device=device)
        model.extend_context(256)
        print(f"Loaded SFT checkpoint from {args.sft_ckpt} (context_length={model.cfg.context_length})")
    except FileNotFoundError:
        model = ModernLLM(ModernLLMConfig(vocab_size=tok.vocab_size, context_length=256)).to(device)

    build_agent_sft_warmup(model, tok, train_items, device=device, steps=100)
    evaluate_agent(model, tok, eval_items, device, "Warmup-SFT")
    run_agent_rl(model, tok, train_items, device=device, use_cispo=(args.algo == "cispo"), iterations=args.iterations)
    evaluate_agent(model, tok, eval_items, device, f"Agent-{args.algo.upper()}")
    save_checkpoint(model, args.out_ckpt, stage=f"agent_{args.algo}")
    print(f"Saved Agentic RL checkpoint -> {args.out_ckpt}")


if __name__ == "__main__":
    main()
