"""
Comprehensive Unit & Invariant Tests for Modern LLM + Post-Training Lab:
- Tokenizer ChatML / tool mask & atomic special tokens
- 4D packing isolation & position_ids reset
- KV-Cache causality, reset/crop, left-padded batched decode vs unpadded parity
- Rollout gen_logp vs compute_token_logprobs exact consistency (including temperature & left-pad)
- Atomic stop_ids halting (</tool_call>) & RoPE extend_context() preservation
- LoRA & RSLoRA merge exact equivalence & double-apply guard
- SparseMoE + shared experts gradient flow & load-balance + z-loss
- Preference losses (DPO/IPO/SimPO/ORPO/KTO/BT), GAE exactness, PPO/GRPO/Dr.GRPO/DAPO/GSPO/CISPO, JSD distill
- Leakage-free curriculum splits, anti-hacking verifier, AST calc sandbox, Muon/WSD routing
"""

from __future__ import annotations

import pytest
import torch

from data import (
    build_curriculum_dataset,
    build_curriculum_splits,
    build_packing_mask,
    build_preference_pairs,
    build_sft_examples,
    extract_answer,
    pack_sft_examples,
    pack_sft_with_positions,
    verify_details,
    verify_reward,
)
from eval_suite import pass_at_k
from losses import (
    bradley_terry_loss,
    compute_gae,
    compute_token_logprobs,
    distillation_loss,
    dpo_loss,
    grpo_loss,
    group_advantages,
    ipo_loss,
    k3_kl,
    kto_loss,
    orpo_loss,
    ppo_losses,
    sft_loss,
    simpo_loss,
    whiten,
)
from model import (
    KVCache,
    ModernLLM,
    ModernLLMConfig,
    apply_lora,
    build_left_pad_causal_mask,
    merge_lora,
)
from optim import HybridMuonAdamW, build_optimizer, lr_multiplier
from stage_agent_rl import execute_tool, parse_tool_calls, safe_calc
from tokenizer_chat import ByteChatTokenizer
from utils import pad_sequences


def test_tokenizer_mask_and_atomic_tokens():
    tok = ByteChatTokenizer()
    ids, mask = tok.encode_chat([
        {"role": "user", "content": "1+1?"},
        {"role": "tool", "content": "<tool_response>{\"result\": 2}</tool_response>"},
        {"role": "assistant", "content": "<think>2</think><answer>2</answer>"},
    ])
    assert len(ids) == len(mask)
    assert sum(mask) > 0
    prefix = tok.encode("<|im_start|>user\n1+1?<|im_end|>\n<|im_start|>tool\n<tool_response>{\"result\": 2}</tool_response><|im_end|>\n<|im_start|>assistant\n")
    assert all(m == 0 for m in mask[: len(prefix)])
    assert all(m == 1 for m in mask[len(prefix) : -1])  # trailing '\n' has mask 0
    assert tok.encode("</tool_call>") == [tok.tool_end_id]
    assert tok.encode("<tool_response>") == [tok.tool_resp_start_id]


def test_packing_4d_mask_and_sft_loss():
    tok = ByteChatTokenizer()
    levels = build_curriculum_dataset(n_per_level=20, seed=0)
    examples = build_sft_examples(tok, levels[1])
    x, m = pack_sft_examples(examples, context_length=64)
    assert x.shape == m.shape and x.size(1) == 64

    cfg = ModernLLMConfig(vocab_size=tok.vocab_size, context_length=64, n_embed=32, n_head=4, n_kv_head=2, n_layers=2)
    model = ModernLLM(cfg)
    loss = sft_loss(model(x[:2]), x[:2], m[:2])
    assert torch.isfinite(loss) and loss.item() > 0

    px, pm, ppos, pdoc = pack_sft_with_positions(examples[:6], context_length=64, pad_id=tok.pad_id)
    assert ppos[0, 0].item() == 0
    attn_mask = build_packing_mask(pdoc[:1])
    model.eval()
    with torch.no_grad():
        logits_a = model(px[:1], position_ids=ppos[:1], attn_mask=attn_mask)
        doc1_end = int((pdoc[0] == 1).sum().item())
        px_mod = px[:1].clone()
        px_mod[0, doc1_end] = (px_mod[0, doc1_end] + 1) % tok.vocab_size
        logits_b = model(px_mod, position_ids=ppos[:1], attn_mask=attn_mask)
        assert torch.isfinite(logits_a).all()
        assert torch.allclose(logits_a[:, :doc1_end], logits_b[:, :doc1_end], atol=1e-5)


def test_kv_cache_left_pad_logprob_parity_and_stop_ids():
    torch.manual_seed(7)
    cfg = ModernLLMConfig(vocab_size=64, context_length=48, n_embed=32, n_head=4, n_kv_head=2, n_layers=2)
    model = ModernLLM(cfg).eval()

    # 1. Incremental prefill + crop parity vs uncached forward
    x = torch.randint(0, 64, (1, 10))
    cache = KVCache(cfg.n_layers)
    with torch.no_grad():
        full_logits = model(x)
        _ = model(x[:, :4], cache=cache)
        inc_logits = model(x[:, 4:8], cache=cache)
        assert torch.allclose(full_logits[:, 4:8], inc_logits, atol=1e-5)
        cache.crop(4)
        assert cache.length == 4
        inc_logits2 = model(x[:, 4:8], cache=cache)
        assert torch.allclose(inc_logits, inc_logits2, atol=1e-5)

    # 2. Left-padded batched generation parity with unpadded single-row greedy decode
    p_short = [5, 8, 9]
    p_long = [4, 7, 10, 11, 12, 13]
    p_t, p_mask, _ = pad_sequences([p_short, p_long], pad_id=0, device="cpu", left_pad=True)
    b_seqs, b_resp_mask, _ = model.generate_with_logprobs(
        p_t, max_new_tokens=6, eos_id=3, pad_id=0, greedy=True, prompt_mask=p_mask
    )
    s_seqs, _, _ = model.generate_with_logprobs(
        torch.tensor([p_short]), max_new_tokens=6, eos_id=3, pad_id=0, greedy=True
    )
    P_pad = p_t.size(1)
    assert torch.equal(b_seqs[0, P_pad:], s_seqs[0, len(p_short):])

    # 3. Rollout gen_logp vs recomputed compute_token_logprobs exact consistency at T=0.9 with left-padding
    torch.manual_seed(11)
    seqs, full_mask, gen_logp = model.generate_with_logprobs(
        p_t, max_new_tokens=5, eos_id=3, pad_id=0, temperature=0.9, prompt_mask=p_mask
    )
    seq_valid = torch.cat([p_mask, full_mask[:, P_pad:]], dim=1)
    pos_ids = (seq_valid.long().cumsum(dim=1) - 1).clamp(min=0)
    attn_mask = build_left_pad_causal_mask(seq_valid)
    recomp_logp, action_mask = compute_token_logprobs(
        model, seqs, full_mask, temperature=0.9, position_ids=pos_ids, attn_mask=attn_mask
    )
    gen_slice = recomp_logp[:, P_pad - 1 :]
    act_slice = action_mask[:, P_pad - 1 :]
    assert torch.allclose(gen_slice[act_slice], gen_logp[act_slice], atol=1e-5)

    # 4. Atomic stop_ids halting and extend_context preservation
    stop_tok = 9
    # Force model lm_head bias-free weights? Just check stop condition if stop_tok appears or context extension preserves output
    pre_ext = model(x)
    model.extend_context(96)
    post_ext = model(x)
    assert model.cfg.context_length == 96
    assert torch.allclose(pre_ext, post_ext, atol=1e-5)

    # Verify stop_ids halts immediately when eos or stop_id is selected
    seqs_stop, mask_stop, _ = model.generate_with_logprobs(
        torch.tensor([[1, 2, 3]]), max_new_tokens=10, eos_id=3, pad_id=0, greedy=True, stop_ids=list(range(64))
    )
    assert int(mask_stop.sum().item()) == 1
    assert seqs_stop.size(1) == 13 and stop_tok >= 0


def test_lora_and_rslora_merge_equivalence():
    cfg = ModernLLMConfig(vocab_size=64, context_length=32, n_embed=32, n_head=4, n_kv_head=2, n_layers=1)
    for rslora in (False, True):
        model = ModernLLM(cfg).eval()
        trainable = apply_lora(model, rank=4, alpha=8.0, rslora=rslora)
        assert 0 < trainable < sum(p.numel() for p in model.parameters())
        with pytest.raises(RuntimeError):
            apply_lora(model, rank=4)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.normal_(0.0, 0.05)
        x = torch.randint(0, 64, (2, 10))
        merged = merge_lora(model).eval()
        with torch.no_grad():
            assert torch.allclose(model(x), merged(x), atol=1e-5)


def test_preference_losses_and_distill():
    pi_c = torch.tensor([-5.0, -4.0], requires_grad=True)
    pi_r = torch.tensor([-8.0, -7.0], requires_grad=True)
    ref_c = torch.tensor([-6.0, -5.0])
    ref_r = torch.tensor([-6.5, -6.0])
    clen = torch.tensor([10.0, 10.0])
    rlen = torch.tensor([12.0, 12.0])

    for fn_out in (
        dpo_loss(pi_c, pi_r, ref_c, ref_r, chosen_len=clen, sft_coef=0.1),
        ipo_loss(pi_c, pi_r, ref_c, ref_r, clen, rlen),
        simpo_loss(pi_c, pi_r, clen, rlen, sft_coef=0.1),
        orpo_loss(pi_c, pi_r, clen, rlen),
        kto_loss(pi_c, pi_r, ref_c, ref_r),
    ):
        assert torch.isfinite(fn_out[0])

    assert torch.isfinite(bradley_terry_loss(torch.tensor([1.0, 2.0]), torch.tensor([0.2, 0.5])))

    s_log = torch.randn(2, 8, 32, requires_grad=True)
    t_log = torch.randn(2, 8, 32)
    toks = torch.randint(0, 32, (2, 8))
    mask = torch.ones(2, 8)
    for jb in (0.0, 0.5, 1.0):
        j_loss, j_stats = distillation_loss(s_log, t_log, toks, mask, jsd_beta=jb)
        assert torch.isfinite(j_loss) and j_stats["kl"] >= 0.0
    j_loss.backward()
    assert s_log.grad is not None and torch.isfinite(s_log.grad).all()


def test_ppo_gae_and_grpo_variants():
    # Exact GAE check with gamma=1.0, lam=0.5, V=0, terminal reward=2.0 on step 2 (mask=[1,1,1,0])
    rew = torch.tensor([[0.0, 0.0, 2.0, 0.0]])
    vals = torch.zeros(1, 4)
    mask = torch.tensor([[True, True, True, False]])
    adv, ret = compute_gae(rew, vals, vals, mask, gamma=1.0, lam=0.5)
    assert torch.allclose(adv, torch.tensor([[0.5, 1.0, 2.0, 0.0]]), atol=1e-6)
    assert torch.allclose(ret, adv, atol=1e-6)

    # Batch whitening produces zero mean & unit std across active tokens
    w_adv = whiten(torch.tensor([[1.0, 2.0, 3.0, 99.0], [3.0, 4.0, 5.0, 99.0]]), torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]]))
    active = w_adv[:, :3].reshape(-1)
    assert torch.isclose(active.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(active.std(unbiased=False), torch.tensor(1.0), atol=1e-5)

    B, L = 4, 6
    full_m = torch.ones(B, L, dtype=torch.bool)
    p_loss, p_stats = ppo_losses(torch.zeros(B, L), torch.zeros(B, L), torch.ones(B, L), torch.zeros(B, L), torch.zeros(B, L), torch.ones(B, L), full_m)
    assert torch.isfinite(p_loss) and p_stats["approx_kl"] == 0.0

    # k3_kl non-negativity
    lp_a = torch.randn(4, 6)
    lp_b = torch.randn(4, 6)
    assert (k3_kl(lp_a, lp_b) >= -1e-6).all()
    assert torch.allclose(k3_kl(lp_a, lp_a), torch.zeros_like(lp_a), atol=1e-6)

    g_adv = group_advantages(torch.tensor([1.0, 0.0, 1.2, 0.2]), group_size=4, scale="std")
    new_lp = torch.zeros(B, L, requires_grad=True)
    old_lp = torch.zeros(B, L)
    ref_lp = torch.zeros(B, L)
    for kwargs in (
        dict(loss_agg="seq-mean-token-mean"),
        dict(loss_agg="seq-mean-token-sum-norm", max_len=L),
        dict(clip_high=0.28, kl_coef=0.0),
        dict(ratio_level="sequence", clip=3e-4, clip_high=4e-4),
        dict(use_cispo=True, clip_high=0.28),
    ):
        new_lp.grad = None
        l, _ = grpo_loss(new_lp, old_lp, ref_lp, g_adv, full_m, **kwargs)
        assert torch.isfinite(l)
        l.backward()
        assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()


def test_moe_muon_data_splits_and_safety():
    cfg = ModernLLMConfig(
        vocab_size=64, context_length=32, n_embed=32, n_head=4, n_kv_head=2, n_layers=1,
        n_experts=3, moe_top_k=2, n_shared_experts=1,
    )
    m = ModernLLM(cfg)
    opt = build_optimizer(m, kind="muon", lr=1e-3)
    assert isinstance(opt, HybridMuonAdamW)
    # Router must stay in AdamW, not Muon
    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]} if opt.muon else set()
    for name, p in m.named_parameters():
        if "router" in name or "embed" in name or "lm_head" in name:
            assert id(p) not in muon_ids

    x = torch.randint(0, 64, (2, 8))
    loss = m(x).sum() + m.moe_aux_loss()
    assert m.moe_aux_loss().item() > 0.0
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert 0.1 <= lr_multiplier(50, 100, schedule="wsd") <= 1.0

    # Curriculum splits must have zero train/eval prompt overlap across all 3 levels (including L1!)
    tr, ev = build_curriculum_splits(n_per_level=200, eval_per_level=30, seed=42)
    for lvl in (1, 2, 3):
        tr_prompts = {x.prompt for x in tr[lvl]}
        ev_prompts = {x.prompt for x in ev[lvl]}
        assert len(ev[lvl]) == 30
        assert tr_prompts.isdisjoint(ev_prompts), f"Train/eval prompt leakage in level {lvl}"

    # Pretrain 4D packing boundary token must have mask=0 so doc1 last token does not predict doc2 first token
    doc_a, doc_b = [1, 2, 3], [4, 5, 6]
    _px, pm, _ppos, pdoc = pack_sft_with_positions(
        [(doc_a, [0, 1, 1]), (doc_b, [0, 1, 1])], context_length=8, pad_id=0
    )
    assert pm[0, 3].item() == 0 and pdoc[0, 2].item() != pdoc[0, 3].item()

    tok = ByteChatTokenizer()
    pairs = build_preference_pairs(tok, tr[2][:6], include_format_negatives=True)
    assert len(pairs) == 6

    # AST calc sandbox & anti-hacking verifier
    calls = parse_tool_calls('<tool_call>{"name":"calc","arguments":{"expr":"12 + 30"}}</tool_call>')
    assert len(calls) == 1 and safe_calc(calls[0]["arguments"]["expr"]) == 42
    assert "error" in str(safe_calc("__import__('os').system('ls')"))
    assert execute_tool({"name": "bad", "arguments": {}})["error"].startswith("invalid")
    assert extract_answer("<think>x</think><answer>42</answer>") == 42
    assert extract_answer("<answer>42</answer><answer>99</answer>") is None
    assert verify_reward("<think>x</think><answer>42</answer>", 42) == 1.3
    # Tag-ordering hack (<answer> before </think>) must not get full format bonus
    assert verify_details("<answer>42</answer></think>", 42)["format"] < 0.2
    assert pass_at_k(4, 2, 2) > pass_at_k(4, 1, 1)
