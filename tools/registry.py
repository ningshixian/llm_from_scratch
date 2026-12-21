"""Registry of high-frequency LLM whiteboard interview drill problems."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DrillProblem:
    id: str
    domain: str
    title: str
    reference_path: str
    template_path: str
    test_path: str


PROBLEMS: tuple[DrillProblem, ...] = (
    DrillProblem(
        id="rmsnorm",
        domain="01_primitives",
        title="LayerNorm & RMSNorm",
        reference_path="02_whiteboard/01_primitives/02_layernorm_and_rmsnorm.py",
        template_path="03_drill/templates/rmsnorm.py",
        test_path="03_drill/tests/test_rmsnorm.py",
    ),
    DrillProblem(
        id="swiglu",
        domain="01_primitives",
        title="SwiGLU Feed-Forward",
        reference_path="02_whiteboard/01_primitives/01_swiglu.py",
        template_path="03_drill/templates/swiglu.py",
        test_path="03_drill/tests/test_swiglu.py",
    ),
    DrillProblem(
        id="rope",
        domain="01_primitives",
        title="RoPE (rotate_half)",
        reference_path="02_whiteboard/01_primitives/05_rope_rotate_half.py",
        template_path="03_drill/templates/rope.py",
        test_path="03_drill/tests/test_rope.py",
    ),
    DrillProblem(
        id="bpe",
        domain="01_primitives",
        title="Minimal BPE Tokenizer",
        reference_path="02_whiteboard/01_primitives/06_bpe_minimal.py",
        template_path="03_drill/templates/bpe.py",
        test_path="03_drill/tests/test_bpe.py",
    ),
    DrillProblem(
        id="gqa",
        domain="02_attention_arch",
        title="Grouped Query Attention (GQA)",
        reference_path="02_whiteboard/02_attention_arch/03_gqa.py",
        template_path="03_drill/templates/gqa.py",
        test_path="03_drill/tests/test_gqa.py",
    ),
    DrillProblem(
        id="mla",
        domain="02_attention_arch",
        title="MLA with RoPE & KV Cache",
        reference_path="02_whiteboard/02_attention_arch/05_mla_rope_kvcache.py",
        template_path="03_drill/templates/mla.py",
        test_path="03_drill/tests/test_mla.py",
    ),
    DrillProblem(
        id="flash_attn",
        domain="02_attention_arch",
        title="Online Softmax FlashAttention",
        reference_path="02_whiteboard/02_attention_arch/06_online_softmax_flash_attention.py",
        template_path="03_drill/templates/flash_attn.py",
        test_path="03_drill/tests/test_flash_attn.py",
    ),
    DrillProblem(
        id="moe_router",
        domain="02_attention_arch",
        title="Sparse MoE Top-K Router",
        reference_path="02_whiteboard/02_attention_arch/09_sparse_moe_topk_router.py",
        template_path="03_drill/templates/moe_router.py",
        test_path="03_drill/tests/test_moe_router.py",
    ),
    DrillProblem(
        id="lora",
        domain="03_posttrain_rl",
        title="LoRA Linear & Weight Merge",
        reference_path="02_whiteboard/03_posttrain_rl/02_lora_and_weight_merge.py",
        template_path="03_drill/templates/lora.py",
        test_path="03_drill/tests/test_lora.py",
    ),
    DrillProblem(
        id="sft_packing",
        domain="03_posttrain_rl",
        title="SFT Packing 4D Causal Mask",
        reference_path="02_whiteboard/03_posttrain_rl/05_sft_packing_4d_mask.py",
        template_path="03_drill/templates/sft_packing.py",
        test_path="03_drill/tests/test_sft_packing.py",
    ),
    DrillProblem(
        id="dpo_simpo",
        domain="03_posttrain_rl",
        title="DPO Preference Loss",
        reference_path="02_whiteboard/03_posttrain_rl/09_dpo_loss.py",
        template_path="03_drill/templates/dpo_simpo.py",
        test_path="03_drill/tests/test_dpo_simpo.py",
    ),
    DrillProblem(
        id="ppo_gae",
        domain="03_posttrain_rl",
        title="PPO-Clip & GAE",
        reference_path="02_whiteboard/03_posttrain_rl/07_ppo_clip_gae.py",
        template_path="03_drill/templates/ppo_gae.py",
        test_path="03_drill/tests/test_ppo_gae.py",
    ),
    DrillProblem(
        id="grpo_dapo",
        domain="03_posttrain_rl",
        title="GRPO Group-Relative Loss",
        reference_path="02_whiteboard/03_posttrain_rl/11_grpo_loss.py",
        template_path="03_drill/templates/grpo_dapo.py",
        test_path="03_drill/tests/test_grpo_dapo.py",
    ),
    DrillProblem(
        id="kvcache_paged",
        domain="04_systems_serving",
        title="vLLM PagedAttention Block Manager",
        reference_path="02_whiteboard/04_systems_serving/03_vllm_paged_attention.py",
        template_path="03_drill/templates/kvcache_paged.py",
        test_path="03_drill/tests/test_kvcache_paged.py",
    ),
    DrillProblem(
        id="tp_megatron",
        domain="04_systems_serving",
        title="Megatron Tensor Parallelism",
        reference_path="02_whiteboard/04_systems_serving/09_tensor_parallel_megatron.py",
        template_path="03_drill/templates/tp_megatron.py",
        test_path="03_drill/tests/test_tp_megatron.py",
    ),
)

PROBLEM_MAP: dict[str, DrillProblem] = {p.id: p for p in PROBLEMS}
