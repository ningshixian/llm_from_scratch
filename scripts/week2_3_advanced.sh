#!/usr/bin/env bash
# Weeks 2-3: Knowledge Distillation (JSD) + Multi-Turn Agentic RL (CISPO) + Sparse MoE (Shared + Routed)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== [1/3] Teacher -> Student Knowledge Distillation (JSD beta=0.5) ==="
uv run python stage_distill.py --student_ckpt checkpoints/sft.pt --out_ckpt checkpoints/distill.pt --jsd_beta 0.5

echo "=== [2/3] Multi-Turn Agentic Tool-Use RL (CISPO) ==="
uv run python stage_agent_rl.py --algo cispo --out_ckpt checkpoints/agent_rl.pt

echo "=== [3/3] Sparse MoE (4 routed + 1 shared expert, top-2) Post-Training ==="
uv run python pipeline.py --n_experts 4 --n_shared_experts 1 --pref_algo simpo --rl_variant gspo
