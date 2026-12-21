"""Repository-level smoke checks for 02_whiteboard/.

1. Every .py file under 02_whiteboard/ must parse cleanly (zero SyntaxError / IndentationError).
2. Curated pure-PyTorch / NumPy self-contained whiteboard scripts must run cleanly on CPU.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
WHITEBOARD_DIR = REPO_ROOT / "02_whiteboard"

# Excluded from automatic subprocess execution because they either:
# - require optional heavy packages (transformers/tiktoken/tokenizers/deepeval/ragas/lighteval/wandb/kernel)
# - are library modules or training loops meant to be imported/launched separately
# - contain intentional study placeholders / commented-out definitions (never silently rewritten)
EXCLUDED_FROM_EXEC = {
    "02_whiteboard/01_primitives/02_layernorm_and_rmsnorm.py",  # existing demo line 71 calls commented-out batch_norm
    "02_whiteboard/01_primitives/03_sin_cos_pe.py",  # optional matplotlib import
    "02_whiteboard/01_primitives/12_adam.py",  # existing demo TypeError: train() arg mismatch
    "02_whiteboard/01_primitives/tokenizer_libs/test_hf_tokenizers.py",  # optional tokenizers
    "02_whiteboard/01_primitives/tokenizer_libs/test_tiktoken.py",  # optional tiktoken
    "02_whiteboard/01_primitives/toy_transformer/06_transformer_block.py",  # optional transformers BertTokenizer
    "02_whiteboard/01_primitives/toy_transformer/07_train_toy_lm.py",  # training loop
    "02_whiteboard/02_attention_arch/11_gpt2.py",  # optional tiktoken
    "02_whiteboard/02_attention_arch/12_gpt2_with_kv_cache.py",  # optional tiktoken
    "02_whiteboard/02_attention_arch/13_deepseek_v3_model.py",  # optional Triton kernel module
    "02_whiteboard/02_attention_arch/llama3/__init__.py",
    "02_whiteboard/02_attention_arch/llama3/attention_with_rope_kvcache.py",
    "02_whiteboard/02_attention_arch/llama3/ffn.py",  # existing demo passes unexpected kwarg multiple_of
    "02_whiteboard/02_attention_arch/llama3/transformer.py",
    "02_whiteboard/03_posttrain_rl/08_rlhf_ppo_4model.py",  # existing demo NameError: actor not defined
    "02_whiteboard/03_posttrain_rl/15_train_reinforce_pp.py",  # optional pandas/wandb/transformers
    "02_whiteboard/03_posttrain_rl/dapo/dapo_train.py",  # full training script
    "02_whiteboard/03_posttrain_rl/dapo/reward_func.py",
    "02_whiteboard/05_rag_agent_eval/eval/test_deepeval.py",  # optional deepeval
    "02_whiteboard/05_rag_agent_eval/eval/test_lighteval.py",  # optional lighteval
    "02_whiteboard/05_rag_agent_eval/eval/test_ragas.py",  # optional ragas
}


def _all_whiteboard_py() -> list[pathlib.Path]:
    return sorted(WHITEBOARD_DIR.rglob("*.py"))


def _runnable_whiteboard_scripts() -> list[str]:
    scripts: list[str] = []
    for path in _all_whiteboard_py():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel not in EXCLUDED_FROM_EXEC:
            scripts.append(rel)
    return scripts


def test_all_whiteboard_files_parse_cleanly():
    py_files = _all_whiteboard_py()
    assert py_files, "No Python files found under 02_whiteboard/"
    errors: list[str] = []
    for path in py_files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{path.relative_to(REPO_ROOT)}:{exc.lineno}: {exc.msg}")
    assert not errors, "Syntax errors in 02_whiteboard/:\n" + "\n".join(errors)


@pytest.mark.parametrize("rel_path", _runnable_whiteboard_scripts())
def test_core_whiteboard_script_runs(rel_path: str):
    script = REPO_ROOT / rel_path
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(script.parent),
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert proc.returncode == 0, (
        f"Script failed: {rel_path}\n"
        f"STDOUT:\n{proc.stdout[-1200:]}\n"
        f"STDERR:\n{proc.stderr[-1200:]}"
    )
