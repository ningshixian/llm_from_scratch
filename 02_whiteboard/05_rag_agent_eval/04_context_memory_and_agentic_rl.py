"""
Agent 上下文记忆管理与 Agentic RL 多轮轨迹归因面试裸代码

覆盖高频考点：
1. 上下文窗口管理: 保留 System Prompt + 最近 N 轮对话 + 超出预算的旧历史摘要折叠
2. 多轮 Agentic RL 轨迹掩码 (Loss / Action Mask):
   只对模型自主生成的 Thought/Action Token 置 1；User Prompt 与 Tool Observation 必须置 0
   （避免把外部工具返回的文本当作模型自身动作去强化或监督）
3. 终止 (terminated) vs 截断 (truncated) 与动作级折扣回报归因:
   G_t = r_t + γ * G_{t+1}，用于 Multi-Turn Agentic PPO / GRPO 训练
"""

import torch


def trim_context_messages(
    messages: list[dict[str, str]],
    max_chars: int,
    keep_recent: int = 2,
) -> list[dict[str, str]]:
    """保留首条 system 消息与最近 keep_recent 条消息，超出字符预算的早期消息压缩为摘要。"""
    if not messages:
        return []
    system_msgs = [m for m in messages[:1] if m["role"] == "system"]
    body = messages[len(system_msgs):]
    if sum(len(m["content"]) for m in messages) <= max_chars or len(body) <= keep_recent:
        return messages

    if keep_recent == 0:
        old_part, recent_part = body, []
    else:
        old_part = body[:-keep_recent]
        recent_part = body[-keep_recent:]
    summary = " | ".join(f"{m['role']}:{m['content'][:24]}" for m in old_part)
    summary_msg = {"role": "system", "content": f"[历史摘要] {summary}"}
    return system_msgs + [summary_msg] + recent_part


def build_agentic_action_mask(segments: list[tuple[str, list[int]]]) -> tuple[list[int], list[int]]:
    """构造多轮 Agent 轨迹的 token 序列与训练掩码。

    Args:
        segments: [(role, token_ids), ...]，role 取 'system' / 'user' / 'assistant' / 'tool'
    Returns:
        (token_ids, action_mask): 仅 'assistant' 动作段为 1，其余环境/工具观察段严格为 0
    """
    token_ids, action_mask = [], []
    for role, toks in segments:
        is_action = 1 if role == "assistant" else 0
        token_ids.extend(toks)
        action_mask.extend([is_action] * len(toks))
    return token_ids, action_mask


def compute_trajectory_returns(
    step_rewards: list[float],
    terminated: bool,
    bootstrap_value: float = 0.0,
    gamma: float = 0.99,
) -> list[float]:
    """计算多步 Agent 动作级折扣回报。

    关键区别：
    - 若自然终止 (terminated=True)，终态之后无未来价值 (next_val = 0)
    - 若因 max_steps 截断 (terminated=False)，需用 bootstrap_value 补全未来期望
    """
    running = 0.0 if terminated else bootstrap_value
    returns = [0.0] * len(step_rewards)
    for t in range(len(step_rewards) - 1, -1, -1):
        running = step_rewards[t] + gamma * running
        returns[t] = running
    return returns


if __name__ == "__main__":
    # 1. 上下文压缩验证
    msgs = [
        {"role": "system", "content": "You are an assistant."},
        {"role": "user", "content": "问题一" * 20},
        {"role": "assistant", "content": "回答一" * 20},
        {"role": "user", "content": "最新问题"},
        {"role": "assistant", "content": "最新回答"},
    ]
    trimmed = trim_context_messages(msgs, max_chars=80, keep_recent=2)
    assert trimmed[0]["role"] == "system" and "[历史摘要]" in trimmed[1]["content"]
    assert trimmed[-1]["content"] == "最新回答"

    # 2. 多轮轨迹 Action Mask 验证（严格排除 user 和 tool 观察）
    segs = [
        ("user", [1, 2]),
        ("assistant", [10, 11]),
        ("tool", [90, 91, 92]),
        ("assistant", [12, 13]),
    ]
    toks, mask = build_agentic_action_mask(segs)
    assert toks == [1, 2, 10, 11, 90, 91, 92, 12, 13]
    assert mask == [0, 0, 1, 1, 0, 0, 0, 1, 1]

    # 3. 折扣回报验证（自然终止 vs 截断 bootstrap）
    ret_term = compute_trajectory_returns([0.15, 0.95], terminated=True, bootstrap_value=0.5, gamma=0.5)
    assert torch.allclose(torch.tensor(ret_term), torch.tensor([0.625, 0.95]))
    ret_trunc = compute_trajectory_returns([0.15, 0.95], terminated=False, bootstrap_value=0.5, gamma=0.5)
    assert ret_trunc[1] > ret_term[1]
    print("all Agent memory and Agentic RL checks passed")
