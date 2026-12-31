"""
Agent ReAct 循环与 Tool Calling 工具调度面试裸代码

覆盖高频考点：
1. 工具注册与 JSON Schema 参数约束
2. 结构化工具调用解析 (Thought -> Action -> Action Input -> Observation)
3. Agent 运行闭环：最大步数防死循环 (max_steps)、工具异常兜底转成 Observation 让模型自纠错
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    required_args: tuple[str, ...]
    fn: Callable[..., Any]


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, name: str, description: str, required_args: tuple[str, ...], fn: Callable[..., Any]) -> None:
        self._tools[name] = ToolSpec(name=name, description=description, required_args=required_args, fn=fn)

    def execute(self, name: str, args: dict[str, Any]) -> str:
        if name not in self._tools:
            return f"Error: unknown tool '{name}'"
        spec = self._tools[name]
        missing = [k for k in spec.required_args if k not in args]
        if missing:
            return f"Error: missing required args {missing} for tool '{name}'"
        try:
            return str(spec.fn(**args))
        except Exception as exc:
            return f"Error: tool '{name}' failed with {exc}"


def parse_react_output(text: str) -> tuple[str, Any]:
    """解析模型输出：命中 Action 返回 ('tool', (name, args))，命中 Final Answer 返回 ('final', answer)。"""
    action_match = re.search(r"Action:\s*([\w.-]+)\s*\nAction Input:\s*", text)
    if action_match:
        tool_name = action_match.group(1).strip()
        try:
            # raw_decode 天然支持任意深度嵌套 JSON，避免 \{.*?\} 提前截断
            args, _end = json.JSONDecoder().raw_decode(text[action_match.end():].lstrip())
        except json.JSONDecodeError as exc:
            return "parse_error", f"Invalid JSON in Action Input: {exc}"
        if not isinstance(args, dict):
            return "parse_error", "Action Input must be a JSON object."
        return "tool", (tool_name, args)

    final_match = re.search(r"^Final Answer:\s*(.+)$", text, flags=re.DOTALL | re.MULTILINE)
    if final_match:
        return "final", final_match.group(1).strip()
    return "parse_error", "Format must include Action + JSON Action Input or Final Answer."


def run_react_loop(
    llm_step_fn: Callable[[list[dict[str, str]]], str],
    registry: ToolRegistry,
    user_query: str,
    max_steps: int = 5,
) -> dict[str, Any]:
    """确定性 ReAct 执行闭环，返回最终答案、轨迹历史与终止原因。"""
    messages = [{"role": "user", "content": user_query}]
    trace = []

    for step in range(max_steps):
        model_text = llm_step_fn(messages)
        messages.append({"role": "assistant", "content": model_text})
        kind, payload = parse_react_output(model_text)

        if kind == "final":
            return {"answer": payload, "steps": step + 1, "reason": "finished", "trace": trace}

        if kind == "parse_error":
            obs = f"Observation: {payload}"
            trace.append({"step": step, "error": payload})
        else:
            tool_name, args = payload
            result = registry.execute(tool_name, args)
            obs = f"Observation: {result}"
            trace.append({"step": step, "tool": tool_name, "args": args, "observation": result})

        messages.append({"role": "tool", "content": obs})

    return {"answer": None, "steps": max_steps, "reason": "max_steps_exceeded", "trace": trace}


if __name__ == "__main__":
    registry = ToolRegistry()
    registry.register("calc_kv_mb", "估算 KV Cache 显存(MB)", ("layers", "seq_len"), lambda layers, seq_len: layers * seq_len * 0.5)

    # 模拟一个先调错参数、再根据 Observation 自纠错、最后输出 Final Answer 的 LLM
    scripted_outputs = [
        'Thought: 先调用工具\nAction: calc_kv_mb\nAction Input: {"layers": 32}',
        'Thought: 补全 seq_len 参数\nAction: calc_kv_mb\nAction Input: {"layers": 32, "seq_len": 1024}',
        'Thought: 已拿到结果\nFinal Answer: 需要 16384.0 MB。',
    ]
    idx = {"i": 0}

    def mock_llm(_messages):
        out = scripted_outputs[idx["i"]]
        idx["i"] += 1
        return out

    res = run_react_loop(mock_llm, registry, "计算 32 层 1024 长度 KV 占用", max_steps=5)
    assert res["reason"] == "finished" and res["steps"] == 3
    assert "16384.0" in res["answer"]
    assert "missing required args" in res["trace"][0]["observation"]
    print("all Agent ReAct and tool use checks passed")
