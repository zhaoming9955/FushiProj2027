"""Agent 核心循环：负责向模型提问、执行工具调用、回传结果并控制最大轮数。"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from .tools_shell import Tool

DEFAULT_SYSTEM_PROMPT = (
    "你是一个务实的终端编程助手。按需调用工具收集证据、修改文件并运行测试，严格依据真实工具输出汇报结果。"
)


def execute_tool_call(
    call: dict[str, Any],
    tools: dict[str, Tool],
    turn: int,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    执行单次工具调用。
    无论 JSON 解析失败、工具不存在还是工具内部报错，都包装成 tool 消息回传给模型，
    让模型看到错误信息后自行修正，而不是直接让程序崩溃。
    """
    call_id = call.get("id", "")
    fn = call.get("function") or {}
    name = fn.get("name", "")
    raw_args = fn.get("arguments") or "{}"

    started = time.perf_counter()
    if on_event:
        on_event({"kind": "tool.start", "turn": turn, "name": name, "id": call_id, "arguments": raw_args})

    error = False
    try:
        tool = tools.get(name)
        if tool is None:
            raise ValueError(f"未注册的工具：{name}")
        parsed_args = json.loads(raw_args)
        if not isinstance(parsed_args, dict):
            raise ValueError("工具参数必须是 JSON 对象")
        output = tool.run(parsed_args)
    except Exception as exc:  # noqa: BLE001
        error = True
        output = f"错误：{exc}"

    ms = round((time.perf_counter() - started) * 1000)
    if on_event:
        on_event({"kind": "tool.end", "turn": turn, "name": name, "id": call_id, "error": error, "ms": ms})

    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": output,
    }


def run_agent(
    llm: Any,
    prompt: str,
    tools: dict[str, Tool],
    history: list[dict[str, Any]] | None = None,
    system: str = DEFAULT_SYSTEM_PROMPT,
    max_turns: int = 12,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_batch: Callable[[list[dict[str, Any]]], None] | None = None,
    prepare_messages: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """
    Agent 核心循环：
    1. 提交用户输入；
    2. 最多循环 max_turns 轮：准备上下文 -> 问模型 -> 若无 tool_calls 则结束；
    3. 若有 tool_calls，依次执行并将助手消息与全部工具结果打包成同一批次提交。
    """
    messages: list[dict[str, Any]] = list(history or [])
    tool_schemas = [tool.to_openai_schema() for tool in tools.values()]

    def commit_batch(batch: list[dict[str, Any]]) -> None:
        if on_batch:
            on_batch(batch)
        messages.extend(batch)

    try:
        commit_batch([{"role": "user", "content": prompt}])

        for turn in range(1, max_turns + 1):
            visible = prepare_messages(list(messages)) if prepare_messages else list(messages)
            if on_event:
                on_event({"kind": "turn.start", "turn": turn, "messages": visible})

            on_text = (
                (lambda chunk: on_event({"kind": "text.delta", "turn": turn, "text": chunk}))
                if on_event
                else None
            )
            reply = llm.complete(system=system, messages=visible, tools=tool_schemas, on_text=on_text)
            calls = reply.get("tool_calls") or []

            if not calls:
                commit_batch([reply])
                if on_event:
                    on_event({"kind": "run.end", "status": "complete"})
                return {"status": "complete", "text": reply.get("content", ""), "messages": messages}

            batch: list[dict[str, Any]] = [reply]
            for call in calls:
                batch.append(execute_tool_call(call, tools, turn, on_event))
            commit_batch(batch)

        if on_event:
            on_event({"kind": "run.end", "status": "limit"})
        return {"status": "limit", "text": "达到最大模型思考轮数上限", "messages": messages}
    except Exception as exc:  # noqa: BLE001
        if on_event:
            on_event({"kind": "run.end", "status": "error", "error": str(exc)})
        return {"status": "error", "text": str(exc), "messages": messages}
