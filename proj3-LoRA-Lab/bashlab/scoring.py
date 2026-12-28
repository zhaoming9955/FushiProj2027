"""两阶段评分：先检查 <tool_call> 协议，再进沙箱执行命令，最后按整题汇总。"""

from collections import Counter
import json
import re

from jsonschema import Draft202012Validator

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def make_validators(tools):
    """按工具 JSON Schema 构建参数校验器。"""
    validators = {}
    for tool in tools:
        fn = tool["function"]
        Draft202012Validator.check_schema(fn["parameters"])
        validators[fn["name"]] = Draft202012Validator(fn["parameters"])
    return validators


def unique_keys(pairs):
    """拒绝含重复键的 JSON，避免后面的键静默覆盖前面的键。"""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 中存在重复键")
    return obj


def parse_reply(reply, thinking=False):
    """解析模型单轮回复，返回 (action, call_obj)。

    action 为 "call"（合法单次调用）、"no_call"（普通自然语言）或 "invalid"（格式错误）。
    """
    if thinking:
        _, found_end, reply = reply.partition("</think>")
        if not found_end:
            return "invalid", None

    text = reply.strip()
    match = TOOL_CALL_RE.fullmatch(text)
    if not match:
        if not text or "tool_call" in text or text.startswith(("{", "[", "~~~", "```")):
            return "invalid", None
        return "no_call", None

    try:
        call = json.loads(match[1], object_pairs_hook=unique_keys)
    except ValueError:
        return "invalid", None

    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return "invalid", None
    if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
        return "invalid", None
    return "call", call


def score(case, result, validators, sandbox, thinking=False):
    """对单题回复做协议检查与沙箱执行评分。截断回复一律判错，不执行。"""
    action, call = parse_reply(result["reply"], thinking)
    if result["truncated"]:
        verdict = {"reason": "truncated"}
    elif action != "call":
        verdict = {"reason": "missed_call" if action == "no_call" else "invalid_format"}
    elif call["name"] != "bash":
        verdict = {"reason": "wrong_tool"}
    elif not validators["bash"].is_valid(call["arguments"]):
        verdict = {"reason": "invalid_arguments"}
    else:
        verdict = sandbox.grade(case, call["arguments"]["command"])

    return {"action": action, "parsed": call, **verdict, "passed": verdict["reason"] == "ok"}


def summarize(rows):
    """汇总整题通过率、各类别通过数、错误原因分布与生成速度。"""
    by_category = {}
    for row in rows:
        group = by_category.setdefault(row["category"], {"total": 0, "passed": 0})
        group["total"] += 1
        group["passed"] += int(row["passed"])

    passed = sum(row["passed"] for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    tokens = sum(row["output_tokens"] for row in rows)

    return {
        "total": len(rows),
        "passed": passed,
        "task_accuracy": passed / len(rows),
        "by_category": by_category,
        "valid_calls": sum("runs" in row for row in rows),
        "reasons": dict(Counter(row["reason"] for row in rows)),
        "mean_generation_seconds": round(seconds / len(rows), 3),
        "output_tokens_per_second": round(tokens / seconds, 2) if seconds else None,
    }
