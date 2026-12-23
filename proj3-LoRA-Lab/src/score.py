"""每题只解析本轮新生成的文本。读写工具都由固定测试回执模拟。"""

import re
from collections import Counter

from jsonschema import ValidationError

from common import check_call, loads

TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse(text):
    text = text.strip()
    if not text or any(
        k in text for k in ("<tool_response", "</tool_response", "<think", "</think", "<|")
    ):
        raise ValueError("空答、额外角色或伪造回执")
    if not text.startswith("<tool_call>"):
        if "<tool" in text or "</tool" in text or text.startswith(("{", "[", "`" * 3)):
            raise ValueError("工具格式错误")
        return []
    calls = []
    while text:
        m = TAG.match(text)
        if not m:
            raise ValueError("调用未闭合或混入其他文字")
        call = loads(m[1])
        if (
            not isinstance(call, dict)
            or set(call) != {"name", "arguments"}
            or not isinstance(call["name"], str)
        ):
            raise ValueError("调用字段不对")
        calls.append(call)
        text = text[m.end() :].strip()
    return calls


def valid(c):
    try:
        check_call(c)
        return True
    except (ValueError, ValidationError):
        return False


def f1(hits, gold, pred):
    return 2 * hits / (len(gold) + len(pred)) if gold or pred else None


def turn_reason(case, index, calls, text):
    if index >= len(case["steps"]) + bool(case["answers"]):
        return "extra_turn"
    if not all(map(valid, calls)):
        return "schema"
    if index < len(case["steps"]):
        expected = case["steps"][index]["calls"]
        return "ok" if same(calls, expected) else "wrong_step"
    if calls:
        return "unexpected_call"
    return "ok" if text.strip() in case["answers"] else "review_text"


def trace_turns(case, turns):
    actual, reason, answer = [], "ok", ""
    first_call, call_rounds = False, 0
    for index, turn in enumerate(turns):
        if not turn["stopped"]:
            reason = "no_stop"
            break
        try:
            calls = parse(turn["text"])
        except ValueError:
            reason = "format"
            break
        if index == 0:
            first_call = bool(calls)
        if index < len(case["steps"]) and calls:
            call_rounds += 1
        actual.extend(calls)
        reason = turn_reason(case, index, calls, turn["text"])
        if index == len(case["steps"]) and reason not in (
            "extra_turn",
            "schema",
            "unexpected_call",
        ):
            answer = turn["text"].strip()
        if reason != "ok":
            break
    if reason == "ok" and len(turns) != len(case["steps"]) + bool(case["answers"]):
        reason = "missing_turn"
    return actual, reason, answer, first_call, call_rounds


def matching_calls(pred, gold):
    left = gold.copy()
    for call in pred:
        if valid(call) and call in left:
            left.remove(call)
    return len(gold) - len(left)


def same(pred, gold):
    return len(pred) == len(gold) == matching_calls(pred, gold)


def grade(case, turns):
    gold = [c for step in case["steps"] for c in step["calls"]]
    actual, reason, answer, first_call, call_rounds = trace_turns(case, turns)
    predicted_names = Counter(c["name"] for c in actual)
    gold_names = Counter(c["name"] for c in gold)
    hits = sum((predicted_names & gold_names).values())
    ok_format = reason not in ("format", "no_stop")
    return {
        "id": case["id"],
        "kind": case["kind"],
        "success": reason == "ok",
        "reason": reason,
        "format_ok": ok_format and bool(turns) and call_rounds == len(case["steps"]),
        "name_f1": f1(hits, gold, actual),
        "args_f1": f1(matching_calls(actual, gold), gold, actual),
        "first_call": first_call,
        "answer": answer,
    }


def check_run(cases, records, stage, settings):
    if len(records) != len(cases):
        raise ValueError("题数不同")
    for c, r in zip(cases, records):
        if r["stage"] != stage or r["id"] != c["id"] or r["gold"] != c:
            raise ValueError("阶段、题号、顺序或题目版本不一致")
        if r["settings"] != settings:
            raise ValueError("生成设置不同")


def summary(cases, records):
    index = {r["id"]: r for r in records}
    if (
        len(index) != len(records)
        or set(index) != {c["id"] for c in cases}
        or len(cases) != len(index)
    ):
        raise ValueError("缺题、重复或额外 ID")
    results = [grade(c, index[c["id"]]["turns"]) for c in cases]
    calling = [r for c, r in zip(cases, results) if c["steps"]]
    print_metrics(results, calling)
    return results


def print_metrics(results, calling):
    if calling:
        for field in ("format_ok", "name_f1", "args_f1"):
            print(
                field,
                round(sum(r[field] for r in calling) / len(calling), 4),
                "n",
                len(calling),
            )
        print("首轮未产生可解析调用", sum(not r["first_call"] for r in calling), "/", len(calling))
    knowledge = [r for r in results if r["kind"] == "answer"]
    if knowledge:
        print("知识题首轮误调", sum(r["first_call"] for r in knowledge), "/", len(knowledge))
    print("whole", sum(r["success"] for r in results), "/", len(results))
    for k in sorted({r["kind"] for r in results}):
        group = [r for r in results if r["kind"] == k]
        print(k, sum(r["success"] for r in group), "/", len(group))
    print("需复核措辞", [r["id"] for r in results if r["reason"] == "review_text"])
