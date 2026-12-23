"""课程共用的消息格式、数据检查和分词。"""

import json
import math
from pathlib import Path

import jsonschema

DATA = Path(__file__).resolve().parents[1] / "data"


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 键重复")
    return obj


def finite(s):
    x = float(s)
    if not math.isfinite(x):
        raise ValueError("非有限数值")
    return x


def loads(s):
    return json.loads(s, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


TOOLS = loads((DATA / "tools.json").read_text(encoding="utf8"))
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
LIMIT = 1536


def read(split):
    return [
        loads(s) for s in (DATA / (split + ".jsonl")).read_text(encoding="utf8").splitlines()
    ]


def check_call(c):
    if (
        not isinstance(c, dict)
        or set(c) != {"name", "arguments"}
        or not isinstance(c["name"], str)
    ):
        raise ValueError("调用结构不对")
    if c["name"] not in SCHEMAS:
        raise ValueError("未知工具")
    jsonschema.validate(c["arguments"], SCHEMAS[c["name"]])


def check_messages(messages):
    for msg in messages:
        if msg["role"] == "tool":
            loads(msg["content"])
        if msg["role"] == "assistant" and not (msg["content"].strip() or msg.get("tool_calls")):
            raise ValueError("空回答")
        for call in msg.get("tool_calls", []):
            check_call(call["function"])


def check_rejected(msg):
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        raise ValueError("负例角色必须为 assistant")
    calls = msg.get("tool_calls") or []
    if not (isinstance(msg.get("content"), str) and msg["content"].strip() or calls):
        raise ValueError("负例为空回答")
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if (
            not isinstance(fn, dict)
            or set(fn) != {"name", "arguments"}
            or not isinstance(fn["name"], str)
            or not isinstance(fn["arguments"], dict)
        ):
            raise ValueError("负例调用外层结构不对")


def check_split(task, part):
    prompts = set()
    for row in read(task + "_" + part):
        if task == "sft":
            messages = row["messages"]
        else:
            win, lose = row["chosen"], row["rejected"]
            if win == lose or len(win) != 1 or len(lose) != 1:
                raise ValueError("偏好对无效")
            check_rejected(lose[0])
            messages = row["prompt"] + win
        question = messages[0]["content"]
        if not question.strip() or question in prompts or messages[-1]["role"] != "assistant":
            raise ValueError(f"请求为空、重复或末轮角色错误：{question}")
        check_messages(messages)
        prompts.add(question)
    print(task, part, len(prompts))
    return prompts


def check_cases(part, seen):
    ids = set()
    for case in read(part):
        if case["id"] in ids or case["prompt"] in seen:
            raise ValueError("题目重复")
        ids.add(case["id"])
        seen.add(case["prompt"])
        for step in case["steps"]:
            for call in step["calls"]:
                check_call(call)
    print(part, len(ids))


def check_data():
    seen = set()
    for part in ("train", "val"):
        group = check_split("sft", part) | check_split("dpo", part)
        if group & seen:
            raise ValueError("跨集合重复")
        seen.update(group)
    check_cases("mine", seen)
    check_cases("test", seen)


def render(tok, messages, generate):
    return tok.apply_chat_template(
        messages,
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=generate,
        enable_thinking=False,
    )


def split_turn(tok, history, reply):
    # 每个助手回合单独渲染。历史回合的空思考前缀可能与最后一轮不同。
    prefix = render(tok, history, True)
    full = render(tok, history + [reply], False).removesuffix("\n")
    if not full.startswith(prefix) or not full.endswith(tok.eos_token):
        raise ValueError("请核对 Qwen3 模板的助手前缀和结束符")
    answer = full[len(prefix) :]
    a = tok.encode(prefix, add_special_tokens=False)
    b = tok.encode(answer, add_special_tokens=False)
    if (
        a + b != tok.encode(full, add_special_tokens=False)
        or len(b) < 2
        or b[-1] != tok.eos_token_id
    ):
        raise ValueError("分词边界不一致或缺少回答")
    if len(a) + len(b) > LIMIT:
        raise ValueError("超长样本，先检查消息长度，禁止静默截断")
    return prefix, answer, a, b


def supervised(tok, split):
    rows = []
    for item in read(split):
        msgs = item["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                _, _, a, b = split_turn(tok, msgs[:i], m)
                rows.append(
                    {
                        "input_ids": a + b,
                        "attention_mask": [1] * (len(a) + len(b)),
                        "labels": [-100] * len(a) + b,
                    }
                )
    return rows


def preferences(tok, split):
    rows = []
    for r in read(split):
        p, pos, a, b = split_turn(tok, r["prompt"], r["chosen"][0])
        q, neg, c, d = split_turn(tok, r["prompt"], r["rejected"][0])
        if p != q or a != c or b == d:
            raise ValueError("偏好对前缀不一致，或正负例分词后相同")
        rows.append(
            {
                "prompt": p,
                "chosen": pos.removesuffix(tok.eos_token),
                "rejected": neg.removesuffix(tok.eos_token),
            }
        )
    return rows


if __name__ == "__main__":
    check_data()
