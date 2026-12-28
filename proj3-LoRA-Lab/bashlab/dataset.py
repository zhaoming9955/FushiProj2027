"""题库加载：smoke 动态生成两组测试环境，full 或单专题直接读 data/benchmark/*.jsonl。"""

import json

from .model import ROOT, SMOKE
from .smoke import variants

FULL = ROOT / "data" / "benchmark"
SHARDS = {"reading": 160, "fields": 160, "ordering": 120, "workspace": 60}
SUITES = ("smoke", "full", *SHARDS)


def load_jsonl(path):
    """逐行读取 JSONL，出错时指出行号。"""
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 格式错误") from exc


def read_cases(suite="smoke"):
    """读取指定题库，返回题目字典列表。variants 只交给评分器，不放进提示词。"""
    if suite == "smoke":
        cases = list(load_jsonl(SMOKE / "cases.jsonl"))
        for case in cases:
            case["variants"] = [
                {"files": files, "expected": expected}
                for files, expected in variants(case["id"])
            ]
    elif suite == "full" or suite in SHARDS:
        shard_names = list(SHARDS) if suite == "full" else [suite]
        cases = []
        for name in shard_names:
            batch = list(load_jsonl(FULL / f"{name}.jsonl"))
            if len(batch) != SHARDS[name]:
                raise ValueError(f"{name} 应有 {SHARDS[name]} 题，实际 {len(batch)} 题")
            cases.extend(batch)
    else:
        raise ValueError(f"未知题库 {suite}")

    if not cases:
        raise ValueError("题库为空")
    for key in ("id", "prompt"):
        if len({c[key].strip() for c in cases}) != len(cases):
            raise ValueError(f"题库中存在重复的 {key}")
    for case in cases:
        if len(case["variants"]) != 2:
            raise ValueError(f"{case['id']} 应有 2 组测试环境")
    return cases
