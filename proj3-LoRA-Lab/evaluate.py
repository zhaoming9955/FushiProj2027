"""单轮 Bash 评测引擎。日常实验建议直接改 run_experiment.py 顶部配置并运行。"""

import json
from pathlib import Path

from bashlab.dataset import read_cases
from bashlab.model import MODEL, ROOT, SYSTEM, Qwen, read_tools
from bashlab.runner import open_sandbox
from bashlab.scoring import make_validators, score, summarize


def run_batches(cases, model, tools, validators, sandbox, batch_size, thinking, max_new_tokens, partial_path):
    """按批次生成回复、逐题打分，并实时将进度写入 .partial.jsonl。"""
    rows = []
    with partial_path.open("w", encoding="utf8") as progress:
        for start in range(0, len(cases), batch_size):
            batch = cases[start : start + batch_size]
            prompts = [c["prompt"] for c in batch]
            results = model.generate_batch(prompts, tools, thinking, max_new_tokens)

            for case, result in zip(batch, results, strict=True):
                verdict = score(case, result, validators, sandbox, thinking)
                metadata = {k: v for k, v in case.items() if k != "variants"}
                row = {**metadata, **result, **verdict}
                rows.append(row)
                progress.write(json.dumps(row, ensure_ascii=False) + "\n")
                progress.flush()

            print(f"[{len(rows)}/{len(cases)}] {summarize(rows)['reasons']}", flush=True)
    return rows


def evaluate(
    model_dir=MODEL,
    suite="smoke",
    *,
    batch_size=24,
    thinking=False,
    max_new_tokens=256,
    out=None,
):
    """在指定题库上运行一轮完整评测，保存 JSON 报告并返回同一份字典。"""
    if batch_size < 1:
        raise ValueError("batch_size 必须为正数")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须为正数")

    model_path = Path(model_dir)
    tools = read_tools()
    validators = make_validators(tools)
    cases = read_cases(suite)

    report_path = Path(out) if out is not None else ROOT / "outputs" / f"bash_{suite}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = report_path.with_suffix(".partial.jsonl")

    with open_sandbox() as sandbox:
        print(sandbox.info, flush=True)
        model = Qwen(model_path)
        rows = run_batches(cases, model, tools, validators, sandbox, batch_size, thinking, max_new_tokens, partial_path)

    report = {
        "suite": suite,
        **sandbox.info,
        "batch_size": batch_size,
        "timing": "batch generation time divided by batch size",
        "model": model_path.name,
        "device": model.device,
        "dtype": str(model.model.dtype),
        "thinking": thinking,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "system": SYSTEM,
        "tools": tools,
        "summary": summarize(rows),
        "samples": rows,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(report_path)
    return report


if __name__ == "__main__":
    evaluate()
