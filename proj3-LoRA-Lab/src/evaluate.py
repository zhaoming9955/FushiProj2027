"""运行一个阶段，记录每轮原文和评分。拒绝执行不符合测试预期的调用。"""

import argparse
import json
from functools import partial
from pathlib import Path

from common import loads, read, render
from score import check_run, grade, parse, same, summary


def add_receipt(history, calls, returns):
    if len(calls) != 1 or len(returns) != 1:
        raise ValueError("本课只模拟串行回执")
    history.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": calls[0]}],
        }
    )
    history.append(
        {
            "role": "tool",
            "name": calls[0]["name"],
            "content": json.dumps(returns[0], ensure_ascii=False),
        }
    )


def run(case, generate):
    history = [{"role": "user", "content": case["prompt"]}]
    turns = []
    for step in case["steps"]:
        turn = generate(history)
        turns.append(turn)
        if not turn["stopped"]:
            return turns
        try:
            calls = parse(turn["text"])
        except ValueError:
            return turns
        if not same(calls, step["calls"]) or not step["returns"]:
            return turns
        add_receipt(history, calls, step["returns"])
    if case["answers"]:
        turns.append(generate(history))
    return turns


def compare(root):
    cases = read("test")
    scores = {}
    settings = None
    for stage in ("base", "sft", "dpo"):
        records = [
            loads(s)
            for s in (root / (stage + ".jsonl")).read_text(encoding="utf8").splitlines()
        ]
        if settings is None and records:
            settings = records[0]["settings"]
        check_run(cases, records, stage, settings)
        print(stage)
        scores[stage] = summary(cases, records)
    report_changes(cases, scores)


def report_changes(cases, scores):
    for i, case in enumerate(cases):
        print(case["id"], *(scores[s][i]["reason"] for s in scores))
    for a, b in (("base", "sft"), ("sft", "dpo")):
        print(
            a,
            "->",
            b,
            "从严格匹配变为未匹配，待复核",
            [
                x["id"]
                for x, y in zip(scores[a], scores[b])
                if x["success"] and not y["success"]
            ],
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["base", "sft", "dpo", "mine", "compare"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    return p.parse_args()


def load_stage(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise SystemExit("模型推理示例要求原生 BF16 CUDA 显卡")
    path = args.model if args.stage == "base" else args.out / "merged"
    if args.stage != "base" and not (path / "config.json").is_file():
        raise SystemExit("先合并 SFT")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    if args.stage == "dpo":
        model = PeftModel.from_pretrained(model, args.out / "dpo")
    return path, tok, model.to("cuda").eval()


def generation_options(tok, mining):
    return {
        "do_sample": mining,
        "max_new_tokens": 192,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "temperature": 0.8 if mining else None,
        "top_p": 0.9 if mining else None,
        "top_k": 0 if mining else None,
    }


def generate(history, *, tok, model, opts):
    import torch

    prompt = render(tok, history, True)
    inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(**inputs, **opts)
    ids = output[0, inputs.input_ids.shape[1] :]
    stopped = len(ids) > 0 and ids[-1].item() == tok.eos_token_id
    text = tok.decode(ids[:-1] if stopped else ids, skip_special_tokens=False)
    return {"text": text, "stopped": stopped}


def write_records(args, cases, sample_count, path, opts, generate_turn):
    records = []
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / (args.stage + ".jsonl")).open("w", encoding="utf8") as f:
        for case in cases:
            for k in range(sample_count):
                turns = run(case, generate_turn)
                record = {
                    "id": case["id"],
                    "stage": args.stage,
                    "source": str(path),
                    "settings": opts,
                    "sample": k,
                    "gold": case,
                    "turns": turns,
                    "score": grade(case, turns),
                }
                records.append(record)
                print(case["id"], record["score"]["reason"], turns[-1]["text"][:120])
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records


def main():
    args = parse_args()
    if args.stage == "compare":
        return compare(args.out)
    from transformers import set_seed

    set_seed(42)
    path, tok, model = load_stage(args)
    mining = args.stage == "mine"
    opts = generation_options(tok, mining)
    generate_turn = partial(generate, tok=tok, model=model, opts=opts)
    cases = read("mine" if mining else "test")
    records = write_records(args, cases, 4 if mining else 1, path, opts, generate_turn)
    if not mining:
        summary(cases, records)


if __name__ == "__main__":
    main()
