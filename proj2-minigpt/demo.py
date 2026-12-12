import json
import sys
import time
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from demo_ui.server import integer, serve
from src.generate import generate_tokens, load_model_from_checkpoint

weights = {"Modern GPT": ROOT / "checkpoints/modern/best_model.pth",
           "Base GPT": ROOT / "checkpoints/gpt2/best_model.pth"}
for path in sorted((ROOT / "checkpoints").glob("*/demo-*.pth")):
    weights[f"{path.parent.name} · {path.stem}"] = path

strategies = {
    "Greedy": (0.0, None, None),
    "Top-K": (0.7, 40, None),
    "Top-P": (0.85, None, 0.9),
    "高温采样": (1.25, None, 0.95),
}


STORY = "John went to the school with a yellow hat. Rose went to the park with a white book."
READING = [
    ["人物", "Who went to the park?", "Rose"],
    ["地点", "Where did John go?", "school"],
    ["颜色", "What color was Rose's book?", "white"],
    ["物品", "What did Rose bring?", "book"],
    ["地点改写", "Which place did John visit?", "school"],
]


def reading(text, params):
    from src.evaluate_sft import ANSWER_LIMIT, answer_question, exact_match
    from src.sft_train import fingerprint

    question = params.get("question")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 300:
        raise ValueError("请填写英文问题，最多 300 个字符")
    folder = ROOT / "checkpoints/sft"
    tuned = folder / "best_model.pth"
    log = folder / "metrics.json"
    if not tuned.is_file() or not log.is_file():
        raise ValueError("请先运行 python -m src.prepare_sft 和 python -m src.sft_train，再试一次。")
    metrics = json.loads(log.read_text(encoding="utf-8"))
    if fingerprint(tuned) != metrics["sft_sha256"]:
        raise ValueError("微调权重与训练记录不匹配，请检查 checkpoints/sft")
    paths = [("全参数 SFT", tuned)]
    if params["mode"] == "compare":
        base = next((f for f in weights.values()
                     if f.is_file() and fingerprint(f) == metrics["base_sha256"]), None)
        if base is None:
            raise ValueError("未找到本轮对应的预训练权重，请将原文件放回 checkpoints/modern/demo-base.pth 并重启。")
        paths.insert(0, ("预训练", base))

    gold = next((a for _, q, a in READING if text.strip() == STORY and question.strip() == q), None)
    enc = tiktoken.get_encoding("gpt2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    answers = []
    for label, path in paths:
        model = load_model_from_checkpoint(path, device)
        prediction = answer_question(model, enc, text, question)
        answers.append({"label": label, "text": prediction,
                        "correct": exact_match(prediction, gold) if gold else None,
                        "weight": path.relative_to(ROOT).as_posix()})
        del model
    return {"answers": answers, "reference": gold, "limit": ANSWER_LIMIT, "step": metrics["best_step"]}


def predict(text, params):
    if params.get("mode") in ("reading", "compare"):
        return reading(text, params)
    length = integer(params.get("length"), 1, 220)
    seed = integer(params.get("seed"), 0, 999999)
    if params.get("strategy") not in strategies or type(params.get("cache")) is not bool:
        raise ValueError("请选择解码策略和缓存模式")
    temp, k, p = strategies[params["strategy"]]
    enc = tiktoken.get_encoding("gpt2")
    prompt = enc.encode_ordinary(text)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_checkpoint(weights[params["model"]], device)
    start = time.perf_counter()
    output = generate_tokens(model, prompt, length, temperature=temp, top_k=k,
                             top_p=p, use_kv_cache=params["cache"], seed=seed)
    duration = time.perf_counter() - start
    new_tokens = output[len(prompt):]
    return {"suffix": enc.decode(new_tokens), "count": len(new_tokens),
            "seconds": round(duration, 3), "device": device.type,
            "window": model.config.block_size, "inputTokens": len(prompt)}


if __name__ == "__main__":
    torch.set_num_threads(2)
    serve({
        "kind": "story",
        "title": "miniGPT 故事与问答",
        "reading": {"story": STORY, "questions": [[label, q] for label, q, _ in READING]},
        "models": {name: str(path.relative_to(ROOT)) for name, path in weights.items() if path.is_file()},
        "examples": ["Once upon a time, a little girl named Lily",
                     "One morning, a tiny bird", "Tom opened the magic box and"],
        "strategies": list(strategies),
        "setup": "运行 python -m src.prepare_data，再运行 python -m src.train --arch modern。生成 checkpoints/modern/best_model.pth 后重启演示。",
    }, predict, 8702)
