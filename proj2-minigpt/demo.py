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


def predict(text, params):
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
        "title": "miniGPT 故事生成器",
        "models": {name: str(path.relative_to(ROOT)) for name, path in weights.items() if path.is_file()},
        "examples": ["Once upon a time, a little girl named Lily",
                     "One morning, a tiny bird", "Tom opened the magic box and"],
        "strategies": list(strategies),
        "setup": "运行 python -m src.prepare_data，再运行 python -m src.train --arch modern。生成 checkpoints/modern/best_model.pth 后重启演示。",
    }, predict, 8702)
