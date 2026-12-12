import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from demo_ui.server import integer, serve
from src.mlp_lm import generate, load_checkpoint

weights = {"本地训练 · MLP": ROOT / "runs/mlp/model.pt",
           "参考模型 · MLP": ROOT / "reference/mlp/model.pt"}


def predict(text, params):
    length = integer(params.get("length"), 1, 300)
    seed = integer(params.get("seed"), 0, 999999)
    temperature = params.get("temperature")
    if type(temperature) not in (int, float) or not 0.1 <= temperature <= 2:
        raise ValueError("温度范围为 0.1 到 2")
    model, vocab = load_checkpoint(weights[params["model"]])
    output, ended = generate(model, vocab, text, length, temperature,
                             torch.Generator().manual_seed(seed))
    suffix = output[len(text):]
    return {"suffix": suffix, "window": model.config["block_size"],
            "ended": ended, "unknown": sum(c not in vocab for c in text)}


if __name__ == "__main__":
    torch.set_num_threads(2)
    serve({
        "kind": "play",
        "title": "莎士比亚剧本续写",
        "models": {name: str(path.relative_to(ROOT)) for name, path in weights.items() if path.is_file()},
        "examples": ["ROMEO:\n", "JULIET:\n", "KING RICHARD III:\n", "To be, or not to be"],
        "setup": "运行 python -m src.mlp_lm，生成 runs/mlp/model.pt 后重启演示。",
    }, predict, 8701)
