import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from demo_ui.server import serve
from src.predict import LABEL_NAMES, load_model, predict_probabilities

folders = {
    "Flatten + MLP": ROOT / "checkpoints",
    "Flatten": ROOT / "checkpoints/flatten",
    "Mean + Linear": ROOT / "checkpoints/mean",
}


def predict(text, params):
    model, vocab, config = load_model(folders[params["model"]])
    limit = config["max_len"]
    probabilities = predict_probabilities(text, model, vocab, limit)
    return {
        "scores": {name: probabilities[i].item() for i, name in LABEL_NAMES.items()},
        "used": min(len(text.strip()), limit),
        "limit": limit,
    }


if __name__ == "__main__":
    serve({
        "kind": "classify",
        "title": "408 题干分类器",
        "models": {name: str(path.relative_to(ROOT) / "best_model.pth")
                   for name, path in folders.items()
                   if (path / "best_model.pth").is_file() and (path / "vocab.json").is_file()},
        "examples": ["滑动窗口协议与拥塞控制", "页表淘汰算法LRU",
                     "二叉树的先序遍历与非递归实现", "Cache与主存的地址映射方式"],
        "setup": "准备好 data 下的三份 CSV，运行 python -m src.train。训练完成后，请确认权重与 vocab.json 在同一目录，再重启演示。",
    }, predict, 8700)
