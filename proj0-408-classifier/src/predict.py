
"""加载已保存的 408 分类器，在终端输出四个科目的概率。"""

import argparse
from pathlib import Path

import torch

from src.dataset import LABEL_NAMES, encode_text
from src.model import build_model
from src.vocab import Vocab


def preprocess_text(text, vocab, max_len):
    # 单条句子的 (T,) 张量加一个批次维度，变成 (1,T)。
    return encode_text(text, vocab, max_len).unsqueeze(0)


def load_model(checkpoint_dir):
    checkpoint = torch.load(
        checkpoint_dir / "best_model.pth", map_location="cpu", weights_only=True
    )
    vocab = Vocab.load(checkpoint_dir / "vocab.json")
    if "vocab_stoi" in checkpoint and vocab.stoi != checkpoint["vocab_stoi"]:
        raise ValueError("模型和词表来自不同实验，请使用同一轮训练保存的文件")
    config = checkpoint["config"]
    model = build_model(len(vocab), config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, vocab, config


@torch.no_grad()
def predict_probabilities(text, model, vocab, max_len):
    x = preprocess_text(text, vocab, max_len)
    logits = model(x)
    probabilities = torch.softmax(logits, dim=1)
    # 只有一条输入，去掉批次维后得到四科概率 (4,)。
    return probabilities.squeeze(0)


def print_prediction(text, model, vocab, config):
    probabilities = predict_probabilities(text, model, vocab, config["max_len"])
    label = probabilities.argmax().item()
    print(f"预测科目 {LABEL_NAMES[label]}（置信度 {probabilities[label].item():.2%}）")
    for index, name in LABEL_NAMES.items():
        print(f"  {name}  {probabilities[index].item():.2%}")


def show_order_demo():
    first = "路由表按最长前缀匹配"
    second = "按最长前缀匹配路由表"
    print(f"换序样例「{first}」和「{second}」")
    for directory in (Path("checkpoints/mean"), Path("checkpoints")):
        model, vocab, config = load_model(directory)
        p1 = predict_probabilities(first, model, vocab, config["max_len"])
        p2 = predict_probabilities(second, model, vocab, config["max_len"])
        difference = (p1 - p2).abs().max().item()
        print(f"{config['mode']:7} 四科概率最大差值 {difference * 100:.4f} 个百分点")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mean", "flatten"), default="flatten")
    parser.add_argument("--checkpoint-dir", type=Path, help="自定义训练产物目录")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", action="append", help="直接预测，可指定多次")
    inputs.add_argument("--demo-order", action="store_true", help="对比换序前后的两种模型概率")
    args = parser.parse_args()
    if args.checkpoint_dir is not None:
        directory = args.checkpoint_dir
    elif args.mode == "mean":
        directory = Path("checkpoints/mean")
    else:
        directory = Path("checkpoints")
    try:
        if args.demo_order:
            show_order_demo()
            return
        model, vocab, config = load_model(directory)
    except FileNotFoundError as error:
        parser.error(f"找不到 {error.filename}，请先运行 python -m src.train 训练对应模式")
    except ValueError as error:
        parser.error(str(error))

    print(f"已加载 {config['mode']} 模型")
    if args.text:
        for text in args.text:
            if not text.strip():
                parser.error("--text 需要非空文本")
            print(f"输入「{text}」")
            print_prediction(text, model, vocab, config)
        return

    print("输入 q、quit 或 exit 退出。")
    while True:
        try:
            text = input("请输入 408 题干或概念描述 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"q", "quit", "exit"}:
            break
        if text:
            print_prediction(text, model, vocab, config)
    print("程序已退出。")


if __name__ == "__main__":
    main()
