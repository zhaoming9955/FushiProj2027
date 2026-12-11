"""Day 14：打开终端，给训练好的 MLP 一个英文开头，让它续写剧本对白。"""

import argparse
import math
from pathlib import Path

import torch

from src.lm_data import PROJECT
from src.mlp_lm import generate, load_checkpoint


def generate_from_checkpoint(path, prefix, max_new_tokens, temperature, seed):
    """单次运行时加载 checkpoint 并生成一段对白。"""
    model, vocab = load_checkpoint(path, "cpu")
    generator = torch.Generator().manual_seed(seed)
    return generate(model, vocab, prefix, max_new_tokens, temperature, generator)


def show_result(text, ended):
    print()
    if text:
        print(text)
    else:
        print("模型直接采样到了 EOS。")
    if not ended:
        print("（已到生成长度上限）")
    print()


def main():
    parser = argparse.ArgumentParser(description="交互式英文剧本续写")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "reference" / "mlp" / "model.pt")
    parser.add_argument("--prefix", help="指定开头并只生成一次。省略时进入交互模式")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens 至少为 1")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature 必须是有限正数")
    if not args.checkpoint.is_file():
        parser.error(
            f"找不到模型文件 {args.checkpoint}。在项目目录运行 python -m src.mlp_lm 后，"
            "用 python -m src.app --checkpoint runs/mlp/model.pt 加载自己的模型。"
        )
    torch.set_num_threads(2)  # 续写每次只预测 1 条，小张量无需开太多线程。

    if args.prefix is not None:  # 空字符串也可作为单次生成的前缀。
        text, ended = generate_from_checkpoint(args.checkpoint, args.prefix, args.max_new_tokens,
                                                args.temperature, args.seed)
        show_result(text, ended)
        return

    model, vocab = load_checkpoint(args.checkpoint, "cpu")
    generator = torch.Generator().manual_seed(args.seed)
    print("输入英文开头（如 ROMEO:），按回车续写。直接回车从头生成，输入 /exit 结束。")
    while True:
        try:
            prefix = input("开头 > ")
        except (EOFError, KeyboardInterrupt):  # 读到终端末尾或学生按 Ctrl+C 时退出。
            print()
            break
        if prefix == "/exit":
            break
        text, ended = generate(model, vocab, prefix, args.max_new_tokens, args.temperature, generator)
        show_result(text, ended)


if __name__ == "__main__":
    main()
