"""Day 10：只数相邻字符，不用梯度训练，就能做出第一个语言模型。"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

# Agg 后端把图直接保存为 PNG，服务器和终端都不需要打开图形窗口。
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import torch

from src.lm_data import (
    BOS_ID, CORPUS, EOS_ID, PROJECT, UNK_ID, build_dataset, count_transitions,
    load_corpus, record_samples, sample_next,
)


def count_probabilities(counts, alpha):
    """每格加 alpha 伪计数，再对每一行归一化。"""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须是有限正数。")
    smoothed = counts.float() + alpha
    # dim=1 沿列求和。keepdim=True 留下 (V, 1)，每一行就会除以自己的总数。
    return smoothed / smoothed.sum(dim=1, keepdim=True)


def mean_nll(probabilities, inputs, targets):
    """取出每个真实下一个字符的概率，求负对数的平均。"""
    # 这里是成对索引，每个样本从 [自己的当前字符, 自己的正确答案] 取一个概率。
    correct = probabilities[inputs.reshape(-1), targets]
    return -correct.log().mean().item()


def generate(log_probabilities, vocab, max_new_tokens, temperature, generator):
    """Bigram 的上下文只有一个字符。每抽一次，就把新字符用作下一次输入。"""
    current = BOS_ID
    chars = []
    for _ in range(max_new_tokens):
        current = sample_next(log_probabilities[current], temperature, generator)
        if current == EOS_ID:
            return "".join(chars), True
        chars.append("<UNK>" if current == UNK_ID else vocab[current])
    return "".join(chars), False


def format_token_label(token):
    """把不可见的换行与空格显示为清晰可读的纯 ASCII 标记。"""
    if token == "\n":
        return r"\n"
    if token == " ":
        return "<SPC>"
    return token


def save_heatmap(probabilities, counts, vocab, path):
    """选取边界符与最高频的 25 个字符绘制转移热力图（纯 ASCII，无字体兼容问题）。"""
    # 行计数是作为当前字符的次数，列计数是作为预测目标的次数。
    frequency = counts.sum(dim=1) + counts.sum(dim=0)
    candidates = torch.argsort(frequency, descending=True).tolist()
    selected = [BOS_ID, EOS_ID, UNK_ID] + [index for index in candidates if index >= 3][:25]
    # 先取行，再取列，得到小的二维矩阵。颜色取 log10，让小概率之间的差别可见。
    table = probabilities[selected][:, selected].log10()
    labels = [format_token_label(vocab[index]) for index in selected]

    figure, axis = plt.subplots(figsize=(10, 8.8), layout="constrained")
    image = axis.imshow(table.numpy(), cmap="viridis")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=65, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_xlabel("Next token")
    axis.set_ylabel("Current token")
    axis.set_title("Bigram transition probabilities (TinyShakespeare)")
    figure.colorbar(image, ax=axis, label="log10 P(next | current)")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    # argparse 会解析 --alpha 之类的参数，--help 可查看全部选项。
    parser = argparse.ArgumentParser(description="计数 Bigram、热力图和英文剧本采样")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=PROJECT / "runs" / "bigram_count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.8)
    # store_true 让 --test 成为开关。命令里有它就是 True，省略就是 False。
    parser.add_argument("--test", action="store_true", help="课程最后报告测试集结果")
    args = parser.parse_args()
    # 小型张量任务限制 CPU 线程数，让轻薄本和多核机器都避免过多线程调度。
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)

    splits, vocab = load_corpus(args.corpus, args.seed, args.min_count)
    train_x, train_y = build_dataset(splits["train"], vocab, context_size=1)
    counts = count_transitions(train_x, train_y, len(vocab))
    probabilities = count_probabilities(counts, args.alpha)
    log_probabilities = probabilities.log()
    print(f"词表 {len(vocab)} 个 token，训练集 {len(train_x)} 道预测题。")

    scores = {}
    for name in ("train", "val", "test"):
        if name == "test" and not args.test:
            continue
        inputs, targets = build_dataset(splits[name], vocab, context_size=1)
        loss = mean_nll(probabilities, inputs, targets)
        scores[name] = {"loss": loss, "perplexity": math.exp(loss), "tokens": len(targets)}
        # :>5 表示占 5 格靠右对齐，:.4f 表示显示 4 位小数。exp 把 Loss 变成困惑度。
        print(f"{name:>5}  Loss {loss:.4f}  PPL {math.exp(loss):.2f}")

    save_heatmap(probabilities, counts, vocab, args.output / "heatmap.png")
    generator = torch.Generator().manual_seed(args.seed)  # 固定这一轮采样的随机数序列。
    samples = []
    for _ in range(20):
        samples.append(generate(log_probabilities, vocab, 120, args.temperature, generator))
    format_result = record_samples(args.output, samples)
    print(f"\n第 1 个样本\n{samples[0][0]}\n")
    print(f"自然生成剧本对白 {format_result['structured_blocks']}/{format_result['samples']}。")
    metrics = {"seed": args.seed, "min_count": args.min_count, "alpha": args.alpha,
               "temperature": args.temperature, "vocab_size": len(vocab),
               "scores": scores, "format": format_result}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"热力图、采样与指标已写入 {args.output}")


# 直接运行本文件时才进入 main。导入函数做测试时不会开始运行整个实验。
if __name__ == "__main__":
    main()
