"""Day 11：让 One-hot + Linear 学 Bigram，再用全量语料核对解析解。"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.lm_data import CORPUS, PROJECT, build_dataset, count_transitions, load_corpus


def fit_tiny_bigram(counts, alpha):
    """用梯度下降拟合小矩阵。先在白板大小的数据上观察 SGD 逐步逼近计数解。"""
    size = counts.shape[0]
    # 单位矩阵的第 i 行在位置 i 上是 1，其余位置是 0，正是字符 i 的 One-hot。
    one_hot = torch.eye(size)
    network = nn.Linear(size, size, bias=False)
    with torch.no_grad():
        network.weight.zero_()  # 零 logits 的 softmax 是均匀分布，便于比较初始 Loss。
    optimizer = torch.optim.SGD(network.parameters(), lr=1.0)

    smoothed = counts.float() + alpha
    row_totals = smoothed.sum(dim=1, keepdim=True)
    target_distribution = smoothed / row_totals
    # 平滑可能有小数伪计数。用每行的软标签和行频率，等价于求所有转移的加权交叉熵。
    # squeeze(1) 去掉大小为 1 的第 1 维，让行权重的形状与每行 Loss 的形状相同。
    row_weights = row_totals.squeeze(1) / row_totals.sum()
    for step in range(500):
        logits = network(one_hot)
        losses = F.cross_entropy(logits, target_distribution, reduction="none")
        loss = (losses * row_weights).sum()
        if step == 0:
            initial_loss = loss.item()  # 取出单元素张量中的 Python 数值。
        optimizer.zero_grad()  # 每次反向传播前清掉上一步的梯度。
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits = network(one_hot)
        final_losses = F.cross_entropy(logits, target_distribution, reduction="none")
        return logits.softmax(dim=1), initial_loss, (final_losses * row_weights).sum().item()


def analytic_logits(counts, alpha):
    """W 的第 i 行是 log(counts[i, :] + alpha)，softmax 后正好得到平滑分布。"""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须是有限正数。")
    return (counts.float() + alpha).log()


@torch.no_grad()  # 评估只算分数，不保留求导所需的中间结果。
def compare_losses(table, probabilities, inputs, targets):
    """分别用 -log(p) 和 PyTorch 的交叉熵，从同样的样本计算平均 NLL。"""
    # 成对索引直接取出每个目标字符的概率。
    manual_loss = -probabilities[inputs.reshape(-1), targets].log().mean().item()
    total_ce = 0.0
    # 分批取 logits，避免一次构建 (全部 token 数, V) 的大张量。
    for start in range(0, len(targets), 1024):
        current = inputs[start:start + 1024].reshape(-1)
        correct = targets[start:start + 1024]
        total_ce += F.cross_entropy(table(current), correct, reduction="sum").item()
    return manual_loss, total_ce / len(targets)


def main():
    parser = argparse.ArgumentParser(description="训练小型神经 Bigram，并和全量计数法核对")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=PROJECT / "runs" / "bigram_nn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--alpha", type=float, default=0.1, help="全语料上的加法平滑量")
    parser.add_argument("--test", action="store_true", help="课程最后报告测试集结果")
    args = parser.parse_args()
    torch.set_num_threads(4)

    tiny_counts = torch.tensor([[6, 2, 1], [1, 4, 3], [0, 2, 7]])
    tiny_alpha = 0.5
    learned, initial_loss, final_loss = fit_tiny_bigram(tiny_counts, tiny_alpha)
    tiny_smoothed = tiny_counts + tiny_alpha
    tiny_expected = tiny_smoothed / tiny_smoothed.sum(dim=1, keepdim=True)
    # 用概率加权 -log(p) 得到小样本平滑目标的理论最小交叉熵。
    tiny_optimum = -(tiny_smoothed * tiny_expected.log()).sum().item() / tiny_smoothed.sum().item()
    max_error = (learned - tiny_expected).abs().max().item()
    print(f"小样本交叉熵 {initial_loss:.6f} -> {final_loss:.6f}，理论最小值 {tiny_optimum:.6f}")
    print("梯度下降得到的转移概率\n", learned.round(decimals=4))
    print("计数法得到的转移概率\n", tiny_expected.round(decimals=4))
    print(f"概率最大绝对误差 {max_error:.8f}\n")
    if max_error > 0.001:
        raise RuntimeError("小样本梯度下降尚未达到计数法的精度。")

    splits, vocab = load_corpus(args.corpus, args.seed, args.min_count)
    train_x, train_y = build_dataset(splits["train"], vocab, context_size=1)
    counts = count_transitions(train_x, train_y, len(vocab))
    logits = analytic_logits(counts, args.alpha)
    # nn.Linear 的权重按 [输出, 输入] 存。直接用 Embedding 取第 i 行，
    # 等价于 One-hot 乘上 [输入, 输出] 表，同时省掉构造大批量 One-hot 的内存。
    table = nn.Embedding.from_pretrained(logits, freeze=True)
    smoothed = counts.float() + args.alpha
    probabilities = smoothed / smoothed.sum(dim=1, keepdim=True)
    del smoothed, counts
    probability_error = (logits.softmax(dim=1) - probabilities).abs().max().item()
    print(f"全语料解析解的概率最大绝对误差 {probability_error:.8f}")
    scores = {}
    for name in ("train", "val", "test"):
        if name == "test" and not args.test:
            continue
        inputs, targets = build_dataset(splits[name], vocab, context_size=1)
        manual, ce = compare_losses(table, probabilities, inputs, targets)
        gap = abs(manual - ce)
        print(f"{name:>5}  计数 NLL {manual:.6f}  神经 CE {ce:.6f}  差 {gap:.8f}")
        if gap > 0.00001:
            raise RuntimeError(f"{name} 的计数 NLL 与神经交叉熵不一致。")
        scores[name] = {"count_nll": manual, "neural_ce": ce, "difference": gap,
                        "perplexity": math.exp(ce), "tokens": len(targets)}

    args.output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "seed": args.seed, "min_count": args.min_count, "vocab_size": len(vocab), "alpha": args.alpha,
        "tiny": {"initial_ce": initial_loss, "final_ce": final_loss, "optimal_ce": tiny_optimum,
                 "max_probability_error": max_error},
        "full_max_probability_error": probability_error, "scores": scores,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


# 直接运行脚本才调用 main，被测试导入时只定义函数。
if __name__ == "__main__":
    main()
