
"""在 CPU 上训练 Mean 或 Flatten 分类器并保存可复现实验结果。"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import TextDataset, load_csv
from src.model import build_model
from src.vocab import Vocab

matplotlib.use("Agg")  # 直接渲染 PNG，运行时无需打开图形窗口。
import matplotlib.pyplot as plt


def train_one_epoch(model, loader, criterion, optimizer, device):
    """让模型完整学习一次训练集，返回平均损失和准确率。"""
    model.train()  # 开启 Dropout。
    total_loss = 0.0
    correct = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        # 训练五步。PyTorch 默认累加梯度，每个批次要先清零。
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        # dim=1 在每行的四个科目得分中选最大值的下标。
        correct += (logits.argmax(dim=1) == y).sum().item()

    return total_loss / len(loader.dataset), correct / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device, bad_cases=None):
    """计算验证或测试指标，可选保留测试集中最先出现的错误。"""
    model.eval()  # 关闭 Dropout。no_grad 让 PyTorch 省去梯度记录。
    total_loss = 0.0
    correct = 0
    offset = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * y.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == y).sum().item()

        if bad_cases is not None and len(bad_cases) < 12:
            # 测试 DataLoader 没有打乱，因此可用批次偏移找回原题干。
            wrong_positions = (predictions != y).nonzero(as_tuple=True)[0].tolist()
            probabilities = torch.softmax(logits, dim=1)
            for index in wrong_positions[:12 - len(bad_cases)]:
                bad_cases.append({
                    "csv_row": offset + index + 2,
                    "text": loader.dataset.texts[offset + index],
                    "label": y[index].item(),
                    "prediction": predictions[index].item(),
                    "probabilities": probabilities[index].tolist(),
                })
        offset += y.size(0)

    return total_loss / offset, correct / offset


def plot_curves(history, save_path, mode, best_epoch):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, key, ylabel in ((loss_ax, "loss", "Loss"), (acc_ax, "acc", "Accuracy")):
        ax.plot(epochs, history[f"train_{key}"], label="Train", marker="o", markersize=3)
        ax.plot(epochs, history[f"val_{key}"], label="Validation", marker="s", markersize=3)
        ax.axvline(best_epoch, color="0.55", linestyle=":", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=ylabel, title=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
    acc_ax.set_ylim(0, 1.02)
    acc_ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.suptitle(f"408 subject classification | {mode}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run(data_dir, output_dir, config):
    torch.manual_seed(config["seed"])
    # 小批次使用少量线程，避免线程调度开销高于张量运算。
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = torch.device("cpu")
    # 先仅用训练集文本构建词表，再把建好的词表传入 Dataset。
    train_texts, _ = load_csv(data_dir / "train.csv")
    vocab = Vocab()
    vocab.build_vocab(train_texts, min_freq=config["min_freq"])
    train_dataset = TextDataset(data_dir / "train.csv", vocab, config["max_len"])
    val_dataset = TextDataset(data_dir / "val.csv", vocab, config["max_len"])
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(len(vocab), config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_epoch = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    # 在训练完成前先写入临时子目录，失败时保留上一轮实验文件。
    with TemporaryDirectory(dir=output_dir, prefix=".run-") as temp:
        stage = Path(temp)
        vocab.save(stage / "vocab.json")
        checkpoint_path = stage / "best_model.pth"

        print(f"CPU | {config['mode']} | 训练 {len(train_dataset)} 条 | "
              f"验证 {len(val_dataset)} 条 | 词表 {len(vocab)}", flush=True)
        for epoch in range(1, config["epochs"] + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            print(
                f"Epoch {epoch:02d}/{config['epochs']:02d} | "
                f"Train Loss {train_loss:.4f}, Acc {train_acc:.2%} | "
                f"Val Loss {val_loss:.4f}, Acc {val_acc:.2%}",
                flush=True,
            )
            # 准确率相同时保留先达到该分数的轮次。
            if val_acc > best_val_acc:
                best_epoch, best_val_acc = epoch, val_acc
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "epoch": best_epoch,
                    "vocab_stoi": vocab.stoi,
                }, checkpoint_path)

        # 定下最优轮次后，再读取测试集并做一次评估。
        best = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(best["model_state_dict"])
        test_dataset = TextDataset(data_dir / "test.csv", vocab, config["max_len"])
        test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)
        bad_cases = []
        test_loss, test_acc = evaluate(model, test_loader, criterion, device, bad_cases)
        plot_curves(history, stage / "learning_curve.png", config["mode"], best_epoch)
        save_json(stage / "metrics.json", {
            "config": config,
            "samples": {"train": len(train_dataset), "val": len(val_dataset), "test": len(test_dataset)},
            "vocab_size": len(vocab),
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "history": history,
        })
        save_json(stage / "bad_cases.json", bad_cases)

        for filename in ("vocab.json", "learning_curve.png", "metrics.json", "bad_cases.json", "best_model.pth"):
            (stage / filename).replace(output_dir / filename)

    print(f"最优轮次 {best_epoch} | 验证准确率 {best_val_acc:.2%} | 测试准确率 {test_acc:.2%}")
    print(f"实验文件已保存到 {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("mean", "flatten"), default="flatten")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dropout = 0.5
    decay = 1e-4
    default_output_dir = Path("checkpoints")
    if args.mode == "mean":
        dropout = 0.0
        decay = 0.0
        default_output_dir = default_output_dir / "mean"

    # 显式传入的参数优先，包括 0.0。
    if args.dropout is not None:
        dropout = args.dropout
    if args.weight_decay is not None:
        decay = args.weight_decay
    if args.epochs < 1 or args.lr <= 0 or not 0 <= dropout <= 1 or decay < 0:
        parser.error("请检查 epochs、lr、dropout 和 weight-decay 的取值")
    missing = []
    for name in ("train.csv", "val.csv", "test.csv"):
        if not (args.data_dir / name).is_file():
            missing.append(name)
    if missing:
        parser.error(f"{args.data_dir} 缺少 {', '.join(missing)}，请先放入 CSV 或运行 src.prepare_data")

    config = {
        "max_len": 64,
        "embed_dim": 64,
        "hidden_dim": 128,
        "dropout": dropout,
        "mode": args.mode,
        "batch_size": 32,
        "lr": args.lr,
        "weight_decay": decay,
        "epochs": args.epochs,
        "min_freq": 2,
        "seed": args.seed,
    }
    output_dir = default_output_dir
    if args.output_dir is not None:
        output_dir = args.output_dir
    try:
        run(args.data_dir, output_dir, config)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
