"""第 11 步：只给模型故事和问题，自由生成后再对答案，同时回测原有能力。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import tiktoken
import torch

from src.dataset import MemmapTokenDataset
from src.generate import generate_tokens, load_model_from_checkpoint
from src.prepare_sft import TYPES
from src.sft_dataset import format_prompt, read_rows
from src.sft_train import fingerprint
from src.train import evaluate_dataset, resolve_device

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANSWER_LIMIT = 8


def exact_match(prediction, answer):
    """只忽略大小写、首尾空白和句末标点。多说一句也算错。"""
    return prediction.strip().rstrip(".!?").casefold() == answer.strip().rstrip(".!?").casefold()


def answer_question(model, enc, context, question):
    prompt = enc.encode_ordinary(format_prompt(context, question))
    if len(prompt) + ANSWER_LIMIT > model.config.block_size:
        raise ValueError(f"请缩短材料或问题，最多输入 {model.config.block_size - ANSWER_LIMIT} 个 token")
    ids = generate_tokens(model, prompt, ANSWER_LIMIT, temperature=0.0, use_kv_cache=True,
                          stop_token_id=enc.eot_token)
    return enc.decode(ids[len(prompt):]).strip()


def summarize(rows, key):
    scores = {}
    for kind in (*TYPES, "all"):
        group = [row for row in rows if kind == "all" or row["type"] == kind]
        correct = sum(exact_match(row[key], row["answer"]) for row in group)
        scores[kind] = {"correct": correct, "total": len(group), "accuracy": correct / len(group)}
    return scores


def plot_results(history, report, path):
    """同一张图对照任务收益和原任务代价，使用跨平台英文标签。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    gray, green = "#63758E", "#00776B"
    colors = [gray, green]
    labels = ["Pretrained", "Full SFT"]
    keys = ["before", "after"]
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color="#E0E5EE")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=11, colors="#475871")

    def bars(ax, names, values, color, fmt, limit):
        bars = ax.bar(names, values, color=color, width=.52)
        ax.bar_label(bars, fmt=fmt, padding=4, fontsize=12, fontweight="bold")
        ax.set_ylim(0, limit)

    first, second, third, last = axes.flat
    first.set_title("Reading comprehension  /  exact match (%)", loc="left", pad=14)
    for key, offset, color, label in zip(keys, [-.20, .20], colors, labels):
        values = [report[key][s]["all"]["accuracy"] * 100 for s in ("test", "rephrased")]
        group = first.bar([offset, 1 + offset], values, width=.34, color=color, label=label)
        first.bar_label(group, fmt="%.2f%%", padding=4, fontsize=11, fontweight="bold")
    first.set_xticks([0, 1], ["Original", "Rephrased"])
    first.set_ylim(0, 132)
    first.set_yticks(range(0, 101, 20))
    first.legend(frameon=False, loc="upper left", ncol=2)
    second.set_title("Answer loss  /  nats per supervised token", loc="left", pad=14)
    for column, label, color in [("train_loss", "Train probe", gray), ("val_loss", "Validation", green)]:
        second.plot([h["step"] for h in history], [h[column] for h in history],
                    color=color, label=label, lw=2, marker="o", ms=4)
    second.set_yscale("log")
    second.set_xlabel("Optimization step")
    second.legend(frameon=False)
    third.set_title("Full SFT by question type  /  exact match (%)", loc="left", pad=14)
    for split, offset, color, label in [
        ("test", -.20, green, "Original"), ("rephrased", .20, "#A65A1D", "Rephrased")
    ]:
        values = [report["after"][split][k]["accuracy"] * 100 for k in TYPES]
        group = third.bar([i + offset for i in range(len(TYPES))], values,
                          width=.34, color=color, label=label)
        third.bar_label(group, fmt="%.0f%%", padding=4, fontsize=10, fontweight="bold")
    third.set_xticks(range(4), ["Person", "Place", "Color", "Object"])
    third.set_ylim(0, 135)
    third.set_yticks(range(0, 101, 20))
    third.legend(frameon=False, ncol=2, loc="upper left")
    last.set_title("TinyStories  /  test perplexity (lower is better)", loc="left", pad=14)
    ppl = [report[k]["story_ppl"] for k in keys]
    bars(last, labels, ppl, colors, "%.2f", max(ppl) * 1.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(args):
    folder = args.sft_dir
    weights = folder / "best_model.pth"
    if not weights.is_file() or not (folder / "metrics.json").is_file():
        raise FileNotFoundError("请先运行 python -m src.sft_train，检查微调权重和训练日志")
    if not args.story_test.is_file():
        raise FileNotFoundError(f"找不到 {args.story_test}，请准备 TinyStories 测试集")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if fingerprint(args.checkpoint) != metrics["base_sha256"] or fingerprint(weights) != metrics["sft_sha256"]:
        raise ValueError("权重与训练记录不匹配，请指定本轮微调所用的预训练文件和输出目录")
    for name in ("train", "val"):
        if fingerprint(args.data_dir / f"{name}.jsonl") != metrics[f"{name}_sha256"]:
            raise ValueError("数据已变化，请恢复训练时的数据划分")
    sets = {name: read_rows(args.data_dir / f"{name}.jsonl") for name in ("test", "rephrased")}
    original, changed = sets["test"], sets["rephrased"]
    if len(original) != len(changed) or any(
        dict(a, question=b["question"]) != b or a["question"] == b["question"]
        for a, b in zip(original, changed)
    ):
        raise ValueError("改写集应逐题对应测试集，只有问题可以变化")
    train_contexts = {r["context"] for split in ("train", "val")
                      for r in read_rows(args.data_dir / f"{split}.jsonl")}
    if any(row["context"] in train_contexts for row in original):
        raise ValueError("测试故事与训练集或验证集重复")
    device = resolve_device(args.device)
    enc = tiktoken.get_encoding("gpt2")
    report = {"base_sha256": metrics["base_sha256"], "sft_sha256": metrics["sft_sha256"],
              "story_sha256": fingerprint(args.story_test), "max_new_tokens": ANSWER_LIMIT,
              "qa_sha256": {k: fingerprint(args.data_dir / f"{k}.jsonl") for k in sets},
              "greedy": True, "best_step": metrics["best_step"]}
    for key, path in (("before", args.checkpoint), ("after", weights)):
        model = load_model_from_checkpoint(path, device)
        dataset = MemmapTokenDataset(args.story_test, model.config.block_size)
        window = model.config.block_size
        report["story_tokens_scored"] = (args.story_test.stat().st_size // 2 - 1) // window * window
        loss, ppl = evaluate_dataset(model, dataset, 4, device, None)
        results = {"story_loss": loss, "story_ppl": ppl}
        print(f"{key} | TinyStories PPL {ppl:.2f}", flush=True)
        for name, rows in sets.items():
            for row in rows:
                row[key] = answer_question(model, enc, row["context"], row["question"])
            results[name] = summarize(rows, key)
            print(f"{key} | {name} | {results[name]['all']}", flush=True)
        report[key] = results
        del model

    with TemporaryDirectory(dir=folder) as tmp:
        for filename, value in (("evaluation.json", report), ("predictions.json", sets)):
            (Path(tmp) / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        plot_results(metrics["history"], report, Path(tmp) / "performance.png")
        for path in Path(tmp).iterdir():
            path.replace(folder / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/modern/best_model.pth"))
    parser.add_argument("--sft-dir", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--story-test", type=Path, default=Path("data/test.bin"))
    parser.add_argument("--device", default="auto")
    evaluate(parser.parse_args())
