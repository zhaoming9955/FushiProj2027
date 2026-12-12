"""第 10 步：从已有权重开始，全参数微调。只看验证集选择最佳步数。"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from src.dataset import MemmapTokenDataset
from src.generate import load_model_from_checkpoint
from src.sft_dataset import IGNORE, SFTDataset, collate_batch
from src.train import build_autocast_ctx, get_lr, resolve_device


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def full_optimizer(model, lr):
    """用新的 AdamW。共享的词嵌入和输出层只计一次。"""
    model.requires_grad_(True)
    optimizer = model.configure_optimizers(weight_decay=0.01, learning_rate=lr)
    grouped = [p for group in optimizer.param_groups for p in group["params"]]
    if len(grouped) != len(set(grouped)) or set(grouped) != set(model.parameters()):
        raise ValueError("请检查优化器，必须覆盖全部参数且不能重复")
    return optimizer


@torch.no_grad()
def answer_loss(model, batches, device, dtype):
    """每个 batch 的平均损失要按实际参与计算的标签数加权。"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in batches:
        count = int((y != IGNORE).sum())
        with build_autocast_ctx(device, dtype):
            _, loss, _ = model(x.to(device), y.to(device))
        total_loss += loss.item() * count
        total_tokens += count
    return total_loss / total_tokens


def train(args):
    if min(args.steps, args.batch_size, args.eval_interval) < 1 or not 0 < args.lr < 1:
        raise ValueError("步数、批大小、评估间隔需为正整数，学习率应在 0 和 1 之间")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"找不到 {args.checkpoint}，请先完成预训练或用 --checkpoint 指定权重")
    if args.output_dir.resolve() == args.checkpoint.resolve().parent:
        raise ValueError("请把微调结果保存在独立目录，防止覆盖预训练权重")
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    base_hash = fingerprint(args.checkpoint)
    model = load_model_from_checkpoint(args.checkpoint, device)
    optimizer = full_optimizer(model, args.lr)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"全量可训练参数 {count:,} | {device} | {dtype or torch.float32}")

    train_path = args.data_dir / "train.jsonl"
    val_path = args.data_dir / "val.jsonl"
    train_set = SFTDataset(train_path, model.config.block_size)
    val_set = SFTDataset(val_path, model.config.block_size)
    # 固定一小份训练样本，关闭 Dropout 后再和验证集对照。
    probe = train_set.samples[:min(256, len(train_set))]
    batches = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    train_probe = DataLoader(probe, batch_size=args.batch_size, collate_fn=collate_batch)
    validation = DataLoader(val_set, batch_size=args.batch_size, collate_fn=collate_batch)
    # 每批附上一个短故事片段。只读原训练集，让模型复习续写。
    replay = MemmapTokenDataset(args.story_train, 32) if args.replay else None
    history = []
    best_loss = math.inf
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir, prefix=".run-") as tmp:
        best_path = Path(tmp) / "best_model.pth"
        iterator = iter(batches)
        for step in range(args.steps + 1):
            if step > 0:
                model.train()
                try:
                    x, y = next(iterator)
                except StopIteration:
                    iterator = iter(batches)
                    x, y = next(iterator)
                if replay is not None:
                    sx, sy = replay.sample_batch(1, torch.device("cpu"))
                    x, y = collate_batch([*zip(x, y), (sx[0], sy[0])])
                lr = get_lr(step - 1, args.steps, args.lr, args.lr / 10, min(50, args.steps // 10))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with build_autocast_ctx(device, dtype):
                    _, loss, _ = model(x.to(device), y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()

            if step % args.eval_interval != 0 and step != args.steps:
                continue
            training = answer_loss(model, train_probe, device, dtype)
            validation_loss = answer_loss(model, validation, device, dtype)
            if not math.isfinite(validation_loss):
                raise ValueError("验证损失异常，请调低学习率")
            history.append({"step": step, "train_loss": training, "val_loss": validation_loss})
            print(f"Step {step:4d} | Train {training:.4f} | Val {validation_loss:.4f}", flush=True)
            if step > 0 and validation_loss < best_loss:
                best_step = step
                best_loss = validation_loss
                torch.save({"model_state_dict": model.state_dict(), "config": model.config.to_dict(),
                            "step": step, "base_sha256": base_hash}, best_path)

        metrics = {
            "replay_tokens": 32 if args.replay else 0,
            "story_train_sha256": fingerprint(args.story_train) if args.replay else None,
            "base": args.checkpoint.as_posix(), "base_sha256": base_hash,
            "sft_sha256": fingerprint(best_path), "train_sha256": fingerprint(train_path),
            "val_sha256": fingerprint(val_path), "parameters": count, "train_size": len(train_set),
            "val_size": len(val_set), "probe_size": len(probe), "seed": args.seed,
            "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
            "interval": args.eval_interval, "best_step": best_step, "best_val_loss": best_loss,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "dtype": str(dtype or torch.float32), "seconds": round(time.perf_counter() - started, 2),
            "history": history,
        }
        log = Path(tmp) / "metrics.json"
        log.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        best_path.replace(args.output_dir / best_path.name)
        log.replace(args.output_dir / log.name)
    print(f"最佳步数 {best_step}，已保存至 {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/modern/best_model.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/sft"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/sft"))
    parser.add_argument("--steps", type=int, default=3200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--story-train", type=Path, default=Path("data/train.bin"))
    parser.add_argument("--replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="auto")
    train(parser.parse_args())
