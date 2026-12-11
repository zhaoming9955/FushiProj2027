"""miniGPT 预训练主脚本：Cosine LR Warmup、AMP 混合精度、梯度裁剪、断点续训与双架构对比绘图。"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import torch

from src.config import GPTConfig, VALID_ARCH_MODES, build_preset_config
from src.dataset import MemmapTokenDataset
from src.model import MiniGPT

matplotlib.use("Agg")  # 纯文件渲染 PNG，云服务器无图形界面也可正常保存曲线
import matplotlib.pyplot as plt


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """线性预热（Linear Warmup）+ 余弦退火（Cosine Decay）学习率调度。"""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def resolve_amp_dtype(device: torch.device, amp_arg: str) -> Optional[torch.dtype]:
    """根据设备能力确定混合精度类型：CUDA 优先 bfloat16，老卡（如 T4）回退 float16，CPU 用 fp32。"""
    if device.type != "cuda" or amp_arg == "fp32":
        return None
    if amp_arg == "bf16":
        return torch.bfloat16
    if amp_arg == "fp16":
        return torch.float16
    # auto 模式：Ampere 及以上架构支持 bf16（无需 GradScaler），Turing/T4 自动用 fp16 + GradScaler
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def build_autocast_ctx(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if device.type == "cuda" and amp_dtype is not None:
        return torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


@torch.no_grad()
def evaluate_dataset(
    model: MiniGPT,
    dataset: MemmapTokenDataset,
    batch_size: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """确定性遍历数据集，返回 (平均交叉熵损失, 困惑度 PPL)。"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for x, y in dataset.iter_eval_batches(batch_size=batch_size, device=device, max_batches=max_batches):
        with build_autocast_ctx(device, amp_dtype):
            _, loss, _ = model(x, y)
        assert loss is not None
        n_tokens = y.numel()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))  # 防止极早期高 loss 溢出 exp
    return avg_loss, ppl


def save_json(path: Path, data: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def plot_learning_curve(
    history: Dict[str, List[float]],
    save_path: Path,
    arch_mode: str,
    best_step: int,
) -> None:
    """绘制单次训练的 Train/Val Loss 曲线与学习率调度曲线。"""
    steps = history["step"]
    fig, (loss_ax, lr_ax) = plt.subplots(1, 2, figsize=(12, 4.4))

    loss_ax.plot(steps, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    loss_ax.plot(steps, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    loss_ax.axvline(best_step, color="0.5", linestyle=":", label=f"Best step ({best_step})")
    loss_ax.set(xlabel="Step", ylabel="Cross-Entropy Loss (nats)", title=f"Loss Curve | {arch_mode}")
    loss_ax.grid(alpha=0.25)
    loss_ax.legend()

    lr_ax.plot(steps, history["lr"], color="#d97706", linewidth=2)
    lr_ax.set(xlabel="Step", ylabel="Learning Rate", title="Warmup + Cosine LR Schedule")
    lr_ax.grid(alpha=0.25)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_comparison_curve(
    gpt2_metrics_path: Path,
    modern_metrics_path: Path,
    save_path: Path,
) -> None:
    """叠加绘制 Base GPT (AbsPos+LayerNorm) 与 Modern GPT (RoPE+RMSNorm) 验证曲线。"""
    gpt2_data = json.loads(gpt2_metrics_path.read_text(encoding="utf-8"))
    modern_data = json.loads(modern_metrics_path.read_text(encoding="utf-8"))

    g_hist = gpt2_data["history"]
    m_hist = modern_data["history"]

    fig, (loss_ax, ppl_ax) = plt.subplots(1, 2, figsize=(12, 4.5))

    # 跳过第 0 步初始随机点（Loss ~10.8）以便更清楚观察训练中后段差距
    g_steps = g_hist["step"][1:] if len(g_hist["step"]) > 1 else g_hist["step"]
    m_steps = m_hist["step"][1:] if len(m_hist["step"]) > 1 else m_hist["step"]
    g_val = g_hist["val_loss"][1:] if len(g_hist["val_loss"]) > 1 else g_hist["val_loss"]
    m_val = m_hist["val_loss"][1:] if len(m_hist["val_loss"]) > 1 else m_hist["val_loss"]
    g_ppl = g_hist["val_ppl"][1:] if len(g_hist["val_ppl"]) > 1 else g_hist["val_ppl"]
    m_ppl = m_hist["val_ppl"][1:] if len(m_hist["val_ppl"]) > 1 else m_hist["val_ppl"]

    loss_ax.plot(g_steps, g_val, label="Base GPT (AbsPos + LayerNorm)", marker="o", markersize=3)
    loss_ax.plot(m_steps, m_val, label="Modern GPT (RoPE + RMSNorm)", marker="s", markersize=3)
    loss_ax.set(xlabel="Step", ylabel="Validation Loss", title="Validation Loss Comparison")
    loss_ax.grid(alpha=0.25)
    loss_ax.legend()

    ppl_ax.plot(g_steps, g_ppl, label="Base GPT (AbsPos + LayerNorm)", marker="o", markersize=3)
    ppl_ax.plot(m_steps, m_ppl, label="Modern GPT (RoPE + RMSNorm)", marker="s", markersize=3)
    ppl_ax.set(xlabel="Step", ylabel="Validation Perplexity", title="Validation PPL Comparison")
    ppl_ax.grid(alpha=0.25)
    ppl_ax.legend()

    fig.suptitle("miniGPT Ablation: Base GPT vs Modern GPT (RoPE + RMSNorm)")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train(
    data_dir: Path,
    output_dir: Path,
    config: GPTConfig,
    max_steps: int = 3000,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    warmup_steps: int = 150,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_interval: int = 150,
    train_eval_batches: int = 24,
    seed: int = 42,
    device_arg: str = "auto",
    amp_arg: str = "auto",
    resume: bool = False,
) -> Dict[str, object]:
    """完整预训练流程：初始化 -> AMP/梯度裁剪训练 -> 验证选优 -> 测试集单次评估。"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = resolve_device(device_arg)
    amp_dtype = resolve_amp_dtype(device, amp_arg)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_ds = MemmapTokenDataset(data_dir / "train.bin", block_size=config.block_size)
    val_ds = MemmapTokenDataset(data_dir / "val.bin", block_size=config.block_size)
    test_ds = MemmapTokenDataset(data_dir / "test.bin", block_size=config.block_size)

    model = MiniGPT(config).to(device)
    param_stats = model.count_parameters()
    optimizer = model.configure_optimizers(weight_decay=weight_decay, learning_rate=max_lr)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_model.pth"
    latest_ckpt_path = output_dir / "latest_checkpoint.pth"

    start_step = 1
    best_val_loss = float("inf")
    best_step = 0
    history: Dict[str, List[float]] = {
        "step": [],
        "train_loss": [],
        "val_loss": [],
        "val_ppl": [],
        "lr": [],
    }

    if resume and latest_ckpt_path.exists():
        ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_scaler and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt["step"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        best_step = int(ckpt["best_step"])
        history = ckpt["history"]
        print(f"已从断点恢复：{latest_ckpt_path}，继续执行第 {start_step}/{max_steps} 步")

    print(
        f"开始训练 miniGPT [{config.arch_mode}] | 参数量 {param_stats['total']:,} "
        f"({param_stats['total'] / 1e6:.2f}M) | 设备 {device} | "
        f"AMP {amp_dtype or 'fp32'} | 有效批大小 {batch_size * grad_accum_steps * config.block_size:,} tokens/步"
    )

    sample_gen = torch.Generator().manual_seed(seed + start_step)
    t0 = time.perf_counter()

    # 记录第 0 步（随机初始化）的基线损失，验证初始 Loss ≈ ln(V)
    if not history["step"]:
        init_train_loss, _ = evaluate_dataset(
            model, train_ds, batch_size, device, amp_dtype, max_batches=train_eval_batches
        )
        init_val_loss, init_val_ppl = evaluate_dataset(
            model, val_ds, batch_size, device, amp_dtype, max_batches=None
        )
        history["step"].append(0)
        history["train_loss"].append(round(init_train_loss, 4))
        history["val_loss"].append(round(init_val_loss, 4))
        history["val_ppl"].append(round(init_val_ppl, 2))
        history["lr"].append(round(get_lr(0, max_steps, max_lr, min_lr, warmup_steps), 8))
        print(
            f"Step    0/{max_steps:4d} | Train Loss {init_train_loss:.4f} | "
            f"Val Loss {init_val_loss:.4f} (PPL {init_val_ppl:.2f})"
        )

    for step in range(start_step, max_steps + 1):
        lr = get_lr(step - 1, max_steps, max_lr, min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        optimizer.zero_grad(set_to_none=True)

        for _ in range(grad_accum_steps):
            x, y = train_ds.sample_batch(batch_size=batch_size, device=device, generator=sample_gen)
            with build_autocast_ctx(device, amp_dtype):
                _, loss, _ = model(x, y)
                assert loss is not None
                scaled_loss = loss / grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        # 梯度裁剪：在更新权重前限制全局梯度 L2 范数，防止偶发异常批次冲垮参数。
        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if step % eval_interval == 0 or step == max_steps:
            train_loss, _ = evaluate_dataset(
                model, train_ds, batch_size, device, amp_dtype, max_batches=train_eval_batches
            )
            val_loss, val_ppl = evaluate_dataset(
                model, val_ds, batch_size, device, amp_dtype, max_batches=None
            )
            elapsed = time.perf_counter() - t0
            history["step"].append(step)
            history["train_loss"].append(round(train_loss, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["val_ppl"].append(round(val_ppl, 2))
            history["lr"].append(round(lr, 8))

            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                best_step = step
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config.to_dict(),
                        "step": step,
                        "best_val_loss": best_val_loss,
                    },
                    best_ckpt_path,
                )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                    "config": config.to_dict(),
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "best_step": best_step,
                    "history": history,
                },
                latest_ckpt_path,
            )

            marker = " *" if is_best else ""
            print(
                f"Step {step:4d}/{max_steps:4d} | lr {lr:.2e} | grad {float(grad_norm):.2f} | "
                f"Train {train_loss:.4f} | Val {val_loss:.4f} (PPL {val_ppl:6.2f}) | "
                f"{elapsed:5.1f}s{marker}"
            )

    total_time_sec = time.perf_counter() - t0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0
    )

    # 加载验证最优权重，在从未参与调参与选优的测试集上仅评估一次。
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_ppl = evaluate_dataset(
        model, test_ds, batch_size, device, amp_dtype, max_batches=None
    )

    plot_learning_curve(history, output_dir / "learning_curve.png", config.arch_mode, best_step)

    metrics: Dict[str, object] = {
        "arch_mode": config.arch_mode,
        "config": config.to_dict(),
        "parameters": param_stats,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32",
        "training": {
            "max_steps": max_steps,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "tokens_per_step": batch_size * grad_accum_steps * config.block_size,
            "total_train_tokens": max_steps * batch_size * grad_accum_steps * config.block_size,
            "max_lr": max_lr,
            "min_lr": min_lr,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "seed": seed,
            "elapsed_sec": round(total_time_sec, 1),
            "peak_vram_mb": peak_vram_mb,
        },
        "best_step": best_step,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 2),
        "test_loss": round(test_loss, 4),
        "test_ppl": round(test_ppl, 2),
        "history": history,
    }
    save_json(output_dir / "metrics.json", metrics)

    print(
        f"训练结束 [{config.arch_mode}] | 最优步 {best_step} | "
        f"Best Val Loss {best_val_loss:.4f} (PPL {metrics['best_val_ppl']:.2f}) | "
        f"Test Loss {test_loss:.4f} (PPL {test_ppl:.2f}) | "
        f"耗时 {total_time_sec:.1f}s | 峰值显存 {peak_vram_mb:.1f} MB"
    )
    return metrics


def run_smoke_test() -> None:
    """快速冒烟自测：验证 LR 曲线、2 步训练 + 断点续训 + 测试评估 + 曲线绘制无报错。"""
    # 1. 校验学习率预热与余弦退火边界
    assert math.isclose(get_lr(0, 100, 1e-3, 1e-4, warmup_steps=10), 1e-4, rel_tol=1e-6)
    assert math.isclose(get_lr(9, 100, 1e-3, 1e-4, warmup_steps=10), 1e-3, rel_tol=1e-6)
    assert math.isclose(get_lr(100, 100, 1e-3, 1e-4, warmup_steps=10), 1e-4, rel_tol=1e-6)

    # 2. 在临时目录跑微型模型 + 断点续训，不污染真实 checkpoints/
    with TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        data_dir = tmp / "data"
        data_dir.mkdir()
        rng = np.random.default_rng(42)
        for split in ("train", "val", "test"):
            rng.integers(0, 64, size=512, dtype=np.uint16).tofile(data_dir / f"{split}.bin")

        tiny_cfg = GPTConfig(
            vocab_size=64,
            block_size=16,
            n_layer=2,
            n_head=2,
            n_embd=32,
            dropout=0.0,
            arch_mode="modern",
        )
        out_dir = tmp / "ckpt"
        train(
            data_dir=data_dir,
            output_dir=out_dir,
            config=tiny_cfg,
            max_steps=2,
            batch_size=4,
            eval_interval=2,
            train_eval_batches=2,
            device_arg="cpu",
        )
        metrics = train(
            data_dir=data_dir,
            output_dir=out_dir,
            config=tiny_cfg,
            max_steps=4,
            batch_size=4,
            eval_interval=2,
            train_eval_batches=2,
            device_arg="cpu",
            resume=True,
        )
        assert (out_dir / "best_model.pth").exists()
        assert (out_dir / "learning_curve.png").exists()
        assert metrics["history"]["step"][-1] == 4
        assert math.isfinite(float(metrics["test_loss"]))

    print("train.py 冒烟自测通过（LR 调度、训练更新、断点续训与画图全部正常）！")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预训练 miniGPT 并记录实验指标与曲线")
    parser.add_argument("--arch", choices=VALID_ARCH_MODES, default="gpt2", help="架构模式")
    parser.add_argument("--preset", choices=("17m", "30m"), default="17m", help="参数档位")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="含 .bin 文件的目录")
    parser.add_argument("--output-dir", type=Path, default=None, help="产物目录（默认 checkpoints/<arch>）")
    parser.add_argument("--max-steps", type=int, default=3000, help="总优化步数")
    parser.add_argument("--batch-size", type=int, default=32, help="单微批大小")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--lr", type=float, default=6e-4, help="峰值学习率")
    parser.add_argument("--min-lr", type=float, default=6e-5, help="余弦退火最小学习率")
    parser.add_argument("--warmup-steps", type=int, default=150, help="线性预热步数")
    parser.add_argument("--weight-decay", type=float, default=0.1, help="2D 权重衰减系数")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout 比例")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪最大范数")
    parser.add_argument("--eval-interval", type=int, default=150, help="每隔多少步评估一次验证集")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--amp-dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--resume", action="store_true", help="从 latest_checkpoint.pth 断点续训")
    parser.add_argument("--compare", action="store_true", help="将 gpt2 与 modern 的曲线叠加绘图")
    parser.add_argument("--smoke-test", action="store_true", help="运行离线微型自测，不改动 checkpoints/")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
    elif args.compare:
        plot_comparison_curve(
            Path("checkpoints/gpt2/metrics.json"),
            Path("checkpoints/modern/metrics.json"),
            Path("checkpoints/comparison_curve.png"),
        )
        print("对比曲线已保存至 checkpoints/comparison_curve.png")
    else:
        cfg = build_preset_config(args.preset, arch_mode=args.arch)
        cfg.dropout = args.dropout
        out_dir = args.output_dir if args.output_dir is not None else Path("checkpoints") / args.arch
        train(
            data_dir=args.data_dir,
            output_dir=out_dir,
            config=cfg,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            max_lr=args.lr,
            min_lr=args.min_lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            eval_interval=args.eval_interval,
            seed=args.seed,
            device_arg=args.device,
            amp_arg=args.amp_dtype,
            resume=args.resume,
        )
        # 若两组架构结果均已齐备，自动刷新对比图。
        gpt2_m = Path("checkpoints/gpt2/metrics.json")
        modern_m = Path("checkpoints/modern/metrics.json")
        if gpt2_m.exists() and modern_m.exists():
            plot_comparison_curve(gpt2_m, modern_m, Path("checkpoints/comparison_curve.png"))
            print("已自动更新双架构对比图：checkpoints/comparison_curve.png")
