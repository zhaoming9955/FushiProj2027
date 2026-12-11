"""Day 12–13：用定长上下文预测下一个字符，再反复采样生成英文剧本对白。"""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")  # 输出 PNG 时不需要桌面窗口。
from matplotlib import pyplot as plt
import torch
from torch import nn

from src.lm_data import (
    BOS_ID, CORPUS, EOS_ID, PROJECT, UNK_ID, build_dataset,
    encode_text, load_corpus, record_samples, sample_next, token_ids,
)


class MLPLanguageModel(nn.Module):
    """把 T 个字符的向量按位置拼接，预测词表中的一个字符。"""

    def __init__(self, vocab_size, block_size, embed_dim, hidden_dim, use_batchnorm):
        super().__init__()  # 先初始化 nn.Module，PyTorch 才能登记之后定义的层。
        self.config = {
            "vocab_size": vocab_size,
            "block_size": block_size,
            "embed_dim": embed_dim,
            "hidden_dim": hidden_dim,
            "use_batchnorm": use_batchnorm,
        }
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.hidden = nn.Linear(block_size * embed_dim, hidden_dim)
        # Identity 原样返回输入，关闭 BatchNorm 后 forward 的步骤仍然可以顺序阅读。
        self.normalization = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.Identity()
        self.output = nn.Linear(hidden_dim, vocab_size)
        with torch.no_grad():
            # 带下划线的方法在原张量上修改。初始化时首个预测接近均匀分布，Loss 约为 ln(V)。
            self.output.weight.mul_(0.01)
            self.output.bias.zero_()

    def forward(self, inputs):
        vectors = self.embedding(inputs)  # (B,T) -> (B,T,D)
        joined = vectors.flatten(start_dim=1)  # 保留第 0 维 B，把 T、D 合并为 T*D。
        hidden = self.hidden(joined)  # (B,T*D) -> (B,H)
        hidden = self.normalization(hidden)  # (B,H) -> (B,H)
        hidden = torch.tanh(hidden)
        return self.output(hidden)  # (B,H) -> (B,V)，原始分数 logits。


@torch.no_grad()  # 生成时只看模型输出，不储存梯度信息。
def generate(model, vocab, prefix, max_new_tokens, temperature, generator):
    """把前缀末尾装进窗口，返回生成文本和是否自然采样到 EOS。"""
    model.eval()  # BN 使用训练时积累的统计量，单条输入时也可以推理。
    block_size = model.config["block_size"]
    context = [BOS_ID] * block_size + encode_text(prefix, token_ids(vocab))
    context = context[-block_size:]  # 负下标从右侧取最近的 T 个 token。
    chars = [prefix]
    device = model.output.weight.device

    for _ in range(max_new_tokens):
        # [context] 在外面再套一层列表，制造 B=1 这一批，张量形状是 (1,T)。
        inputs = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(inputs)[0]
        next_id = sample_next(logits, temperature, generator)
        if next_id == EOS_ID:
            return "".join(chars), True
        chars.append("<UNK>" if next_id == UNK_ID else vocab[next_id])
        context = context[1:] + [next_id]
    return "".join(chars), False


def save_checkpoint(path, model, vocab):
    """保存模型配置、词表、参数和 BatchNorm 的运行统计量。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先写同目录临时文件，写完再替换，避免训练中断时留下半个 checkpoint。
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        torch.save({"config": model.config, "vocab": vocab, "state_dict": model.state_dict()}, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)  # 已成功替换时，临时路径本来就不存在。


def load_checkpoint(path, device="cpu"):
    """按保存时的配置重建模型，让推理使用与训练相同的词表编号。"""
    # map_location 允许用 CPU 读取 GPU 训练的模型。weights_only 允许本项目的张量和简单容器。
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # ** 将字典拆成命名参数，例如 {"block_size": 16} 变成 block_size=16。
    model = MLPLanguageModel(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["vocab"]


@torch.no_grad()
def evaluate(model, inputs, targets):
    """给定切分的完整数据，计算每个目标字符的平均交叉熵。"""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total = 0.0
    for start in range(0, len(targets), 512):
        # 最后一批可能不足 512 个样本。先求和，再除以实际 token 数，避免小批次权重过大。
        logits = model(inputs[start:start + 512])
        total += criterion(logits, targets[start:start + 512]).item()
    return total / len(targets)


def save_loss_plot(history, path):
    """保存同一组训练子样本与完整验证集的 Loss 曲线。"""
    steps = [point["step"] for point in history]
    train_losses = [point["train_subset_loss"] for point in history]
    val_losses = [point["val_loss"] for point in history]
    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    axis.plot(steps, train_losses, marker=".", label="Train (fixed subset)")
    axis.plot(steps, val_losses, marker=".", label="Validation (all tokens)")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Mean cross entropy (nats/token)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def parse_arguments():
    parser = argparse.ArgumentParser(description="训练并比较定长字符窗口的 MLP")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=PROJECT / "runs" / "mlp")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--no-batchnorm", action="store_true", help="关闭 BatchNorm，做对照实验")
    parser.add_argument("--steps", type=int, default=3600, help="进行多少次参数更新")
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.003, help="AdamW 学习率")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--test", action="store_true", help="课程最后才报告测试结果")
    args = parser.parse_args()

    for name in ("threads", "min_count", "block_size", "embed_dim", "hidden_dim", "steps", "eval_every"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} 至少为 1")
    if args.batch_size < 1 or (not args.no_batchnorm and args.batch_size < 2):
        parser.error("--batch-size 至少为 1，启用 BatchNorm 时至少为 2")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须是有限正数")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature 必须是有限正数")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 无法使用 CUDA，请改用 --device cpu")
    return args


def train(args, datasets, vocab_size):
    """依验证集 Loss 选择权重，保存训练曲线需要的记录。"""
    train_x, train_y = datasets["train"]
    val_x, val_y = datasets["val"]
    model = MLPLanguageModel(vocab_size, args.block_size, args.embed_dim,
                             args.hidden_dim, not args.no_batchnorm).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    # randperm 产生打乱后的下标，用其前 4096 项作为固定训练观察子集。
    # 单独生成随机数，这份子集不会改变训练 batch 的抽样顺序。
    subset_generator = torch.Generator().manual_seed(args.seed)
    subset_indices = torch.randperm(len(train_y), generator=subset_generator)[:4096].to(args.device)
    small_x = train_x[subset_indices]
    small_y = train_y[subset_indices]
    initial_train = evaluate(model, small_x, small_y)
    initial_val = evaluate(model, val_x, val_y)
    print(f"初始化 Train Loss {initial_train:.4f}，Val Loss {initial_val:.4f}，ln(V) {math.log(vocab_size):.4f}",
          flush=True)

    history = [{"step": 0, "train_subset_loss": initial_train, "val_loss": initial_val}]
    best_val = initial_val
    best_step = 0
    best_state = deepcopy(model.state_dict())
    model.train()  # BatchNorm 改回用当前批次的均值和方差，并更新运行统计量。
    for step in range(1, args.steps + 1):
        # 从训练题的索引中随机抽一批。同一题有可能被抽到多次。
        indices = torch.randint(len(train_y), (args.batch_size,), device=args.device)
        inputs = train_x[indices]
        targets = train_y[indices]
        logits = model(inputs)
        # 交叉熵内部会做 log-softmax，直接传入 logits 和正确字符的整数编号。
        loss = criterion(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % args.eval_every == 0 or step == args.steps:
            train_loss = evaluate(model, small_x, small_y)
            val_loss = evaluate(model, val_x, val_y)
            if not math.isfinite(val_loss):
                raise RuntimeError("验证 Loss 已经不是有限数。请减小 --lr 再试。")
            history.append({"step": step, "train_subset_loss": train_loss, "val_loss": val_loss})
            print(f"step {step:>4}  Train 子集 {train_loss:.4f}  Val {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                # deepcopy 冻结这一时刻的权重。直接记住 state_dict 会引用继续变化的参数。
                best_state = deepcopy(model.state_dict())
            model.train()

    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_step


def main():
    args = parse_arguments()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    splits, vocab = load_corpus(args.corpus, args.seed, args.min_count)
    names = ["train", "val"]
    if args.test:
        names.append("test")
    datasets = {}
    for name in names:
        inputs, targets = build_dataset(splits[name], vocab, args.block_size)
        datasets[name] = (inputs.to(args.device), targets.to(args.device))
    train_x, train_y = datasets["train"]
    print(f"词表 V={len(vocab)}，训练 X {tuple(train_x.shape)}，Y {tuple(train_y.shape)}", flush=True)
    model, history, best_step = train(args, datasets, len(vocab))
    save_checkpoint(args.output / "model.pt", model, vocab)
    save_loss_plot(history, args.output / "loss.png")

    scores = {}
    for name in names:
        inputs, targets = datasets[name]
        loss = evaluate(model, inputs, targets)
        scores[name] = {"loss": loss, "perplexity": math.exp(loss), "tokens": len(targets)}
        print(f"{name:>5}  Loss {loss:.4f}  PPL {math.exp(loss):.2f}")

    generator = torch.Generator().manual_seed(args.seed)
    samples = []
    for _ in range(20):
        samples.append(generate(model, vocab, "", 120, args.temperature, generator))
    format_result = record_samples(args.output, samples)
    print(f"\n第 1 个样本\n{samples[0][0]}\n")
    print(f"自然生成剧本对白 {format_result['structured_blocks']}/{format_result['samples']}。")

    # numel() 给出一个参数张量包含多少个数字，加起来就是总参数量。
    parameter_count = sum(param.numel() for param in model.parameters())
    metrics = {
        "seed": args.seed, "min_count": args.min_count, "settings": model.config,
        "device": args.device, "steps": args.steps, "eval_every": args.eval_every,
        "lr": args.lr, "batch_size": args.batch_size, "temperature": args.temperature,
        "best_step": best_step, "parameters": parameter_count, "scores": scores,
        "history": history, "format": format_result,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"最佳权重来自 step {best_step}，权重、曲线、采样与指标已写入 {args.output}")


# 直接运行脚本才训练，src.app 导入模型时不会开始训练。
if __name__ == "__main__":
    main()
