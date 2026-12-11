"""miniGPT 自回归推理脚本：Greedy / Temperature / Top-K / Top-P 解码、KV Cache 加速对比与交互续写。"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import tiktoken
import torch
import torch.nn.functional as F

from src.config import GPTConfig
from src.model import MiniGPT

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.95,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """根据最后一步的词表打分 logits (B, V) 采样下一个 token ID，返回形状 (B, 1)。"""
    if temperature <= 0.0:
        # 贪心解码（Greedy）：始终选分数最高的候选，结果完全确定。
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits.float() / float(temperature)
    vocab_size = scaled.size(-1)

    # 1. Top-K 截断：只保留分数最高的 K 个候选，其余置为 -inf。
    if top_k is not None and 0 < top_k < vocab_size:
        kth_values = torch.topk(scaled, k=top_k, dim=-1).values[:, -1:]
        scaled = scaled.masked_fill(scaled < kth_values, float("-inf"))

    # 2. Top-P（Nucleus 核采样）：按概率从高到低累加，保留覆盖累积概率 p 的最小集合。
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # (cum_probs - sorted_probs) > top_p 等价于把阈值判断右移 1 位：
        # 首次跨过 top_p 的那个 token 会被保留，且第 0 位强制保留，避免整行全被屏蔽。
        remove_mask = (cum_probs - sorted_probs) > top_p
        remove_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))

        # 将过滤后的分数按原下标写回词表顺序。
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_tokens(
    model: MiniGPT,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.95,
    use_kv_cache: bool = True,
    stop_token_id: Optional[int] = 50256,
    seed: Optional[int] = None,
) -> List[int]:
    """自回归逐 token 生成，支持关闭或开启 KV Cache。"""
    if not prompt_ids:
        raise ValueError("prompt_ids 不能为空，至少需要 1 个起始 token")

    model.eval()
    device = next(model.parameters()).device
    block_size = model.config.block_size

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    # 若提示词超过模型最大上下文，只保留最右侧的 block_size 个 token。
    idx = torch.tensor([list(prompt_ids[-block_size:])], dtype=torch.long, device=device)
    generated: List[int] = list(prompt_ids)

    if not use_kv_cache:
        for _ in range(max_new_tokens):
            ctx = idx[:, -block_size:]
            logits, _, _ = model(ctx, kv_caches=None, start_pos=0)
            next_id = sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            token_int = int(next_id.item())
            if stop_token_id is not None and token_int == stop_token_id:
                break
            generated.append(token_int)
            idx = torch.cat((idx, next_id), dim=1)
        return generated

    # KV Cache 模式分两阶段：
    # 阶段 1（Prefill 预填充）：一次性把整段 Prompt 喂进模型，建立每层的历史 (K, V)。
    logits, _, kv_caches = model(idx, kv_caches=None, start_pos=0)
    cur_len = idx.size(1)

    for _ in range(max_new_tokens):
        next_id = sample_next_token(
            logits[:, -1, :],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        token_int = int(next_id.item())
        if stop_token_id is not None and token_int == stop_token_id:
            break
        generated.append(token_int)
        idx = torch.cat((idx, next_id), dim=1)

        if cur_len < block_size:
            # 阶段 2（Decode 增量解码）：每步只送入刚生成的 1 个新 token，复用历史 KV。
            logits, _, kv_caches = model(next_id, kv_caches=kv_caches, start_pos=cur_len)
            cur_len += 1
        else:
            # 超出 block_size 上限时回退为滑动窗口重算预填充。
            window = idx[:, -block_size:]
            logits, _, kv_caches = model(window, kv_caches=None, start_pos=0)
            cur_len = window.size(1)

    return generated


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> MiniGPT:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = GPTConfig.from_dict(ckpt["config"])
    model = MiniGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_kv_cache(
    model: MiniGPT,
    prompt_ids: Sequence[int],
    lengths: Sequence[int] = (64, 128, 220),
    repeats: int = 3,
) -> Dict[str, object]:
    """在同一模型和同一 Prompt 下，验证 KV Cache 数值等价性并实测不同生成长度的加速比。"""
    device = next(model.parameters()).device
    max_allowed = model.config.block_size - len(prompt_ids)
    valid_lengths = [n for n in lengths if 0 < n <= max_allowed]
    if not valid_lengths:
        raise ValueError(f"提示词长度 {len(prompt_ids)} 过长，无法在 block_size={model.config.block_size} 内测速")

    # 预热 GPU 内核，排除首次 CUDA kernel 编译耗时干扰。
    _ = generate_tokens(model, prompt_ids, max_new_tokens=8, temperature=0.0, use_kv_cache=False, stop_token_id=None)
    _ = generate_tokens(model, prompt_ids, max_new_tokens=8, temperature=0.0, use_kv_cache=True, stop_token_id=None)
    _sync_if_cuda(device)

    results: List[Dict[str, object]] = []
    for n_new in valid_lengths:
        # 1. 严格等价性断言：关闭与开启 KV Cache 的贪心生成序列必须逐 token 一致。
        out_no_cache = generate_tokens(
            model, prompt_ids, max_new_tokens=n_new, temperature=0.0, use_kv_cache=False, stop_token_id=None
        )
        out_with_cache = generate_tokens(
            model, prompt_ids, max_new_tokens=n_new, temperature=0.0, use_kv_cache=True, stop_token_id=None
        )
        exact_match = out_no_cache == out_with_cache
        assert exact_match, f"生成长度 {n_new} 时 KV Cache 与全量重算输出不一致！"

        # 2. 分别重复测速取平均。
        no_cache_times: List[float] = []
        kv_cache_times: List[float] = []
        for _ in range(repeats):
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            generate_tokens(
                model, prompt_ids, max_new_tokens=n_new, temperature=0.0, use_kv_cache=False, stop_token_id=None
            )
            _sync_if_cuda(device)
            no_cache_times.append((time.perf_counter() - t0) * 1000.0)

            _sync_if_cuda(device)
            t0 = time.perf_counter()
            generate_tokens(
                model, prompt_ids, max_new_tokens=n_new, temperature=0.0, use_kv_cache=True, stop_token_id=None
            )
            _sync_if_cuda(device)
            kv_cache_times.append((time.perf_counter() - t0) * 1000.0)

        avg_no_ms = sum(no_cache_times) / repeats
        avg_kv_ms = sum(kv_cache_times) / repeats
        results.append(
            {
                "new_tokens": n_new,
                "exact_match": exact_match,
                "no_cache_ms": round(avg_no_ms, 2),
                "kv_cache_ms": round(avg_kv_ms, 2),
                "no_cache_tok_s": round(n_new / (avg_no_ms / 1000.0), 1),
                "kv_cache_tok_s": round(n_new / (avg_kv_ms / 1000.0), 1),
                "speedup": round(avg_no_ms / max(avg_kv_ms, 1e-6), 2),
            }
        )

    return {
        "arch_mode": model.config.arch_mode,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "prompt_tokens": len(prompt_ids),
        "repeats": repeats,
        "rows": results,
    }


def plot_kv_benchmark(bench: Dict[str, object], save_path: Path) -> None:
    rows = bench["rows"]
    labels = [f"{r['new_tokens']} tokens" for r in rows]
    no_ms = [r["no_cache_ms"] for r in rows]
    kv_ms = [r["kv_cache_ms"] for r in rows]
    speedups = [r["speedup"] for r in rows]

    x = list(range(len(labels)))
    width = 0.35

    fig, (lat_ax, spd_ax) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    lat_ax.bar([i - width / 2 for i in x], no_ms, width=width, label="Without KV Cache", color="#94a3b8")
    lat_ax.bar([i + width / 2 for i in x], kv_ms, width=width, label="With KV Cache", color="#2563eb")
    lat_ax.set_xticks(x)
    lat_ax.set_xticklabels(labels)
    lat_ax.set(ylabel="Latency (ms)", title="Generation Latency (Lower is Better)")
    lat_ax.grid(axis="y", alpha=0.25)
    lat_ax.legend()

    bars = spd_ax.bar(labels, speedups, color="#059669", width=0.45)
    for bar, sp in zip(bars, speedups):
        spd_ax.text(bar.get_x() + bar.get_width() / 2, sp + 0.05, f"{sp:.2f}x", ha="center", va="bottom")
    spd_ax.set(ylabel="Speedup (x)", title="KV Cache Speedup Ratio")
    spd_ax.set_ylim(0, max(speedups) * 1.25)
    spd_ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"KV Cache Benchmark | {bench['arch_mode']} on {bench['device']}")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def demo_sampling_strategies(
    model: MiniGPT,
    prompt: str,
    enc: tiktoken.Encoding,
    max_new_tokens: int = 160,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """同一提示词下对比四种典型解码策略。"""
    strategies: List[Tuple[str, float, Optional[int], Optional[float]]] = [
        ("Greedy (T=0.0)", 0.0, None, None),
        ("Conservative (T=0.7, Top-K=40)", 0.7, 40, None),
        ("Nucleus (T=0.85, Top-P=0.90)", 0.85, None, 0.90),
        ("High-Temp (T=1.25, Top-P=0.95)", 1.25, None, 0.95),
    ]
    prompt_ids = enc.encode_ordinary(prompt)
    outputs: List[Dict[str, object]] = []

    for label, temp, top_k, top_p in strategies:
        token_ids = generate_tokens(
            model,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            use_kv_cache=True,
            stop_token_id=enc.eot_token,
            seed=seed,
        )
        text = enc.decode(token_ids)
        outputs.append(
            {
                "strategy": label,
                "temperature": temp,
                "top_k": top_k,
                "top_p": top_p,
                "generated_tokens": len(token_ids) - len(prompt_ids),
                "text": text,
            }
        )
    return outputs


def run_smoke_test() -> None:
    """离线冒烟自测：验证 Greedy 确定性、Top-K/Top-P 过滤合法性与 KV Cache 全等价。"""
    torch.manual_seed(42)
    logits = torch.tensor([[0.1, 2.0, 5.0, 3.0, -1.0, 4.0]])

    # 1. Greedy 必须选中最大值下标 2
    assert int(sample_next_token(logits, temperature=0.0).item()) == 2

    # 2. Top-K=2 只能采样到下标 {2, 5}
    gen = torch.Generator().manual_seed(0)
    sampled_k = {int(sample_next_token(logits, temperature=1.0, top_k=2, top_p=None, generator=gen).item()) for _ in range(30)}
    assert sampled_k.issubset({2, 5})

    # 3. Top-P 极端小阈值下仍至少保留最高概率 token（下标 2），不出现 NaN
    assert int(sample_next_token(logits, temperature=1.0, top_k=None, top_p=0.01, generator=gen).item()) == 2

    # 4. 对两种架构验证 KV Cache 与无 Cache 贪心输出完全一致
    for mode in ("gpt2", "modern"):
        cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0, arch_mode=mode)
        model = MiniGPT(cfg)
        prompt_ids = [1, 5, 9, 12]
        out_plain = generate_tokens(model, prompt_ids, max_new_tokens=16, temperature=0.0, use_kv_cache=False, stop_token_id=None)
        out_cache = generate_tokens(model, prompt_ids, max_new_tokens=16, temperature=0.0, use_kv_cache=True, stop_token_id=None)
        assert out_plain == out_cache and len(out_plain) == 20

    print("generate.py 冒烟自测通过（Greedy、Top-K、Top-P、双架构 KV Cache 等价性均正常）！")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="miniGPT 文本生成、解码策略对比与 KV Cache 测速")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/modern/best_model.pth"),
        help="模型权重路径",
    )
    parser.add_argument("--prompt", type=str, default=None, help="单次续写提示词（不传则进入交互模式）")
    parser.add_argument("--max-new-tokens", type=int, default=160, help="最多新生成 token 数")
    parser.add_argument("--temperature", type=float, default=0.8, help="温度（<=0 为贪心解码）")
    parser.add_argument("--top-k", type=int, default=40, help="Top-K 截断（0 表示关闭）")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-P 核采样阈值（>=1 表示关闭）")
    parser.add_argument("--no-kv-cache", action="store_true", help="关闭 KV Cache（全量重算）")
    parser.add_argument("--seed", type=int, default=42, help="采样随机种子")
    parser.add_argument("--device", type=str, default="auto", help="auto / cuda / cpu")
    parser.add_argument("--demo-sampling", action="store_true", help="对比 4 种解码策略并保存样张")
    parser.add_argument("--benchmark-kv", action="store_true", help="实测 KV Cache 延迟与加速比并绘图")
    parser.add_argument("--smoke-test", action="store_true", help="运行离线冒烟自测")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
        model = load_model_from_checkpoint(args.checkpoint, device=device)
        enc = tiktoken.get_encoding("gpt2")

        if args.benchmark_kv:
            bench_prompt = args.prompt or "Once upon a time, there was a little girl named Lily."
            bench = benchmark_kv_cache(model, enc.encode_ordinary(bench_prompt))
            out_json = args.checkpoint.parent / "kv_benchmark.json"
            out_json.write_text(json.dumps(bench, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            plot_kv_benchmark(bench, Path("checkpoints/kv_cache_speedup.png"))
            print(f"KV Cache 基准测试完成 [{bench['arch_mode']} | {bench['device']}]（全部数值 100% 一致）：")
            for row in bench["rows"]:
                print(
                    f"  生成 {row['new_tokens']:3d} tokens | 无 Cache {row['no_cache_ms']:7.2f} ms ({row['no_cache_tok_s']:6.1f} tok/s) | "
                    f"有 Cache {row['kv_cache_ms']:6.2f} ms ({row['kv_cache_tok_s']:6.1f} tok/s) | 加速 {row['speedup']:.2f}x"
                )
        elif args.demo_sampling:
            demo_prompt = args.prompt or "Once upon a time, a little girl named Lily"
            samples = demo_sampling_strategies(
                model,
                prompt=demo_prompt,
                enc=enc,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
            )
            out_json = args.checkpoint.parent / "samples.json"
            out_json.write_text(json.dumps({"prompt": demo_prompt, "samples": samples}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for item in samples:
                print("=" * 72)
                print(f"[{item['strategy']}]（新生成 {item['generated_tokens']} tokens）")
                print(item["text"])
        elif args.prompt is not None:
            top_k = args.top_k if args.top_k > 0 else None
            top_p = args.top_p if 0.0 < args.top_p < 1.0 else None
            ids = generate_tokens(
                model,
                prompt_ids=enc.encode_ordinary(args.prompt),
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=top_k,
                top_p=top_p,
                use_kv_cache=not args.no_kv_cache,
                stop_token_id=enc.eot_token,
                seed=args.seed,
            )
            print(enc.decode(ids))
        else:
            print(f"已加载 {args.checkpoint}（{model.config.arch_mode}），输入英文故事开头按回车续写，输入 q 退出：")
            top_k = args.top_k if args.top_k > 0 else None
            top_p = args.top_p if 0.0 < args.top_p < 1.0 else None
            while True:
                try:
                    user_prompt = input("\nPrompt > ").strip()
                except EOFError:
                    break
                if not user_prompt or user_prompt.lower() in ("q", "quit", "exit"):
                    break
                ids = generate_tokens(
                    model,
                    prompt_ids=enc.encode_ordinary(user_prompt),
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=top_k,
                    top_p=top_p,
                    use_kv_cache=not args.no_kv_cache,
                    stop_token_id=enc.eot_token,
                )
                print("\n" + enc.decode(ids))
