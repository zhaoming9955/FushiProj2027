"""下载/读取语料、清洗去重、防泄漏划分，并用 tiktoken (gpt2) 编码为 uint16 二进制文件。"""

import argparse
import json
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
import tiktoken

TINYSTORIES_MIRRORS: Tuple[str, ...] = (
    "https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
)
EOT_MARKER = "<|endoftext|>"
DEFAULT_RAW_PATH = Path("data/raw/tinystories_subset.txt")
DEFAULT_OUT_DIR = Path("data")
DEFAULT_DOWNLOAD_BYTES = 6_500_000  # 流式拉取约 6.5 MB（约 5,000+ 篇短故事，约 120 万 BPE tokens）


def download_tinystories_slice(
    dest_path: Path,
    max_bytes: int = DEFAULT_DOWNLOAD_BYTES,
    mirrors: Sequence[str] = TINYSTORIES_MIRRORS,
    timeout: int = 30,
) -> Path:
    """流式下载 TinyStoriesV2-GPT4-valid.txt 的前 max_bytes 字节并保存到本地。"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None

    for url in mirrors:
        try:
            print(f"正在从镜像流式下载语料（目标 {max_bytes / 1e6:.1f} MB）：{url}")
            with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                resp.raise_for_status()
                chunks: List[bytes] = []
                total = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    remaining = max_bytes - total
                    if remaining <= 0:
                        break
                    chunks.append(chunk[:remaining])
                    total += min(len(chunk), remaining)
                    if total >= max_bytes:
                        break
            raw_bytes = b"".join(chunks)
            # 截断到最后一个完整 <|endoftext|> 分隔符之前，避免末尾残篇。
            marker_bytes = EOT_MARKER.encode("utf-8")
            last_marker = raw_bytes.rfind(marker_bytes)
            if last_marker != -1:
                raw_bytes = raw_bytes[: last_marker + len(marker_bytes)]
            dest_path.write_bytes(raw_bytes)
            print(f"下载完成：{dest_path}（{len(raw_bytes) / 1e6:.2f} MB）")
            return dest_path
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"镜像访问失败，切换下一个源：{exc}")

    raise RuntimeError(f"所有语料镜像均下载失败，最后一次错误：{last_error}")


def _looks_like_clean_start(text: str) -> bool:
    """过滤切片开头可能出现的半截残句（如 TinyStoriesV2 首行 'u don't...'）。"""
    if not text:
        return False
    first = text[0]
    # 英文故事应以大写字母或引号开头；同时兼容自定义中文语料（CJK 汉字）。
    if first.isupper() or first in ('"', "'", "“", "‘", "「", "『"):
        return True
    if "\u4e00" <= first <= "\u9fff":
        return True
    return False


def split_and_clean_docs(
    raw_text: str,
    min_chars: int = 80,
) -> Tuple[List[str], Dict[str, int]]:
    """按文档边界拆分、清洗并去重，返回 (干净且去重后的文档列表, 清洗统计)。"""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if EOT_MARKER in text:
        raw_docs = text.split(EOT_MARKER)
    else:
        # 若用户传入不含 <|endoftext|> 的自定义纯文本，则按空行拆段。
        raw_docs = re.split(r"\n\s*\n", text)

    cleaned: List[str] = []
    seen_keys = set()
    stats = {
        "raw_docs": len(raw_docs),
        "dropped_short": 0,
        "dropped_bad_start": 0,
        "dropped_duplicate": 0,
    }

    for doc in raw_docs:
        doc = doc.strip()
        # 折叠多余连续空行，保留段落内部正常换行。
        doc = re.sub(r"\n{3,}", "\n\n", doc)
        if len(doc) < min_chars:
            stats["dropped_short"] += 1
            continue
        if not _looks_like_clean_start(doc):
            stats["dropped_bad_start"] += 1
            continue

        # 归一化空白与大小写作为去重键，避免仅空白差异的重复故事泄漏到验证/测试集。
        dedup_key = re.sub(r"\s+", " ", doc).casefold()
        if dedup_key in seen_keys:
            stats["dropped_duplicate"] += 1
            continue
        seen_keys.add(dedup_key)
        cleaned.append(doc)

    stats["kept_docs"] = len(cleaned)
    return cleaned, stats


def split_train_val_test(
    docs: Sequence[str],
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """按文档粒度随机划分 Train / Val / Test，保证同一篇故事绝不跨集泄漏。"""
    if len(docs) < 3:
        raise ValueError(f"有效文档数 ({len(docs)}) 过少，至少需要 3 篇才能划分三集合")
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and val_ratio + test_ratio < 0.8):
        raise ValueError("val_ratio 与 test_ratio 比例不合法")

    shuffled = list(docs)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_val = max(1, int(n_total * val_ratio))
    n_test = max(1, int(n_total * test_ratio))
    n_train = n_total - n_val - n_test
    if n_train < 1:
        raise ValueError("划分后训练集为空，请增大语料规模或调小验证/测试比例")

    train_docs = shuffled[:n_train]
    val_docs = shuffled[n_train : n_train + n_val]
    test_docs = shuffled[n_train + n_val :]
    return train_docs, val_docs, test_docs


def encode_docs_to_uint16(
    docs: Sequence[str],
    encoding_name: str = "gpt2",
) -> np.ndarray:
    """使用 tiktoken 将每篇文档编码为 BPE token ID，篇末追加 <|endoftext|> 并转为 uint16。"""
    enc = tiktoken.get_encoding(encoding_name)
    if enc.n_vocab > np.iinfo(np.uint16).max + 1:
        raise ValueError(
            f"词表大小 {enc.n_vocab} 超出 uint16 上限 (65536)，无法用 uint16 存储"
        )

    eot = enc.eot_token
    all_ids: List[int] = []
    for doc in docs:
        # encode_ordinary 避免正文里万一出现字面量 '<|endoftext|>' 触发异常。
        ids = enc.encode_ordinary(doc)
        all_ids.extend(ids)
        all_ids.append(eot)

    return np.array(all_ids, dtype=np.uint16)


def prepare_dataset(
    input_path: Optional[Path] = None,
    output_dir: Path = DEFAULT_OUT_DIR,
    max_bytes: int = DEFAULT_DOWNLOAD_BYTES,
    min_chars: int = 80,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
    encoding_name: str = "gpt2",
) -> Dict[str, object]:
    """端到端数据准备：获取原始语料 -> 清洗去重 -> 三分划分 -> BPE 落盘。"""
    raw_path = input_path if input_path is not None else DEFAULT_RAW_PATH
    if not raw_path.exists():
        if input_path is not None:
            raise FileNotFoundError(f"找不到指定的自定义语料文件：{input_path}")
        download_tinystories_slice(raw_path, max_bytes=max_bytes)

    raw_text = raw_path.read_text(encoding="utf-8")
    docs, clean_stats = split_and_clean_docs(raw_text, min_chars=min_chars)
    train_docs, val_docs, test_docs = split_train_val_test(
        docs, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding(encoding_name)

    splits = {"train": train_docs, "val": val_docs, "test": test_docs}
    split_meta: Dict[str, Dict[str, float]] = {}

    for split_name, split_docs in splits.items():
        token_arr = encode_docs_to_uint16(split_docs, encoding_name=encoding_name)
        bin_path = output_dir / f"{split_name}.bin"
        token_arr.tofile(bin_path)
        split_meta[split_name] = {
            "docs": len(split_docs),
            "tokens": int(token_arr.size),
            "avg_tokens_per_doc": round(token_arr.size / len(split_docs), 2),
            "file_bytes": int(bin_path.stat().st_size),
        }

    meta: Dict[str, object] = {
        "source_file": raw_path.name,
        "tokenizer": f"tiktoken:{encoding_name}",
        "vocab_size": enc.n_vocab,
        "eot_token": enc.eot_token,
        "dtype": "uint16",
        "seed": seed,
        "min_chars": min_chars,
        "clean_stats": clean_stats,
        "splits": split_meta,
        "total_tokens": sum(int(v["tokens"]) for v in split_meta.values()),
    }

    meta_path = output_dir / "meta.json"
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


def run_self_test() -> None:
    """纯内存离线自测：验证残句过滤、去重防泄漏、三分无重叠及 uint16 往返一致。"""
    fake_corpus = EOT_MARKER.join(
        [
            "u don't start with uppercase, so this broken head fragment must be dropped cleanly.",
            "Too short.",
            "Once upon a time, a curious little cat named Milo found a shiny blue key in the garden and smiled.",
            "Once upon a time,   a curious little cat named Milo found a shiny blue key in the garden and smiled.",
            "One sunny morning, Lily built a tiny wooden boat and sailed it gently across the clear pond near home.",
            "Timmy loved counting bright stars every night before bed while his mother read him a warm bedtime story.",
            "In a quiet green forest, a brave rabbit shared sweet carrots with a shy squirrel under the tall oak tree.",
            "A happy puppy chased a yellow butterfly around the backyard until both rested softly on the warm grass.",
        ]
    )

    docs, stats = split_and_clean_docs(fake_corpus, min_chars=50)
    assert stats["dropped_bad_start"] == 1
    assert stats["dropped_short"] == 1
    assert stats["dropped_duplicate"] == 1
    assert len(docs) == 5

    train_d, val_d, test_d = split_train_val_test(docs, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert len(train_d) == 3 and len(val_d) == 1 and len(test_d) == 1
    assert set(train_d).isdisjoint(val_d)
    assert set(train_d).isdisjoint(test_d)
    assert set(val_d).isdisjoint(test_d)

    with TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        sample_raw = tmp_path / "sample.txt"
        sample_raw.write_text(fake_corpus, encoding="utf-8")
        meta = prepare_dataset(
            input_path=sample_raw,
            output_dir=tmp_path / "out",
            min_chars=50,
            val_ratio=0.2,
            test_ratio=0.2,
            seed=42,
        )
        train_ids = np.fromfile(tmp_path / "out" / "train.bin", dtype=np.uint16)
        enc = tiktoken.get_encoding("gpt2")
        decoded = enc.decode(train_ids.tolist())
        assert decoded.count(EOT_MARKER) == 3
        assert meta["vocab_size"] == 50257

    print("prepare_data.py 离线自测通过（残句拦截、去重、无泄漏划分、uint16 往返一致）！")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="准备 miniGPT BPE 二进制数据集")
    parser.add_argument("--input", type=Path, default=None, help="自定义 UTF-8 原始语料路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_DOWNLOAD_BYTES,
        help="从 TinyStories 镜像流式截取的最大字节数",
    )
    parser.add_argument("--min-chars", type=int, default=80, help="过滤短于该字符数的片段")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.05, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="划分随机种子")
    parser.add_argument("--self-test", action="store_true", help="仅运行内存离线自测")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_self_test()
    if not args.self_test:
        meta = prepare_dataset(
            input_path=args.input,
            output_dir=args.output_dir,
            max_bytes=args.max_bytes,
            min_chars=args.min_chars,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        print(
            f"数据准备完成！总 token 数：{meta['total_tokens']:,} | "
            f"保留文档：{meta['clean_stats']['kept_docs']:,} 篇 "
            f"(过滤残句 {meta['clean_stats']['dropped_bad_start']}，"
            f"过短 {meta['clean_stats']['dropped_short']}，"
            f"去重 {meta['clean_stats']['dropped_duplicate']})"
        )
        for name, info in meta["splits"].items():
            print(
                f"  - {name:5}: {info['docs']:5,} 篇 | {info['tokens']:9,} tokens | "
                f"均长 {info['avg_tokens_per_doc']:6.1f} tokens/篇 | "
                f"{info['file_bytes'] / 1e6:.2f} MB"
            )
