"""三种模型共用的语料规则与采样操作（纯 ASCII 英文剧本对白）。"""

import math
from collections import Counter
from pathlib import Path
import random

import torch


# __file__ 位于 src/lm_data.py，parents[1] 指向项目根目录，不依赖终端当前工作目录。
PROJECT = Path(__file__).resolve().parents[1]
CORPUS = PROJECT / "data" / "corpus.txt"
BOS_ID = 0
EOS_ID = 1
UNK_ID = 2


def read_blocks(path):
    """读取纯文本语料。遇到空行结束一段对白，段内换行保留。"""
    blocks = []
    lines = []
    for raw_line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if line:
            lines.append(line)
        elif lines:
            blocks.append("\n".join(lines))  # join 把列表里的台词行用换行连接起来。
            lines = []
    if lines:
        blocks.append("\n".join(lines))  # 文件末尾也可能没有空行。
    return blocks


def split_blocks(blocks, seed=42):
    """先按整段对白打乱，再切成训练、验证、测试三份（8:1:1）。"""
    if len(blocks) < 10:
        raise ValueError("至少准备 10 段文本，划分后才能让三份数据都有样本。")
    shuffled = list(blocks)  # 复制列表，shuffle 就不会改动调用者的原始顺序。
    random.Random(seed).shuffle(shuffled)
    train_end = len(shuffled) * 8 // 10  # // 表示整除，得到整数索引。
    val_end = len(shuffled) * 9 // 10
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def build_vocab(train_blocks, min_count=2):
    """由训练集构造列表词表，列表位置就是 token 编号。"""
    if min_count < 1:
        raise ValueError("min_count 至少为 1。")
    counts = Counter()
    for block in train_blocks:
        counts.update(block)  # Counter 遍历字符串里的字符，累加每个字符的次数。
    vocab = ["<BOS>", "<EOS>", "<UNK>"]
    for char in sorted(counts):  # 先排序，同一份词表每次会得到相同的编号。
        if counts[char] >= min_count:
            vocab.append(char)
    return vocab


def token_ids(vocab):
    """建立反向字典，让字符快速查到编号。"""
    result = {}
    for index, token in enumerate(vocab):  # enumerate 同时给出列表下标和元素。
        result[token] = index
    return result


def encode_text(text, ids):
    """字典的 get 在遇到未登录字符时使用 UNK 编号。"""
    encoded = []
    for char in text:
        encoded.append(ids.get(char, UNK_ID))
    return encoded


def build_dataset(blocks, vocab, context_size):
    """把每段对白做成若干道下一字符预测题，返回 X (N,T) 与 Y (N,)。"""
    if context_size < 1:
        raise ValueError("context_size 至少为 1。")
    ids = token_ids(vocab)
    inputs = []
    targets = []
    for block in blocks:
        context = [BOS_ID] * context_size
        block_ids = encode_text(block, ids) + [EOS_ID]
        for next_id in block_ids:
            inputs.append(context)
            targets.append(next_id)
            # 切片 [1:] 丢掉最左边的字符，+ 创建新列表，已经存进 inputs 的窗口不会被改写。
            # 窗口为 2 时，[BOS, BOS] -> a，接着 [BOS, a] -> \n。
            context = context[1:] + [next_id]
    # torch.long 是 int64，Embedding 查表和交叉熵的类别编号都用它。
    return torch.tensor(inputs, dtype=torch.long).reshape(-1, context_size), torch.tensor(targets, dtype=torch.long)


def count_transitions(inputs, targets, vocab_size):
    """把窗口为 1 的 X、Y 统计成 counts[当前字符, 下一字符]。"""
    current = inputs.reshape(-1)
    # 二维坐标 (行, 列) 对应扁平编号 行 * 列数 + 列。
    # bincount 会自动累计重复编号，minlength 保证没出现的编号也有位置。
    pair_ids = current * vocab_size + targets
    return torch.bincount(pair_ids, minlength=vocab_size * vocab_size).reshape(vocab_size, vocab_size)


def load_corpus(path, seed, min_count):
    """把读文件、切分整段和建训练词表连起来，让各脚本使用同一口径。"""
    splits = split_blocks(read_blocks(path), seed)
    vocab = build_vocab(splits["train"], min_count)
    return splits, vocab


def sample_next(logits, temperature, generator):
    """按分布抽取下一个编号。BOS 只用于段首的输入窗口。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须是有限正数。")
    # PyTorch 的采样使用同一 CPU 随机数生成器，CUDA 模型也把要抽样的这一行移回 CPU。
    # clone 创建副本，遮掉 BOS 时不会改写调用者的原张量。
    scores = logits.detach().cpu().clone()
    scores[BOS_ID] = -torch.inf
    probabilities = torch.softmax(scores / temperature, dim=0)
    # multinomial 按权重抽取一个 index。item 将单元素张量还原成 Python 整数。
    return torch.multinomial(probabilities, num_samples=1, generator=generator).item()


def is_structured_block(text, ended):
    """判断是否自然形成剧本对白：自行采到 EOS、无 <UNK>、首行为 Speaker: 且后接非空台词。"""
    if not ended or "<UNK>" in text:
        return False
    lines = text.split("\n")
    if len(lines) < 2:
        return False
    speaker = lines[0]
    if len(speaker) < 2 or not speaker.endswith(":"):
        return False
    return all(line.strip() for line in lines[1:])


def record_samples(output_dir, samples):
    """保存原样生成的换行，并统计自然形成的剧本对白段数。"""
    blocks = []
    structured = 0
    for index, (sample, ended) in enumerate(samples, start=1):
        stop = "EOS" if ended else "达到长度上限"
        blocks.append(f"样本 {index}（{stop}）\n{sample}")
        if is_structured_block(sample, ended):
            structured += 1
    (output_dir / "samples.txt").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return {"structured_blocks": structured, "samples": len(samples)}
