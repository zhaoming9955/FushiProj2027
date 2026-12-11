
"""读取 text,label 格式的题干 CSV，并把样本转换成张量。"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.vocab import Vocab

LABEL_NAMES = {
    0: "数据结构",
    1: "计算机组成原理",
    2: "操作系统",
    3: "计算机网络",
}


def encode_text(text, vocab, max_len):
    """单条文本 → 固定长度 (T,) 的 torch.long 张量。"""
    ids = vocab.encode(text)
    ids = ids[:max_len]
    padding_count = max_len - len(ids)
    ids.extend([vocab.PAD_ID] * padding_count)
    return torch.tensor(ids, dtype=torch.long)


def load_csv(csv_path):
    """读取并校验 text,label 格式的 CSV，返回 (texts, labels)。"""
    # 保留空题干为空字符串，支持 Windows 软件导出的 UTF-8 BOM。
    table = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not {"text", "label"}.issubset(table.columns):
        raise ValueError(f"{csv_path} 必须包含 text 和 label 两列")
    if table.empty:
        raise ValueError(f"{csv_path} 没有样本")

    allowed_labels = [str(label) for label in LABEL_NAMES]
    labels = table["label"].str.strip()
    # isin 检查标签是否在允许值里，~ 将 True 和 False 对调。
    invalid = ~labels.isin(allowed_labels)
    if invalid.any():
        row = invalid.idxmax() + 2  # CSV 第一行是列名，数据从第二行开始。
        raise ValueError(f"{csv_path} 第 {row} 条记录的 label 必须是 0～3 的整数")

    return table["text"].tolist(), labels.astype(int).tolist()


class TextDataset(Dataset):
    def __init__(self, csv_path, vocab, max_len=64):
        if max_len < 1:
            raise ValueError("max_len 必须至少为 1")

        self.texts, self.labels = load_csv(csv_path)
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        # DataLoader 自动把 (T,) 和标量标签分别叠成 (B,T) 和 (B,)。
        x = encode_text(self.texts[index], self.vocab, self.max_len)
        y = torch.tensor(self.labels[index], dtype=torch.long)
        return x, y


def main():
    parser = argparse.ArgumentParser(description="检查训练集的分批形状和数据类型")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    train_csv = args.data_dir / "train.csv"
    train_texts, _ = load_csv(train_csv)
    vocab = Vocab()
    vocab.build_vocab(train_texts, min_freq=2)
    dataset = TextDataset(train_csv, vocab)

    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    # iter 产生批次迭代器，next 取其中第一批。
    batch_x, batch_y = next(iter(loader))
    batch_size = min(32, len(dataset))
    assert batch_x.shape == (batch_size, 64) and batch_y.shape == (batch_size,)
    assert batch_x.dtype == batch_y.dtype == torch.long
    print(f"训练集 {len(dataset)} 条，词表 {len(vocab)} 个字符（含特殊符号）")
    print(f"文本 (B,T) {batch_x.shape}，类型 {batch_x.dtype}")
    print(f"标签 (B,)  {batch_y.shape}，类型 {batch_y.dtype}")


if __name__ == "__main__":
    main()
