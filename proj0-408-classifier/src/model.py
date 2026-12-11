
"""两个小模型共用字符 Embedding，便于观察池化与展平的差异。"""

import torch
from torch import nn


class TextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        max_len=64,
        hidden_dim=128,
        num_classes=4,
        dropout=0.5,
        mode="mean",
    ):
        # nn.Module 的初始化必须在登记各层之前调用。
        super().__init__()
        self.mode = mode
        # ID 为 0 的填充向量初始化为零，反向传播时不更新。
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        if mode == "mean":
            self.classifier = nn.Linear(embed_dim, num_classes)
        elif mode == "flatten":
            # Sequential 按顺序调用每一层。Dropout 只在训练模式生效。
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(max_len * embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            raise ValueError(f"未知模式 {mode!r}，请选择 mean 或 flatten")

    def forward(self, x):
        # 查表时，每个字符 ID 对应 D 个数，(B,T) 变为 (B,T,D)。
        embeddings = self.embedding(x)
        if self.mode == "mean":
            # 按 T 维取平均，填充位置的零向量也计入长度。
            features = embeddings.mean(dim=1)
        else:
            # 保留第 0 维的批次，按原顺序串接 T 个向量。
            features = embeddings.flatten(start_dim=1)

        # 输出 (B,4) logits，直接交给 CrossEntropyLoss。
        return self.classifier(features)


def build_model(vocab_size, config):
    return TextClassifier(
        vocab_size=vocab_size,
        embed_dim=config["embed_dim"],
        max_len=config["max_len"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        mode=config["mode"],
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    fake_x = torch.randint(0, 100, (32, 64))
    fake_x[0] = torch.arange(64) % 16
    fake_x[1] = fake_x[0].flip(dims=(0,))

    for mode in ("mean", "flatten"):
        model = TextClassifier(vocab_size=100, mode=mode)
        model.eval()  # 此处比较语序，关闭随机 Dropout。
        with torch.no_grad():
            logits = model(fake_x)
        assert logits.shape == (32, 4)
        same = torch.allclose(logits[0], logits[1], atol=1e-6)
        assert same == (mode == "mean")
        print(f"{mode:7} {fake_x.shape} → {logits.shape}，换序后得分相同 {same}")
