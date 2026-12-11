
"""字符级词表。训练时建立映射，预测时加载同一份映射。"""

import json
from collections import Counter


class Vocab:
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self):
        # stoi 是字符到 ID，itos 是 ID 到字符。
        self.stoi = {self.PAD_TOKEN: self.PAD_ID, self.UNK_TOKEN: self.UNK_ID}
        self.itos = {self.PAD_ID: self.PAD_TOKEN, self.UNK_ID: self.UNK_TOKEN}

    def build_vocab(self, texts, min_freq=1):
        """按训练集中字符首次出现的顺序编号，跳过低频字符。"""
        if min_freq < 1:
            raise ValueError("min_freq 必须至少为 1")
        self.__init__()
        counter = Counter()
        for text in texts:
            # Counter 可直接遍历字符串并累计每个字符出现的次数。
            counter.update(str(text).strip())

        for char, freq in counter.items():
            if freq >= min_freq:
                index = len(self.stoi)
                self.stoi[char] = index
                self.itos[index] = char

    def encode(self, text):
        """字典的 get 在字符不存在时返回 UNK_ID。"""
        ids = []
        for char in str(text).strip():
            char_id = self.stoi.get(char, self.UNK_ID)
            ids.append(char_id)
        return ids

    def decode(self, ids):
        """join 把逐个查询出的字符拼成字符串。"""
        chars = []
        for index in ids:
            char = self.itos.get(index, self.UNK_TOKEN)
            chars.append(char)
        return "".join(chars)

    def __len__(self):
        return len(self.stoi)

    def save(self, filepath):
        with open(filepath, "w", encoding="utf-8") as file:
            # 直接保留中文，方便打开 JSON 查看。
            json.dump(self.stoi, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath):
        # 类方法可通过 Vocab.load(...) 直接调用。
        vocab = cls()
        with open(filepath, encoding="utf-8") as file:
            vocab.stoi = json.load(file)
        # JSON 存的是字符到 ID 的映射，读回后再建立反向映射。
        vocab.itos = {}
        for char, index in vocab.stoi.items():
            vocab.itos[index] = char
        return vocab


if __name__ == "__main__":
    vocab = Vocab()
    vocab.build_vocab(["进程与线程的区别", "TCP三次握手的过程"])

    # P 已在 TCP 中出现，因此用 UDX 演示三个未知字母。
    text = "进程和UDX"
    ids = vocab.encode(text)
    decoded = vocab.decode(ids)
    assert ids[:2] == vocab.encode("进程") and ids[2:] == [1, 1, 1, 1]
    assert decoded == "进程<UNK><UNK><UNK><UNK>"
    print(f"词表大小 {len(vocab)}")
    print(f"原句 {text} → ID {ids} → 解码 {decoded}")
