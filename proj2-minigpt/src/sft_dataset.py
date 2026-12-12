"""第 9 步：问题放进上下文，只有答案和结束符参与交叉熵。"""
import json
from pathlib import Path

import tiktoken
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

IGNORE = -100


def format_prompt(context, question):
    """训练、测试、前端用同一份模板。推理时只传故事和问题。"""
    if not context.strip() or not question.strip():
        raise ValueError("故事和问题都需要填写")
    return f"Question: {question.strip()}\nStory: {context.strip()}\nAnswer:"


def encode_pair(prompt_ids, answer_ids, eos, block_size):
    """先右移一位，再按标签所在的位置遮住提示词。"""
    if not prompt_ids or not answer_ids:
        raise ValueError("提示词和答案都至少需要一个 token")
    tokens = prompt_ids + answer_ids + [eos]
    if len(tokens) - 1 > block_size:
        raise ValueError("样本超出上下文长度，请缩短故事，保留完整答案")
    x = torch.tensor(tokens[:-1], dtype=torch.long)
    y = torch.tensor(tokens[1:], dtype=torch.long)
    # 输入最后一个提示词时，模型已经要预测第一个答案 token。
    y[:len(prompt_ids) - 1] = IGNORE
    return x, y


def read_rows(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 {path}，请先运行 python -m src.prepare_sft")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} 是空文件")
    return rows


class SFTDataset(Dataset):
    def __init__(self, path, block_size):
        enc = tiktoken.get_encoding("gpt2")
        self.samples = []
        for row in read_rows(path):
            prompt = format_prompt(row["context"], row["question"])
            answer = row["answer"].strip()
            if not answer:
                raise ValueError("训练答案不能为空")
            # 空格归入回答，保证训练和推理时提示词的 BPE 切分完全相同。
            pair = encode_pair(enc.encode_ordinary(prompt), enc.encode_ordinary(" " + answer),
                               enc.eot_token, block_size)
            self.samples.append(pair)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_batch(batch):
    """右侧补齐。因果掩码保证有效位置看不到右侧填充。"""
    inputs, targets = zip(*batch)
    x = pad_sequence(inputs, batch_first=True, padding_value=0)
    y = pad_sequence(targets, batch_first=True, padding_value=IGNORE)
    return x, y


if __name__ == "__main__":
    example = encode_pair([10, 11, 12], [20, 21], 99, 5)
    x, y = collate_batch([example, encode_pair([10], [20], 99, 5)])
    assert y.tolist() == [[-100, -100, 20, 21, 99], [20, 99, -100, -100, -100]]
    print("输入", x, "\n标签", y)
