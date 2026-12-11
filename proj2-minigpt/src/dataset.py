"""使用 np.memmap 零拷贝读取 BPE 二进制文件，构造错位 1 步的自回归训练与评估批次。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, Optional, Tuple

import numpy as np
import torch


class MemmapTokenDataset:
    """基于操作系统内存映射（mmap）的 token 序列读取器。

    相比把整个 .bin 文件一次性读入内存，np.memmap 按需把磁盘页映射进虚拟地址空间，
    语料扩大到数十 GB 时也能以几乎零常驻内存启动训练。
    """

    def __init__(self, bin_path: Path, block_size: int) -> None:
        self.bin_path = Path(bin_path)
        self.block_size = block_size
        if not self.bin_path.exists():
            raise FileNotFoundError(f"找不到 token 二进制文件：{self.bin_path}")
        if block_size <= 0:
            raise ValueError(f"block_size ({block_size}) 必须为正整数")

        self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        if len(self._data) <= block_size:
            raise ValueError(
                f"token 总数 ({len(self._data)}) 必须大于 block_size ({block_size})"
            )

    @property
    def num_tokens(self) -> int:
        return int(len(self._data))

    def __len__(self) -> int:
        """可采样的合法起点数量：每个窗口需要 T 个输入 + 1 个右移目标。"""
        return int(len(self._data) - self.block_size)

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """随机采样一个训练批次，返回形状均为 (B, T) 的 int64 张量 (x, y)。"""
        # 随机生成 B 个窗口起点，范围 [0, len(data) - block_size - 1]。
        starts = torch.randint(
            low=0,
            high=len(self),
            size=(batch_size,),
            generator=generator,
        ).tolist()

        # 一次性切出长度 (T + 1) 的片段，再拆成输入 x=[:-1] 和目标 y=[1:]。
        x_rows = []
        y_rows = []
        for idx in starts:
            chunk = self._data[idx : idx + self.block_size + 1].astype(np.int64)
            x_rows.append(torch.from_numpy(chunk[:-1]))
            y_rows.append(torch.from_numpy(chunk[1:]))

        x = torch.stack(x_rows, dim=0)  # (B, T)
        y = torch.stack(y_rows, dim=0)  # (B, T)
        return x.to(device), y.to(device)

    def iter_eval_batches(
        self,
        batch_size: int,
        device: torch.device,
        max_batches: Optional[int] = None,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """按不重叠顺序切片遍历验证集或测试集，消除随机采样波动。"""
        num_windows = (len(self._data) - 1) // self.block_size
        if num_windows == 0:
            raise ValueError("语料长度不足以切出哪怕 1 个完整评估窗口")

        batches_yielded = 0
        for start_win in range(0, num_windows, batch_size):
            if max_batches is not None and batches_yielded >= max_batches:
                break
            end_win = min(start_win + batch_size, num_windows)
            x_rows = []
            y_rows = []
            for win_idx in range(start_win, end_win):
                offset = win_idx * self.block_size
                chunk = self._data[offset : offset + self.block_size + 1].astype(np.int64)
                x_rows.append(torch.from_numpy(chunk[:-1]))
                y_rows.append(torch.from_numpy(chunk[1:]))

            x = torch.stack(x_rows, dim=0).to(device)  # (B_cur, T)
            y = torch.stack(y_rows, dim=0).to(device)  # (B_cur, T)
            yield x, y
            batches_yielded += 1


if __name__ == "__main__":
    cpu = torch.device("cpu")
    with TemporaryDirectory() as tmp_dir:
        fake_bin = Path(tmp_dir) / "toy.bin"
        np.arange(1000, dtype=np.uint16).tofile(fake_bin)

        ds = MemmapTokenDataset(fake_bin, block_size=32)
        gen = torch.Generator().manual_seed(42)
        x, y = ds.sample_batch(batch_size=8, device=cpu, generator=gen)
        assert x.shape == (8, 32) and y.shape == (8, 32)
        assert x.dtype == torch.int64 and y.dtype == torch.int64
        # 核心自回归性质：x 向右移 1 位必须严格等于 y，且相邻两元素差 1（本测试用递增序列）。
        assert torch.equal(x[:, 1:], y[:, :-1])
        assert torch.equal(y, x + 1)

        eval_batches = list(ds.iter_eval_batches(batch_size=8, device=cpu))
        total_eval_windows = sum(bx.size(0) for bx, _ in eval_batches)
        assert total_eval_windows == (1000 - 1) // 32
        assert torch.equal(eval_batches[0][0][0], torch.arange(0, 32, dtype=torch.int64))
        assert torch.equal(eval_batches[0][1][0], torch.arange(1, 33, dtype=torch.int64))

        # Windows 上关闭 memmap 引用后再退出 TemporaryDirectory，避免文件句柄占用。
        del ds

    print("dataset.py 合成自测通过：形状 (8, 32)、dtype=int64、错位 1 步关系严格成立！")

    real_train = Path("data/train.bin")
    if real_train.exists():
        real_ds = MemmapTokenDataset(real_train, block_size=256)
        rx, ry = real_ds.sample_batch(batch_size=4, device=cpu)
        assert rx.shape == (4, 256) and torch.equal(rx[:, 1:], ry[:, :-1])
        print(f"真实 data/train.bin 校验通过：共 {real_ds.num_tokens:,} tokens，首批形状 {tuple(rx.shape)}")
