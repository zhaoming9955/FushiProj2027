# 03 · `dataset.py` 精读：`np.memmap` 零拷贝与错位 1 步自回归批次

对应代码：[src/dataset.py](../src/dataset.py)

## 一、文件功能概述
运行完 `prepare_data.py` 后，我们已经把近 8,000 篇故事编码进了 `train.bin`、`val.bin`、`test.bin`。现在面临两个工程问题：
1. 训练语料扩展到 GB 甚至 TB 级时，不能把整个 `.bin` 一次性读进内存；
2. 语言模型的每一条输入窗口 `x` 与标签 `y` 怎么构造，才能同时监督窗口里全部 `T = 256` 个位置的下一词预测？

`dataset.py` 用 `np.memmap` 解决内存问题，并通过**一次切出 `T + 1` 个连续 token 再拆成 `[:-1]` 和 `[1:]`**，高效构造自回归训练与评估批次。

用一段长度为 6 的极简 token 序列和 `block_size = 4` 走一遍全过程：

```text
磁盘 train.bin 片段（uint16）：[7454, 2402, 257, 640, 11, 50256]
                                 │     │    │    │   │
切出 T+1 = 5 个连续编号：       [7454, 2402, 257, 640, 11]
  ├── 输入 x = chunk[:-1]  ->   [7454, 2402, 257, 640]   ("Once upon a time")
  └── 目标 y = chunk[1:]   ->   [2402,  257, 640,  11]   ("upon a time ,")
```

可以看到，一个长度为 `4` 的窗口一口气包含了 **4 道同时并行计算的预测题**：
* 位置 0：看到 `[Once]` -> 预测 `upon`
* 位置 1：看到 `[Once, upon]` -> 预测 `a`
* 位置 2：看到 `[Once, upon, a]` -> 预测 `time`
* 位置 3：看到 `[Once, upon, a, time]` -> 预测 `,`

相比 Proj 1 每个样本只预测最后 1 个字符，Transformer 配合因果掩码后，单个长度为 `T` 的窗口可以一次性提供 `T` 倍的梯度监督信号！

上下游分工：
1. `prepare_data.py`：生成连续 `uint16` 二进制 token 流；
2. `dataset.py`：把磁盘上的 `uint16` 切片转换成 GPU 上 `(B, T)` 的 `torch.int64` 张量 `(x, y)`；
3. `model.py` / `train.py`：把 `x` 喂进 `MiniGPT`，用 `y` 计算所有 `B × T` 个位置的平均交叉熵。

---

## 二、各部件及其功能

### 1. `MemmapTokenDataset.__init__`：联动 408 OS 的 `mmap`
```python
self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
```
* **为什么用 `np.memmap` 而不是 `np.fromfile`？**
  在 408 操作系统中，**内存映射文件（`mmap`）** 只在进程虚拟地址空间登记文件区间，并不立即把整个文件拷入物理内存；当你按切片 `self._data[idx : idx + T + 1]` 访问某一段时，OS 缺页中断才把对应的 4KB 磁盘页载入页缓存。这使得几百 MB 甚至几十 GB 的预训练语料也能秒级启动。
* `__len__()` 返回 `len(self._data) - self.block_size`：因为起点 `idx` 后面必须至少还有 `block_size` 个输入和 1 个右移目标，最大合法起点是 `len(data) - block_size - 1`。

### 2. `sample_batch()`：随机起点采样（用于训练集）
| 变量 | 形状 | dtype | 关键说明 |
| --- | --- | --- | --- |
| `starts` | `(B,)` | Python `list[int]` | 均匀采样 `B` 个合法窗口起点 |
| `chunk` | `(T + 1,)` | `np.int64` | `PyTorch` 的 `nn.Embedding` 和 `cross_entropy` 要求索引为 `int64`（`torch.long`），因此从 `uint16` 显式升型 |
| `x` | `(B, T)` | `torch.int64` | 每条样本的 `chunk[:-1]` |
| `y` | `(B, T)` | `torch.int64` | 每条样本的 `chunk[1:]`，满足 `x[:, 1:] == y[:, :-1]` |

> **为什么从 `uint16` 转为 `int64` 时不能直接 `torch.from_numpy(uint16_arr)`？**
> PyTorch 的 Embedding 索引和交叉熵目标只接受有符号 64 位整数 `torch.long`（`int64`），直接传入 `uint16` 会触发类型错误。先在极小的 `(T+1,)` 切片上 `.astype(np.int64)`，既不占磁盘空间又满足 PyTorch 类型契约。

### 3. `iter_eval_batches()`：确定性不重叠遍历（用于验证集与测试集）
训练阶段用随机采样增强数据多样性；但**验证集和测试集如果也随机抽批，不同架构之间的 Loss 差距可能被采样噪声淹没**。
`iter_eval_batches()` 从偏移 `0` 开始，按步长 `block_size` 顺序切出不重叠的完整窗口（如 `val.bin` 78,886 tokens 精确切出 `308` 个 256-token 窗口），确保 `Base GPT` 和 `Modern GPT` 在**一字不差的同一批验证/测试窗口**上公平对决。

### 4. 文件末尾冒烟自测
运行 `python -m src.dataset` 会在临时目录写入递增序列 `[0, 1, ..., 999]`：
* 断言 `x.shape == (8, 32)`、`y.shape == (8, 32)` 且类型均为 `torch.int64`；
* 断言 `torch.equal(x[:, 1:], y[:, :-1])` 与 `torch.equal(y, x + 1)`；
* 断言 `del ds` 在退出 `TemporaryDirectory` 前释放 Windows 文件映射句柄（防止 Windows 上报 `PermissionError` 无法删除正在映射的临时文件——非常实用的 Windows 工程排雷细节）。

---

## 三、设计思考与延伸
本项目的 `train.bin` 是把多篇故事用 `<|endoftext|>` 首尾拼接成长流后再切定长 `256` 窗口，这叫 **Sequence Packing（序列拼接打包）**。它的好处是没有任何 `<PAD>` 浪费算力，每个窗口 100% 是有效 token；代价是极少数跨 `<|endoftext|>` 边界的注意力会同时看到前一篇结尾与后一篇开头（在 17M 教学规模下影响极微，工业级预训练如 LLaMA 3 会进一步引入 Document-level Block-Diagonal Mask 屏蔽跨篇注意力）。
