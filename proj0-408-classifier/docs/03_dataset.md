# 03 · `dataset.py` 精读：把 CSV 题干变成模型可分批读取的张量

对应代码：[src/dataset.py](../src/dataset.py)

## 一、文件功能概述
有了三份清洗好的 CSV（训练集、验证集、测试集）和词表 `Vocab` 后，我们需要把 CSV 中的文字与科目标签转换成 PyTorch 可以按批次送进模型的数字张量，这就是 `dataset.py` 的职责。

例如题干为「进程调度」、标签为 `2`：
* `dataset.py` 按词表将每个字符转成整数 ID，并统一整理到 `64` 个位置（超长截断，不足右侧补 `0`）；
* 标签 `2`（代表「操作系统」）转为标量整数张量。

两份文件的分工很清晰：
* `prepare_data.py` 决定**有哪些题、各归哪一科、分进哪个集合**；
* `dataset.py` 负责把这些题变成**可按批读取的输入张量和标签张量**。

---

## 二、各部件及其功能

### 1. `LABEL_NAMES` 与 `load_csv()`
* `LABEL_NAMES` 定义全项目共用的科目编号（`0` 数据结构、`1` 计算机组成原理、`2` 操作系统、`3` 计算机网络），既用于读取 CSV 时校验标签合法性，也用于预测时把编号翻译成中文科目名。
* `load_csv(csv_path)` 使用 `pandas.read_csv(..., encoding="utf-8-sig")` 读取并校验 CSV（兼容 Windows Excel 导出的 UTF-8 BOM），返回 `(texts, labels)`。拆分出该函数后，训练脚本可以**先读训练文本建好 `Vocab`，再把非空词表交给 `TextDataset`**，逻辑更直观。

### 2. `encode_text(text, vocab, max_len)`：单条题干转定长张量
1. `vocab.encode(text)`：逐字符查表，未收录字符映射为 `<UNK>`（`1`）；
2. `ids[:max_len]`：保留前 `max_len` 个字符 ID；
3. 不足时在末尾补 `<PAD>`（`0`）；
4. 返回形状为 `(max_len,)`、类型为 `torch.long`（即 `torch.int64`）的一维张量。

例如假设「进」=`12`、「程」=`35`、`max_len=4`，编码结果为 `tensor([12, 35, 0, 0])`。每条样本长度完全一致，`DataLoader` 才能把它们堆叠成二维矩阵 `(B, T)`。

### 3. `TextDataset`：按索引提供样本
继承 `torch.utils.data.Dataset`，实现 PyTorch 要求的三个方法：

| 方法 | 作用 |
| --- | --- |
| `__init__()` | 调用 `load_csv()` 校验并保存 `self.texts` 与 `self.labels`，记录词表与 `max_len`（默认 `64`）。 |
| `__len__()` | 返回样本总数，支持 `len(dataset)`。 |
| `__getitem__()` | 访问 `dataset[index]` 时编码该题题干，返回 `(x, y)`，分别为 `(T,)` 张量与标量张量。 |

### 4. `main()`：分批自检
在项目根目录运行 `python -m src.dataset`，脚本会读取 `data/train.csv`、建立词表，再用 `DataLoader` 取出第一批数据，断言核对 `(B, 64)`、`(B,)` 形状与 `torch.long` 类型。
