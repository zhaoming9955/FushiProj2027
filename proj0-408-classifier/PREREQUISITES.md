# Proj 0 开工前需要掌握的知识

这份讲义面向刚学完 Python 基础（变量、循环、字典、函数、类与文件读写）、第一次做深度学习项目的同学。Proj 0 的任务是给一条 408 题干判断所属科目：依次把文字换成整数、把整数送进模型，再用模型输出的四个得分确定科目。

**动手前的最低要求**：
1. 能在项目根目录激活虚拟环境并运行 Python；
2. 能用 `for` 循环和字典把几个字符转换成整数 ID。

做到这两件事就可以开始写 `vocab.py`。读 CSV、看张量形状、做反向传播和加载模型，都在写到对应文件时边做边学。

---

## 一、从一道题理解 NLP 工作流的设计动机

先问一个比“用哪个模型”更早的问题：**将来遇到什么输入，希望系统给出什么答案？**

在这个项目里，输入是学生新写的一段题干，输出是四门科目中的一门。比如输入「进程为什么需要调度」，希望得到「操作系统」，这叫**文本分类**。一条题干配一个已知科目构成一条有标签样本；用这些配对学习规律叫**监督学习**；模型能给以前没见过的题干分对科，叫**泛化**。

### 1. 先决定哪些文字可以给模型看
一次性把「题干 + 所属科目」一起喂给模型，等于让模型“偷看答案”，分数再高也毫无意义。课堂预测时学生只会输入题干，所以训练输入也只取题干，科目单独作为标签。

**清洗**的目的是让样本符合真实使用场景。「如下图所示」缺了图，模型拿不到关键信息，因此过滤；而像「IPv4」「IPv6」里的数字承载了重要语义，应当保留。判断清洗规则是否合理，可以追问：**学生真实输入里会有它吗？去掉它会改变题意吗？**

### 2. 先留出验证集和测试集，防止数据泄漏
假设一道原题是「缺页时系统如何选择被换出的页面」，改写成「发生缺页时，怎样决定换出哪一页」。如果两条分别落入训练集和测试集，测试成绩就会虚高。这种让评估信息提前混进学习过程的现象，叫**数据泄漏**。

因此本项目**先清洗、去重，再按科目分层划分原题，最后只对训练集做扩增**：
* **训练集 (`train.csv`)**：建词表、算梯度、更新参数。
* **验证集 (`val.csv`)**：每轮结束后检查效果，决定保存哪一轮权重、调哪些超参。
* **测试集 (`test.csv`)**：所有选择定下来后，只评一次，估计真实泛化水平。

### 3. 为什么选用字符级词表，且只用训练集统计
把文本拆成模型处理的基本单位叫**分词（tokenize）**，每个单位叫 **token**。中文词间没有空格，本项目直接按**单字（字符）**切分，一个循环就能写完，也容易处理新组合术语；代价是模型需要自己从多个字的组合里学出词语含义。

词表把每个字符映射成一个整数编号（例如「调」-> `8`，「度」-> `15`）。**编号只用于查表寻址，不代表字符之间有任何大小或远近关系。**

本项目只收录在训练集中至少出现 2 次的字符。如果把测试集也混进来计数，连“模型认识哪些字”都泄漏了测试集信息。因此必须**先划分，再用训练文本建词表**；验证、测试和上线预测都沿用这份词表，遇到生僻字统一映射为 `<UNK>`。

### 4. 从字符编号到科目得分，中间学到了什么
给「调」编号 `8` 后，`nn.Embedding` 就会取出参数表的第 `8` 行向量。训练刚开始时这行向量是随机数字；每看过一批带标签的题，交叉熵损失衡量“模型四科打分”与“真实科目”的差距，反向传播同时更新分类头和本批用到字符的向量。如果「进程」「调度」反复出现在操作系统题里，它们的向量就会逐渐朝有利于识别操作系统的方向移动。

为了把长短不一的题干拼成整齐的矩阵，本项目统一取前 `64` 个字符，不足者在右侧补 `<PAD>`（编号 `0`）。注意 `<PAD>`（空位）和 `<UNK>`（真实存在但不认识的字）职责完全不同；截断也有代价——若关键术语出现在第 70 字之后，当前模型就看不见它。

汇总整句特征时，本项目对比两种做法：**Mean** 把各位置向量求平均（无视语序），**Flatten** 按位置依次拼接（敏感于语序，但参数量大、容易过拟合）。哪一种更适合当前任务，交给验证集来检验。

---

## 二、开工前确认终端与虚拟环境

先分清两件事：**当前工作目录**（决定去哪里找 `data/train.csv`）和**当前 Python 环境**（决定能导入哪些库）。

在项目根目录 `proj0-408-classifier/` 打开 VS Code 终端，激活本项目的 `.venv` 虚拟环境并执行：

```powershell
.\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
Get-Location                      # macOS/Linux: pwd
python --version
python -m src.vocab
```

`-m src.vocab` 表示把项目根目录加入模块搜索路径，并运行 `src` 包下的 `vocab.py`。如果尚未创建 `.venv` 或安装依赖，先查看 [README.md](README.md#环境准备与运行统一使用本地-venv)。Git 起步阶段先掌握 `git status --short`，并读懂 [.gitignore](.gitignore) 对题库和权重的忽略规则。

---

## 三、写词表前：用字典和循环手算一次编码

注意区分两种整数：**字符 ID** 用来查 Embedding 表，**科目标签** 表示四门课的答案。字符「进」编号为 `2` 与「操作系统」标签为 `2`，两者没有任何关联。

先在纸上写出下面代码的输出，再运行验证（只用到最基础的 Python 语法）：

```python
text = " 进程龘 "
char_to_id = {"进": 2, "程": 3}
pad_id = 0
unknown_id = 1
max_len = 5

ids = []
for char in text.strip():
    char_id = char_to_id.get(char, unknown_id)
    ids.append(char_id)

ids = ids[:max_len]
padding_count = max_len - len(ids)
ids.extend([pad_id] * padding_count)
print(ids)
```

预期输出为 `[2, 3, 1, 0, 0]`：`strip()` 去首尾空白，`dict.get()` 找不到「龘」返回 `1`，切片截断到 `max_len`，末尾补 `0`。项目把查词表放在 `Vocab.encode()`，截断补齐放在 `encode_text()`，训练与预测复用同一份逻辑。

读 [src/vocab.py](src/vocab.py) 时顺带认识两个常用写法：
* **对象与 `self`**：`vocab = Vocab()` 创建实例，`self.stoi` 存「字符 -> ID」，`self.itos` 存「ID -> 字符」。
* **文件读写与 `@classmethod`**：`with open(..., encoding="utf-8")` 保证安全关闭文件；`Vocab.load(path)` 通过类方法从 JSON 重建词表，确保预测时 ID 映射与训练时完全一致。

---

## 四、写数据集前：看懂 CSV 和一个批次

CSV 第一行为列名 `text,label`，每行是一道题干与整数标签：

```csv
text,label
进程调度如何选择就绪进程,2
队列有什么出入顺序,0
```

| 标签 | 科目 | 典型术语举例 |
| ---: | --- | --- |
| 0 | 数据结构 | 二叉树、队列、红黑树 |
| 1 | 计算机组成原理 | Cache、流水线、补码 |
| 2 | 操作系统 | 进程调度、缺页、死锁 |
| 3 | 计算机网络 | TCP、路由表、滑动窗口 |

课堂实操可直接使用讲师提供的 `train.csv` / `val.csv` / `test.csv` 开始写 `dataset.py`（`prepare_data.py` 中的 SQLite、正则与近似去重作为扩展阅读，见 [docs/02_prepare_data.md](docs/02_prepare_data.md)）。

写 `TextDataset` 时会用到两个特殊方法：`__len__` 让 `len(dataset)` 返回题数，`__getitem__` 让 `dataset[i]` 返回单条样本 `(x, y)`。`DataLoader` 自动把多条样本叠成一个批次。详情见 [src/dataset.py](src/dataset.py) 与 [docs/03_dataset.md](docs/03_dataset.md)。

---

## 五、写模型前：跟踪每一步的张量形状

张量有**形状（shape）**和**数据类型（dtype）**。字符 ID 和科目标签用整数 `torch.long`（即 `torch.int64`），Embedding 查表向量和分类得分用浮点数。

| 走到哪一步 | 形状 | 本项目默认示例 |
| --- | --- | --- |
| 一条题干编码后 | `(T,)` | `(64,)` |
| 一批题干 ID | `(B, T)` | `(32, 64)` |
| 一批科目标签 | `(B,)` | `(32,)` |
| Embedding 查表后 | `(B, T, D)` | `(32, 64, 64)` |
| Mean 沿字符维平均 | `(B, D)` | `(32, 64)` |
| Flatten 按位拼接 | `(B, T × D)` | `(32, 4096)` |
| 分类头输出四科原始得分 | `(B, 4)` | `(32, 4)` |

跑一遍下面的小脚本，亲眼确认形状变化：

```python
import torch
from torch import nn

x = torch.tensor([[2, 3, 1, 0, 0], [4, 5, 0, 0, 0]], dtype=torch.long)
y = torch.tensor([2, 0], dtype=torch.long)
embedding = nn.Embedding(num_embeddings=6, embedding_dim=4, padding_idx=0)

vectors = embedding(x)
mean_features = vectors.mean(dim=1)
flat_features = vectors.flatten(start_dim=1)

print(x.shape, y.shape)
print(vectors.shape)
print(mean_features.shape, flat_features.shape)
```

三行依次打印 `[2, 5]` 与 `[2]`、`[2, 5, 4]`、`[2, 4]` 与 `[2, 20]`。注意 `padding_idx=0` 对应的零向量在反向传播中**不会更新**。详情见 [src/model.py](src/model.py) 与 [docs/04_model.md](docs/04_model.md)。

---

## 六、写训练循环前：记住 PyTorch 训练五步曲

模型先输出四个 **logits**（未归一化的原始得分），最高分对应预测科目。`CrossEntropyLoss` 接收 `(B, 4)` 浮点 logits 与 `(B,)` 整数标签，内部自动完成 Softmax 与负对数似然计算。

```python
import torch
from torch import nn

torch.manual_seed(42)
model = nn.Linear(4, 4)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

features = torch.tensor([[1.0, 0.0, 0.5, 0.0],
                         [0.0, 1.0, 0.0, 0.5]])
labels = torch.tensor([2, 0], dtype=torch.long)

optimizer.zero_grad()              # 1. 清空上一批累计的梯度
logits = model(features)           # 2. 前向计算四科得分
loss = criterion(logits, labels)   # 3. 对照正确标签计算损失
loss.backward()                    # 4. 反向传播计算参数梯度
optimizer.step()                   # 5. 优化器按梯度更新参数

print(logits.shape, loss.item())
```

进入训练和预测阶段再记住五个高频 API：

| 写法 | 作用 |
| --- | --- |
| `model.train()` | 切换到训练模式，让 Dropout **生效**。 |
| `model.eval()` | 切换到评估模式，让 Dropout **关闭**。 |
| `@torch.no_grad()` | 评估和预测时关闭梯度追踪，省显存/内存且提速。 |
| `unsqueeze(0)` | 把单句 `(T,)` 加上批次维变成 `(1, T)`。 |
| `torch.softmax(logits, dim=1)` | 预测时把四科原始得分转为和为 `1` 的概率分布。 |

---

## 七、开工前自测清单

- [ ] 能在项目根目录激活环境并运行 `python -m src.vocab`。
- [ ] 能独立写出循环把「进程龘」编码为 `[2, 3, 1, 0, 0]`，并说明 `1` 和 `0` 的区别。
- [ ] 能说出训练集、验证集、测试集各自的作用。

全部打勾后，请按 [DEVELOPMENT.md](DEVELOPMENT.md#实际开发顺序) 的顺序逐文件推进。
