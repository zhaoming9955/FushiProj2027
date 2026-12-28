# 04 · `model.py` 精读：从字符 ID 到四科打分（Mean vs Flatten）

对应代码：[src/model.py](../src/model.py)

## 一、文件功能概述
写完 `dataset.py` 后，我们能把每批题干变成 `(B, 64)` 的字符 ID 矩阵。`model.py` 定义神经网络的结构：先把每个字符 ID 查表变成可学习的向量，再汇总成整道题的特征向量，最后给四门科目各打一个分数（logits）。

三个核心文件的接力关系：
1. `dataset.py`：把题目和标准答案整理成批次张量；
2. `model.py`：定义网络结构，负责“读题打分”；
3. `train.py`：对照标准答案算误差、反传梯度、持续改进打分参数。

---

## 二、各部件及其功能

### 1. `__init__`：登记模型各层
`TextClassifier` 继承自 `nn.Module`。必须先调用 `super().__init__()`，随后绑定到 `self.embedding` 和 `self.classifier` 的子模块才会被 PyTorch 登记到 `model.parameters()` 中参与训练。

* `self.embedding`：可训练字符向量表，共 `vocab_size` 行、每行 `embed_dim`（默认 `64`）个数。设置 `padding_idx=0` 后，`<PAD>` 对应的第 `0` 行初始化为全零，且**反向传播时这一行不更新**。
* `self.classifier`：把整句特征映射到 4 个科目得分：
  * **`mean` 模式**：单层 `Linear(64, 4)`；
  * **`flatten` 模式**：`Dropout -> Linear(4096, 128) -> ReLU -> Dropout -> Linear(128, 4)`。其中 `ReLU` 提供非线性，`Dropout` 仅在训练模式随机置零以防过拟合。

### 2. `forward`：前向传播与张量形状演变
设批次 `B=32`、长度 `T=64`、嵌入维 `D=64`，输入 `x` 形状为 `(32, 64)`，经过 `self.embedding(x)` 后变成 `(32, 64, 64)`：

| 模式 | 汇总方式 | 形状变化 | 交换字符顺序的影响 |
| --- | --- | --- | --- |
| `mean` | `embeddings.mean(dim=1)` 沿字符维平均 | `(32, 64, 64)` -> `(32, 64)` | 字符集合与次数相同，结果完全一致（忽略浮点舍入） |
| `flatten` | `embeddings.flatten(start_dim=1)` 按位拼接 | `(32, 64, 64)` -> `(32, 4096)` | 字符换位置会改变拼接向量，输出得分随之变化 |

把题干缩成 `LRU`，用 1、2、6 代表三个字符在同一维度上的值。交换 L 和 U，Mean 得到的还是 3，Flatten 的首尾两项却换了位置。这里用三个位置演示，实际模型对补齐后的 64 个位置做运算。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/11-order.svg#still">
  <img width="100%" src="../../assets/progression/11-order.svg" alt="交换 L 和 U。Mean 的平均值仍为 3，Flatten 从 [1, 2, 6] 变为 [6, 2, 1]。">
</picture>

> **细节提醒**：`mean` 模式下，补齐位置虽然是全零向量，但仍计入长度 `64` 的分母（课堂可在掌握主流程后讨论“按真实长度 mask 求均值”的改进）。`flatten` 模式因为第一层 `Linear` 输入宽度固定为 `max_len * embed_dim`，要求输入长度与初始化配置一致。

两种模式最终都输出 `(32, 4)` 的原始得分 **logits**：训练时直接送给 `CrossEntropyLoss`，预测时再经 `softmax(dim=1)` 转为四科概率。

### 3. `build_model` 与文件末尾自检
* `build_model(vocab_size, config)` 由训练和预测共用，保证加载权重时网络结构与训练配置完全一致。
* `if __name__ == "__main__"` 构造假批次并把第 2 条设为第 1 条的倒序，关闭 Dropout（`model.eval()`）和梯度（`torch.no_grad()`），用断言自动验证 Mean 换序得分相同、Flatten 换序得分不同。

---

## 三、深度思考：为什么设计 Mean 和 Flatten 两种模式，且 Mean 反而更准？

只做四分类其实一种模式就够了，同时写两种是为了**对照实验与衔接后续课程**：
1. **`mean`（93.17%）建立词袋基线**：回答“光看出现了哪些字，不看语序，能分多准？”408 科目分类强依赖专业术语，单靠字符组合就已经信息量极大。
2. **`flatten`（82.33%）暴露暴力拼位置的缺陷**：虽然它能感知语序（`--demo-order` 差值 32.26 个百分点），但把维度撑到 `4096` 使参数量暴增近 10 倍，在小样本上更易过拟合；更致命的是它**没有位置平移不变性**——同一个词“页表”出现在句首和句中对应完全不同的权重列，换个表达方式就掉点。
3. **自然引出 Proj 1 & Proj 2**：Mean 丢了语序，Flatten 死记绝对位置又参数爆炸。怎么才能**既保留语序、又让不同位置共享同一套字符表示、还能自动聚焦关键词**？这就是后面 **Proj 2（Transformer 自注意力 + 位置编码）** 的核心价值。
