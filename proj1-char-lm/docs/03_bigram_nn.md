# 03 · `bigram_nn.py` 精读：从计数表到无偏置线性层的等价验证

对应代码：[src/bigram_nn.py](../src/bigram_nn.py) ｜ 白板推导：[BIGRAM_MATH.md](../BIGRAM_MATH.md)

## 一、文件功能概述
在 `bigram_count.py` 中，我们靠直接数相邻字符频次建出了第一个语言模型，但计数表无法扩展到更长上下文。为了平滑过渡到下一课的神经网络语言模型（`mlp_lm.py`），`bigram_nn.py` 负责搭起数学与工程桥梁：**证明“统计法 Bigram 频率表”与“单层无偏置神经网络 + 交叉熵损失”完全等价**。

文件用两段递进实验完成验证（完整公式推导见 [BIGRAM_MATH.md](../BIGRAM_MATH.md)）：
1. **3×3 白板小表（真实梯度训练）**：从全零权重出发，用 `One-hot -> nn.Linear(3, 3, bias=False) -> CrossEntropyLoss` 跑 500 步 SGD，观察预测分布一步步收敛到计数平滑概率，交叉熵从均匀初始值 `ln(3) = 1.098612` 降到理论最小值 `0.881422`；
2. **全量 TinyShakespeare 语料（解析权重核对）**：直接令权重为 `ln(N_ij + alpha)`，用 `nn.Embedding` 替代批量 One-hot 矩阵乘，验证全语料上“计数法 NLL”与“PyTorch `F.cross_entropy`”在浮点精度内完全一致。

---

## 二、各部件及其功能

### 1. `fit_tiny_bigram(counts, alpha)`：3×3 小表上的真实 SGD 训练
先在白板大小的 `3×3` 小表上跑 500 步 SGD（`lr=1.0`），几毫秒就能亲眼看到权重收敛到计数法解析解。四个核心设计：
* `one_hot = torch.eye(size)`：单位矩阵的第 `i` 行只在第 `i` 列为 `1`，一次构造全部字符的 One-hot 向量；
* `nn.Linear(size, size, bias=False)` + `weight.zero_()`：全零 logits 经 Softmax 后为严格均匀分布 `1/V`，第 0 步损失恰好等于 `ln(V)`；
* `row_weights = row_totals.squeeze(1) / row_totals.sum()`：按平滑后的行频次加权，使高频行对总损失的贡献与逐条样本展开一致；
* `F.cross_entropy(logits, target_distribution, reduction="none")`：因为 `alpha = 0.5` 是小数，无法构造半条样本；直接传入软标签概率分布，加权求和精确等价于平滑后全量样本的平均 NLL。

> **细节提醒**：训练时把原始 `logits` 直接交给 `F.cross_entropy`，不要先手动 `softmax`——`F.cross_entropy` 内部会用数值稳定的 `log_softmax` 一次性完成归一化与取对数。

### 2. `analytic_logits(counts, alpha)`：一步写出解析最优权重
单行公式 `(counts.float() + alpha).log()` 令 $W_{ij} = \ln(N_{ij} + \alpha)$。代入 Softmax 后，$\exp(\ln(N_{ij} + \alpha)) = N_{ij} + \alpha$，行归一化结果精确等于平滑计数概率 `q_ij`。这也解释了为何必须 `alpha > 0`：若 `alpha = 0` 且存在零计数格，`ln(0) = -inf`，有限权重无法精确达到极值。

### 3. 全语料核对：`nn.Embedding.from_pretrained(logits, freeze=True)`
用 `nn.Embedding` 查第 `i` 行，在数学上严格等价于 One-hot 向量乘权重矩阵 `W`，但大幅节省内存与算力：
* 默认训练集有 `875,013` 题、`V = 67`。若构造 `float32` 的 One-hot 矩阵 `(875013, 67)`，仅输入张量就要占约 **224 MiB**（词表放大到 5 万时更会直接爆内存）；
* 改用 `nn.Embedding` 传入整数索引 `(875013,)`，输入只占 **6.7 MiB**，且查表复杂度从 `O(V²)` 降为 `O(V)`。

### 4. `compare_losses(table, probabilities, inputs, targets)`：分批核对
按每批 `1,024` 条计算 `F.cross_entropy(..., reduction="sum")` 并累加，最后统一除以 `len(targets)`：
* **控制峰值内存**：避免一次性分配 `(875013, 67)` 的全量 logits；
* **避免尾批权重偏差**：`875,013` 不能被 `1,024` 整除，先求和再除以总 token 数才能与逐样本均值严格一致（`mlp_lm.py` 的 `evaluate()` 沿用此写法）。

### 5. `main()` 与参考核对结果
运行 `python -m src.bigram_nn`（最终验收加 `--test`），结果写入 `runs/bigram_nn/metrics.json`，若任意误差超限会直接抛出 `RuntimeError`：

| 核对项 | 计数法结果 | 神经 / 交叉熵结果 | 绝对误差 | 校验阈值 |
| --- | ---: | ---: | ---: | ---: |
| 3×3 小表交叉熵（500 步 SGD） | 理论最小 `0.881422` | 收敛值 `0.881422` | 概率差 `3.95e-7` | `≤ 1e-3` |
| 全语料 Train 平均 NLL | `2.453082` | `2.453082` | `3.0e-8` | `≤ 1e-5` |
| 全语料 Val 平均 NLL | `2.454994` | `2.454994` | `2.5e-7` | `≤ 1e-5` |
| 全语料 Test 平均 NLL | `2.456218` | `2.456219` | `2.8e-7` | `≤ 1e-5` |

---

## 三、深度思考：神经 Bigram 没提分，为什么还要写它？
1. **统一“极大似然”与“交叉熵”**：最大化整段对白的联合概率乘积，取对数变连加、再加负号求平均，就是最小化平均 NLL——在真实目标为类别编号时，这正是 `CrossEntropyLoss`。
2. **打破 `V × V` 表格枷锁**：神经 Bigram 的 Val Loss 与计数法完全相同（`2.4550`），它的价值在于把语言模型写成了**查表向量 -> 线性映射 -> CrossEntropyLoss -> 梯度下降**的标准框架。下一步在 [04_mlp_lm.md](04_mlp_lm.md) 中，我们只需把每个字符映射到稠密语义向量 `D = 32`，并拼接前 `T = 16` 个字符送入隐藏层，就能正式突破 Bigram 天花板。
