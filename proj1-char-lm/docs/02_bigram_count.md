# 02 · `bigram_count.py` 精读：计数转移矩阵、加法平滑与热力图

对应代码：[src/bigram_count.py](../src/bigram_count.py) ｜ 单元测试：[tests/test_project.py](../tests/test_project.py)

## 一、文件功能概述
写完 `lm_data.py` 后，我们已经能把 5,777 段训练对白切成 `875,013` 道窗口长度为 `1` 的预测题（`当前字符 -> 下一字符`）。`bigram_count.py` 用来建立全项目的 **Baseline（基线）**：**只靠数相邻字符出现的次数，不做任何梯度训练**，就能得到第一个可评估 Loss/PPL、可画转移热力图、可逐字采样的语言模型。

Bigram（二元文法）假设下一个字符只依赖紧邻的前一个字符。用一个只有 2 个 token（`0` 和 `1`）的小例子走一遍核心计算：
* 3 条转移样本：`(0 -> 0)`、`(0 -> 1)`、`(0 -> 1)`；
* `count_transitions` 统计得计数矩阵 `[[1, 2], [0, 0]]`（第 `1` 行从未作为当前字符出现）；
* `count_probabilities(..., alpha=1)` 加 `1` 并按行归一化，得 `[[0.4, 0.6], [0.5, 0.5]]`（空行自动退化为均匀分布，不报 `NaN`）；
* `mean_nll` 取出真实目标对应的概率并求平均负对数：`-(ln 0.4 + ln 0.6 + ln 0.6) / 3 ≈ 0.6460`。

Proj 0 把整个题干归到一科。这里把每一对相邻字符都当成一道预测题。假设词表只有 0 和 1，跟在 0 后面的字符依次是 0、1、1。给两种后继各补一次计数，五格中有三格属于 1。下一步抽到 1 的概率就是 0.6。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/12-bigram.svg#still">
  <img width="100%" src="../../assets/progression/12-bigram.svg" alt="0 后面出现一次 0、两次 1。每格加一后，两个后继的概率分别是 2/5 和 3/5。">
</picture>

三个模型脚本的接力关系：
1. `bigram_count.py`：用纯计数建立基线，暴露“记忆长度只有 1”的上限；
2. `bigram_nn.py`：证明单层无偏置神经网络 + 交叉熵与本文件在数学上完全等价；
3. `mlp_lm.py`：把上下文窗口扩展到 `16` 字符，正式击败这一基线。

---

## 二、各部件及其功能

### 1. `count_probabilities(counts, alpha)`：加法平滑与按行归一化
对计数矩阵每格加上伪计数 `alpha > 0`，再除以该行总和 `smoothed.sum(dim=1, keepdim=True)`，使每一行成为合法概率分布（和为 `1`）。
* **为什么必须加平滑 `alpha`？** 即使词表只有 `V = 67`（`67 × 67 = 4,489` 格），仍有大量未在训练集出现过的字符组合（以及 `<EOS>` 这样的全零行）。若不平滑，验证集遇到零概率转移会导致 `-ln(0) = +inf`，全零行也会因 `0 / 0` 报 `NaN`。
* **细节提醒**：`keepdim=True` 保留 `(V, 1)` 形状才能按行正确广播；漏写会变成 `(V,)` 导致按列错误相除。

### 2. `mean_nll(probabilities, inputs, targets)`：平均负对数似然与困惑度
用成对索引 `probabilities[inputs.reshape(-1), targets]` 一次性取出每道题正确字符的预测概率，取自然对数、加负号并求平均，得到平均 NLL（单位 `nats/token`）。对其取指数 `math.exp(loss)` 即为困惑度（**PPL**），直观含义是“模型每猜一个字符，平均相当于在多少个等概率候选中盲猜”。

### 3. `generate()`：Bigram 逐字自回归采样
从 `current = BOS_ID` 出发，循环最多 `120` 步：取当前行的对数概率 `log_probabilities[current]` 交给 `sample_next`，抽到 `EOS_ID` 即停止返回 `(文本, True)`，否则追加字符（`UNK_ID` 显示为 `"<UNK>"`）并把新字符作为下一步输入。
* **为什么传 `log_probabilities` 而不是 `probabilities`？** `sample_next` 内部会做 `softmax(scores / temperature)`。传入 `ln P` 后，当 `temperature = 1` 时 `softmax(ln P)` 精确还原原概率 `P`，当 `temperature = 0.8` 时自动完成温度锐化，从而与神经网络的 `logits` 共用同一套采样接口。

### 4. `format_token_label()` 与 `save_heatmap()`：纯 ASCII 转移热力图
在顶部用 `matplotlib.use("Agg")` 切换无头离屏渲染，避免无桌面环境报错。由于语料为纯 ASCII，无需配置中文字体——`format_token_label()` 仅把换行和空格转成 `\n` 和 `<SPC>`。函数选取 3 个特殊符与总频次最高的 25 个字符（共 28×28），对概率取 `log10` 后绘图，使 `0.1`、`0.01`、`0.001` 的概率层级清晰可辨。

### 5. `main()` 与参考基线成绩
运行 `python -m src.bigram_count`（最终验收加 `--test`），将 `heatmap.png`、`samples.txt`、`metrics.json` 写入 `runs/bigram_count/`。

验证集上对比不同 `alpha`（`0.01 / 0.05 / 0.1 / 0.5 / 1.0`），Val Loss 分别为 `2.4550 / 2.4549 / 2.4550 / 2.4561 / 2.4575`（由于语料充裕、词表仅 67，平滑区间非常平缓），默认取 `alpha = 0.1`：

| 数据集 | Token 数 | 平均 NLL (Loss) | 困惑度 (PPL) | 自然成形（20 段） |
| --- | ---: | ---: | ---: | ---: |
| Train | 875,013 | 2.4531 | 11.62 | — |
| **Val** | **117,056** | **2.4550** | **11.65** | **0 / 20** |
| **Test** | **116,098** | **2.4562** | **11.66** | — |

---

## 三、深度思考：计数 Bigram 的两个天花板
1. **为什么生成的文本拼不出完整英文词和剧本格式（自然成形 `0/20`）？**
   参考生成样本开头是 `KENUSe he or n an ho thilllicthe...`——Bigram 记忆长度只有 1 个字符，刚写完 `th` 就忘了前面是不是 `the`，更不知道当前是在写角色名 `ROMEO:` 还是台词正文，因此既拼不出长词也学不会角色名加冒号换行。
2. **为什么不能直接把计数表扩展成 16-gram？**
   2-gram 表格只有 `67^2 = 4,489` 格，但 16-gram 会膨胀到 `67^16 ≈ 1.65 × 10^29` 格（维数灾难），根本无法存储和统计。要突破 1 个字符的视野限制，必须把显式查表升级为神经网络参数化——下一步在 [03_bigram_nn.md](03_bigram_nn.md) 先证明两者数学等价。
