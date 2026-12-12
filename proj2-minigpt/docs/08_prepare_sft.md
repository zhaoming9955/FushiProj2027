# 08 · `prepare_sft.py` 精读 · 从续写故事到读题作答

对应代码 [src/prepare_sft.py](../src/prepare_sft.py) ｜ 上一步 [解码与 KV Cache](07_generate.md)

## 一、文件功能概述

给第 7 步的模型一句 `Once upon a time`，它知道怎么往下编。现在给它一道小学英语阅读题，要求只写一个人名。模型怎么知道该在什么时候停笔？

```text
Question: Who went to the lake?
Story: Emma went to the library with a yellow car. John went to the lake with a red kite.
Answer: John
```

预训练让模型反复做“根据上文猜下一个 token”的练习。**监督微调（Supervised Fine-Tuning，SFT）** 接着用带参考答案的样本示范任务要求。这里还在预测下一个 token，只是我们会挑出哪些位置需要打分。

先把纸上的题目变成数据。你可以自己出题，也可以像本节这样从已知事实反推问题和答案。这样，哪怕没有标注预算，也能核对每一道题。

## 二、先拆事实，再写问题

把第二句记成一个四元组 `("John", "lake", "red", "kite")`。试着遮住最后一列，自己填一遍。

| 下标 | `type` | 题干 | 取哪个值 |
| --- | --- | --- | --- |
| 0 | who | Who went to the lake? | John |
| 1 | where | Where did John go? | lake |
| 2 | color | What color was John's kite? | red |
| 3 | what | What did John bring? | kite |

`questions()` 负责问法，`target[i]` 负责答案。两个列表的顺序必须一致。每道题独立选择第一句或第二句作为目标，不能写死取第一句。注意区分“表里拿同一句教你看下标”和“生成器实际逐题选人”。

## 三、`build_splits()` 中的三个细节

1. **408 离散数学里的笛卡尔积**。16 个人名、10 个地点、8 种颜色和 10 个物品共有 $16 × 10 × 8 × 10 = 12{,}800$ 个组合。用局部 `random.Random(seed)` 打乱，`pop()` 取走的四元组不再使用。单个词可以重复，整条事实互斥。
2. **唯一解**。如果两个人都去了公园，问谁去了公园就有歧义。`zip(first, second)` 对齐同一属性，任意一列相同就重取第二人。再想一想，两个物品同名会影响哪道改写题？
3. **先分故事再出题**。同一篇故事的四道题一起进同一个集合。首次探索用过的 100 篇故事留出，正式测试再取新故事。最后逐题改写测试问法，保留原文、答案和题型，专门检查模型对措辞的依赖。

| 文件 | 故事数 | 题数 | 允许用来做什么 |
| --- | ---: | ---: | --- |
| train.jsonl | 3,000 | 12,000 | 更新梯度 |
| val.jsonl | 100 | 400 | 选择权重 |
| test.jsonl | 100 | 400 | 模型定下来后验收 |
| rephrased.jsonl | 同一批测试故事 | 400 | 配对换问法，不能当成另一批独立故事 |

## 四、动手验收

```bash
python -m src.prepare_sft
python -m unittest tests.test_sft.SFTTests.test_split_by_fact_and_pair_questions -v
```

打开 `data/sft/train.jsonl`。一行就是一条 JSON 记录。先看前四行，检查故事、四类问题与答案。再用同样的种子生成一次，对比文件。换种子后需要重新训练和评测，不能把旧结果套到新题上。

**复试追问**　测试人名都在训练时见过，这算泄漏吗？请区分词汇、事实组合和问法模板。这里考察的是熟悉词汇的新组合。要测陌生名字，可以再设计一组只在测试出现的人名。

下一步进入 [09 · 构造监督标签](09_sft_dataset.md)，先用五个数字抓出最容易写错的一行。
