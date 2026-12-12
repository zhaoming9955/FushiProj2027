# 11 · `evaluate_sft.py` 精读 · 会答原题，换个问法还会吗？

对应代码 [src/evaluate_sft.py](../src/evaluate_sft.py) ｜ 上一步 [全参数训练](10_sft_train.md)

## 一、先做一次盲测

在项目目录运行 `python demo.py`，选“微调前后对比”，依次点击“地点”和“地点改写”，每次点“对比两个模型”。先遮住右半边，自己写下两道题的答案。

> John went to the school with a yellow hat. Rose went to the park with a white book.

| 问题 | 参考答案 | 本轮微调模型实答 |
| --- | --- | --- |
| Where did John go? | school | school |
| Which place did John visit? | school | Rose |

第二次甚至答成了人名。请记住这道错题，后面会用 100 道地点题检查它是不是偶然现象。

## 二、`answer_question()` 怎样防止模型偷看

训练时为了并行计算，后一个位置可以使用前面真实的答案 token。这叫教师强制（Teacher Forcing）。用户真正提问时手里没有答案，评测也应让模型逐步生成。

1. 从训练日志核对预训练权重、微调权重、训练集和验证集的 SHA-256。检查测试故事没有混进训练或验证，并逐题核对改写只改变问题。
2. `format_prompt()` 只接收故事和问题，答案区留空。预留 8 个 token，超长就提示缩短原文，避免静默裁掉关键信息。
3. 两个模型都取最高分 token，使用 KV Cache，遇 EOS 就停。第 7 步的 `generate_tokens()` 返回“输入 + 生成”，只解码 `ids[len(prompt):]`。否则在故事里搜答案也可能命中。
4. `exact_match()` 忽略首尾空白、大小写和句尾的 `.!?`。`School.` 算对，`John went to school.` 算错。这个指标同时考察内容和短答格式。

## 三、把结果读成三句话

```bash
python -m unittest discover -s tests -v
python -m src.evaluate_sft
```

默认使用 `checkpoints/modern/best_model.pth`。训练若指定了 `--checkpoint`，评测要指定同一个文件。原故事测试流来自 `data/test.bin`。对照[成绩单](../checkpoints/sft/evaluation.json)和[逐题记录](../checkpoints/sft/predictions.json)读下图。

![问答准确率、监督损失、分题型改写表现和原故事困惑度](../checkpoints/sft/performance.png)

- **任务收益**。100 篇新故事，每篇 4 题。原问法的完全匹配率从 0/400 变为 400/400。词汇表和句型固定，故事里的事实组合是新的。右上角损失用对数刻度，训练曲线只统计固定抽样的问答标签。
- **换问法**。同一批问题改写后只答对 234/400。人物、地点、颜色、物品分别为 100、15、56、63 道，每类 100 道。改写颜色题还去掉了人名提示，物品仍唯一。每类只测一种改写，不能据此外推所有英文理解任务。
- **原任务代价**。同一段 TinyStories 测试流切成 303 个完整窗口，每窗 256 个预测目标，共 77,568 个。按 token 平均交叉熵取指数得到 PPL。14.05 升到 30.71，原故事预测变差。这里的起点是 1,500 步演示权重，和双架构实验中训练 3,000 步的权重要分开比较。

## 四、复试时如何解释第一次失败

先前把故事放在问题前面，训练只用问答。探索集原问法答对 209/400，改写答对 155/400，原故事 PPL 升到 115,954.50。正式版先读问题，每批混入一段训练故事，并用一批新故事验收。两次实验同时改变了提示顺序和训练内容，问答测试故事也有区别，不能把成绩差异单独归因给某一项。

**课后动手**　交换 John 和 Rose 去的地方，别改问题，观察输出是否跟着变。再给 `predictions.json` 里的一条错题写第三种问法。自定义题没有登记参考答案，前端只显示生成文本，判分由你来做。
