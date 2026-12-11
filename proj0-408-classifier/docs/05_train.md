# 05 · `train.py` 精读：训练五步曲、验证选优与过拟合观察

对应代码：[src/train.py](../src/train.py)

## 一、文件功能概述
写完 `model.py` 后，模型已经能给题干打出四个分数，但参数仍是随机初始化的，并不知道“页表”属于操作系统。`train.py` 让模型反复经历：

```text
读题 -> 给四科打分 -> 对照正确科目算误差 -> 根据梯度更新参数
```

`train.py` 完成四件事：
1. **训练模型**：在训练集上逐批更新参数；
2. **验证选优**：每轮结束后用验证集评估，只保留验证准确率最高的那一轮权重；
3. **最终测试**：所有轮次结束后，加载最佳权重在测试集上评估一次并记录误判；
4. **留痕保存**：输出权重、词表、曲线图与指标 JSON，供 `predict.py` 和复盘使用。

---

## 二、各部件及其功能

### 1. `train_one_epoch()`：完整学一遍训练集
先区分两个基本概念：
* **一个批次（batch）**：一次送进模型的一组题（默认 `32` 题），每处理完一批就更新一次参数；
* **一轮（epoch）**：把整个训练集完整过一遍。

函数先调用 `model.train()` 切换到训练模式，**使 `Flatten` 模型的 `Dropout` 生效**。随后遍历每个批次 `(x, y)`，执行必须牢记的 **PyTorch 训练五步曲**：

```python
optimizer.zero_grad()            # 1. 清空上一批累计的梯度（PyTorch 默认累加）
logits = model(x)                # 2. 前向传播，得到形状 (B, 4) 的原始得分（每道题四个科目分）
loss = criterion(logits, y)      # 3. 用真实标签计算该批的平均交叉熵损失
loss.backward()                  # 4. 反向传播，计算损失对所有可训练参数的梯度
optimizer.step()                 # 5. 优化器（Adam）根据梯度更新参数
```

### 2. `evaluate()`：评估验证集或测试集
* `model.eval()` 关闭 `Dropout` 的随机丢弃；
* `@torch.no_grad()` 关闭梯度记录，节省内存并加快速度。

当传入 `bad_cases` 列表时，由于测试 `DataLoader` 未打乱顺序，函数可通过累计偏移 `offset + index` 精准找回原题干（加 `2` 对应含表头的 CSV 行号），记录最多 12 条测试误判及其四科 Softmax 概率。

### 3. `plot_curves()` 与 `save_json()`：结果可视化与落盘
* `plot_curves()` 并排绘制 Loss 和 Accuracy 的训练/验证双曲线，并用竖虚线标出最佳轮次，保存为 PNG；
* `save_json()` 以 `ensure_ascii=False, indent=2` 写入 UTF-8 JSON，让中文题干可读、缩进更清楚。

### 4. `run()`：组织一次完整实验
1. **准备词表与数据集**：设置随机种子，先调用 `load_csv()` 读取训练题干并构建 `Vocab`（只用训练集统计），再把建好的词表传给训练/验证 `TextDataset`。训练 `DataLoader` 开启 `shuffle=True`，验证和测试关闭打乱。
2. **搭建组件**：用 `build_model()` 创建网络，配置 `CrossEntropyLoss` 与 `Adam` 优化器。
3. **逐轮训练与选优**：每轮调用 `train_one_epoch()` 和 `evaluate()`，仅当验证准确率严格刷新历史最佳时才保存 `best_model.pth`（同分保留最早轮次）。
4. **最终测试**：循环结束后读回最佳权重，此时才首次加载 `test.csv` 做测试评估。
5. **安全替换产物**（参考版工程细节）：先写入临时目录，全部成功后再原子替换到输出目录，防止中途报错覆盖掉上一轮完整实验结果。

### 5. 输出产物清单

| 文件 | 内容 |
| --- | --- |
| `best_model.pth` | 最佳轮次模型权重、超参配置、轮次编号及词表校验映射 |
| `vocab.json` | 字符 -> ID 映射表 |
| `metrics.json` | 样本数、词表大小、逐轮指标与测试成绩 |
| `learning_curve.png` | 训练与验证的 Loss / Accuracy 双曲线 |
| `bad_cases.json` | 测试集前 12 条误判详情 |

### 6. `main()` 与课堂对照命令

| 命令 | 模式 | Dropout | Weight decay | 输出目录 |
| --- | --- | ---: | ---: | --- |
| `python -m src.train --mode mean` | Mean | `0.0` | `0.0` | `checkpoints/mean/` |
| `python -m src.train` | Flatten（默认正则化） | `0.5` | `0.0001` | `checkpoints/` |
| `python -m src.train --dropout 0 --weight-decay 0 --output-dir checkpoints/flatten_no_reg` | Flatten（无正则化对照） | `0.0` | `0.0` | `checkpoints/flatten_no_reg/` |

> **课堂提示**：先跑无正则化对照，再跑默认 Flatten，能让学生最直观地看到 Dropout 与 weight decay 如何压制过拟合。
