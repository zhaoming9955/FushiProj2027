# 10 · `sft_train.py` 精读 · 17,587,712 个参数一起学答题

对应代码 [src/sft_train.py](../src/sft_train.py) ｜ 上一步 [标签与补齐](09_sft_dataset.md)

## 一、文件功能概述

同学经常把两个“全”混在一起。全参数微调时，能不能只给答案打分？当然可以。先看这张表。

| 你要控制什么 | 本项目怎样做 | 到哪里检查 |
| --- | --- | --- |
| 模型从哪里出发 | 恢复预训练的结构和权重 | `load_model_from_checkpoint` |
| 哪些位置接受监督 | 问答样本只计答案和 EOS | `y != -100` |
| 哪些参数允许更新 | 全部可训练参数交给 AdamW | `full_optimizer` |
| 怎样判定进步 | 在验证题上算答案损失 | `answer_loss` |

**SFT** 描述学习任务，**全参数**描述可更新范围。下一项目用 LoRA 时仍然能做 SFT，通常会冻结原权重，训练新增的低秩矩阵。全参数训练也不保证每个标量在每一步都有非零梯度。

## 二、沿代码走一遍

1. **恢复权重**。把第 6 步的 `config` 和 `model_state_dict` 一起读回来。换任务后新建优化器。沿用预训练最后几步的学习率或动量会改变实验条件。
2. **查漏与去重**。先调用 `requires_grad_(True)`，再复用第 5 步的分组。`wte.weight` 和 `lm_head.weight` 共用一块参数。拿优化器各组的参数和 `model.parameters()` 做集合比较，还要比较列表与集合长度以发现重复项。
3. **训练一步**。进入 `model.train()`，取出一批题，设置学习率，清梯度，前向传播，反向传播，裁剪至 1.0，最后才是 `optimizer.step()`。支持 BF16 的 CUDA 设备开启混合精度，其他情况用 FP32。
4. **定期验收**。第 0 步先测起点。每 200 步切到 `eval()` 并关闭梯度，把固定 256 道训练题和 400 道验证题各算一遍。下一步恢复训练模式。选择验证损失最低的已训练权重，测试题不参与选择。

### 408 计组小练习

按 FP32 粗估，权重、梯度、AdamW 的一阶矩与二阶矩各用 4 字节。仅这四份就约为 $17{,}587{,}712 × 16 ÷ 2^{20} ≈ 268.4$ MiB。还有激活值、注意力中间量、词表 logits、显存分配器等开销。显存不足时先调小问答批次。

## 三、为什么多塞一行故事

第一次实验只练短答案，原故事的预测能力大幅退步。于是我们给每批 32 道题附加 1 个来自 `data/train.bin` 的连续片段，复习 32 次下一个 token 预测。它占单独一行，和问题之间没有跨行注意力。验证问答时去掉这一行。

假设每道题恰好有 1 个答案 token 加 1 个 EOS。每批就有 64 个问答标签和 32 个续写标签，续写占有效标签的 $32 / (64 + 32) = 1/3$。**样本数占比与损失占比不同**。调小 batch size 时也会改变两种任务的相对权重。

再算一道题。第一批有效标签 2 个，平均损失 1。第二批只有 1 个，平均损失 4。全体平均应为 $(2 × 1 + 1 × 4)/3 = 2$。直接平均两个 batch 会得到 2.5。`answer_loss()` 逐批先乘回有效标签数，再统一做除法。

## 四、动手验收

在参考版项目目录运行，先确认 `data/train.bin` 和 `checkpoints/modern/best_model.pth` 存在。没有权重时先完成第 6 步。

```bash
python -m unittest tests.test_sft.SFTTests.test_all_parameters_and_real_update tests.test_sft.SFTTests.test_loss_weighted_by_valid_tokens -v
python -m src.sft_train
```

打开 `checkpoints/sft/metrics.json`。核对 `parameters`、`best_step`、`best_val_loss` 与 `history`。微调权重另存到 `checkpoints/sft/best_model.pth`。训练记录里的 SHA-256 用于检查两次加载的文件是否一致。重新训练后记得重新评测。

**复试加分实验**　保持问题位置、数据、基座、步数和随机种子不变，用 `python -m src.sft_train --no-replay --output-dir checkpoints/sft-no-replay` 再跑一次。先在验证集完成方案选择，再按 [第 11 步](11_evaluate_sft.md) 用 `--sft-dir checkpoints/sft-no-replay` 回测。讲清楚哪一个变量变了，才能讨论复习旧数据的作用。
