# 01 · `lm_data.py` 精读：读文本、整段划分、词表、滑窗与温度采样

对应代码：[src/lm_data.py](../src/lm_data.py) ｜ 单元测试：[tests/test_project.py](../tests/test_project.py)

## 一、文件功能概述
在 Proj 0 中，我们把整道 408 题干映射成 1 个科目标签；进入 Proj 1 后，任务升级为**字符级语言模型**——给定前面若干个字符，预测紧接着出现的下一个字符，再把抽到的字符拼回输入继续生成英文剧本对白（TinyShakespeare，纯 ASCII，零编码与字体兼容隐患）。

本项目有三个模型脚本（计数 Bigram、神经 Bigram、定长窗口 MLP）和一个续写脚本（`app.py`）。要让它们的 Loss、困惑度（PPL）和生成效果可以公平对比，数据切分、词表编号、滑窗规则、采样屏蔽 `<BOS>` 和格式统计必须完全同口径。`lm_data.py` 负责统一提供这些基础工具。

我们用两段极简纯 ASCII 文本 `["a\nb", "c"]`、上下文窗口 `context_size = 2`，完整走一遍数据变成张量的过程：
* **读文本**：空行分段，段内换行 `"\n"` 保留，得到 `["a\nb", "c"]`；
* **建词表**（`min_count=1`）：预留 `0:<BOS>`、`1:<EOS>`、`2:<UNK>`，其余字符按 ASCII 码排序编号为 `3:\n, 4:a, 5:b, 6:c`；
* **滑窗构造**：每段开头用 `context_size` 个 `<BOS>` 补齐左侧，末尾追加 `<EOS>` 作为最后一道预测目标，**绝不跨段拼接**：

| 所属段 | 输入窗口 `X`（长度 2） | 预测目标 `Y` |
| --- | --- | --- |
| 第 1 段 `"a\nb"` | `[<BOS>, <BOS>]` -> `[<BOS>, a]` -> `[a, \n]` -> `[\n, b]` | `a` -> `\n` -> `b` -> `<EOS>` |
| 第 2 段 `"c"` | `[<BOS>, <BOS>]` -> `[<BOS>, c]` | `c` -> `<EOS>` |

最终返回形状为 `(6, 2)` 和 `(6,)`、类型均为 `torch.long` 的张量 `(X, Y)`。

---

## 二、各部件及其功能

### 1. 路径锚点与三个特殊符号常量
* `PROJECT` / `CORPUS`：基于 `Path(__file__).resolve().parents[1]` 定位项目根目录下的 `data/corpus.txt`，防止切换终端工作目录后找不到语料。
* 三个特殊编号与 Proj 0 的分工变化：

| 编号 | 符号 | 用途 | 与 Proj 0 的区别 |
| ---: | --- | --- | --- |
| `0` | `<BOS>` | 段首占位符，补齐开头不足 `T` 字符的窗口 | 替代定长分类右侧的 `<PAD>`，改为在**左侧**补齐 |
| `1` | `<EOS>` | 段尾结束符，作为每段对白最后一道题的目标 | 分类任务无需停下；生成模型必须学会自己输出 `<EOS>` 结束 |
| `2` | `<UNK>` | 未登录字符，映射低频或未见字符 | 含义与 Proj 0 相同，编号顺移为 `2` |

### 2. `read_blocks()` 与 `split_blocks()`：按空行分段与防泄漏划分
* `read_blocks(path)` 用 `utf-8-sig` 读取文本，遇到空行即用 `"\n".join(lines)` 合并成一段剧本对白，末尾无空行也会补收最后一段。保留 `"\n"` 使模型把换行当普通字符学习，从而学会在角色名 `ROMEO:` 后换行并分段输出台词。
* `split_blocks(blocks, seed=42)` 要求至少 10 段，复制列表后用局部 `random.Random(seed).shuffle()` 打乱，按 **8:1:1** 精确切分为训练（5,777 段）、验证（722 段）、测试（723 段）。

> **课堂提示**：必须**先按整段对白切分，再滑窗构造样本**。如果先滑窗再切分，同一段台词的相邻窗口会同时落入训练集与验证集，造成严重的数据泄漏。

### 3. `build_vocab()`、`token_ids()`、`encode_text()` 与 `load_corpus()`
* `build_vocab(train_blocks, min_count=2)` **只统计训练集**，将出现次数 ≥ `min_count` 的字符按 `sorted(counts)` 排序追加到三个特殊符之后（默认词表 **`67`** 个 token，全语料仅出现 1 次的 `'$'` 被过滤到 `<UNK>`）。
* `token_ids(vocab)` 翻转出 `{字符: 编号}` 字典，`encode_text(text, ids)` 查表并将未知字符映射为 `UNK_ID = 2`。
* `load_corpus(path, seed, min_count)` 串联 `read_blocks -> split_blocks -> build_vocab`，保证各脚本使用完全一致的数据口径。

### 4. `build_dataset(blocks, vocab, context_size)`：不跨段滑窗
```python
for block in blocks:
    context = [BOS_ID] * context_size
    block_ids = encode_text(block, ids) + [EOS_ID]
    for next_id in block_ids:
        inputs.append(context)
        targets.append(next_id)
        context = context[1:] + [next_id]
```
* **细节提醒**：这里必须写 `context = context[1:] + [next_id]` 创建新列表；若原地修改 `context`，已经放进 `inputs` 的历史窗口会被同步改写。
* 无论 `context_size` 是 `1`（Bigram）还是 `16` / `32`（MLP），预测目标序列完全一致（默认训练集 `875,013` 题、验证集 `117,056` 题、测试集 `116,098` 题），因此不同模型的 Loss 和 PPL 可以直接横向对比。

### 5. `count_transitions()`：向量化统计转移次数
将二维坐标 `(当前字符, 下一字符)` 扁平化为 `current * vocab_size + targets`，再用 `torch.bincount(..., minlength=V*V).reshape(V, V)` 统计 `(V, V)` 矩阵。

> **避坑提醒**：不能写成 `counts[current, targets] += 1`——当同一批里 `(i, j)` 重复出现多次时，PyTorch 高级索引 `+=` 只会加 1 次，导致漏计重复转移。

### 6. `sample_next()`、`is_structured_block()` 与 `record_samples()`
* `sample_next(logits, temperature, generator)` 先 `.detach().cpu().clone()` 避免修改调用者原张量，再把 `scores[BOS_ID] = -torch.inf`（确保生成正文时绝不会抽到 `<BOS>`），经 `softmax(scores / temperature)` 后用 `torch.multinomial` 抽样。温度 `< 1` 更保守（默认 `0.8`），`> 1` 更发散。
* `record_samples(output_dir, samples)` 将 20 段生成原样写入 `samples.txt`，并调用 `is_structured_block()` 统计“自然成形的剧本对白”段数：必须同时满足**自主采到 `<EOS>`、不含 `<UNK>`、至少 2 行、首行以 `:` 结尾（角色名）且后续台词行非空**。
