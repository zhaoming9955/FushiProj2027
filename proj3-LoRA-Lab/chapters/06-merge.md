# 第 6 章　合并权重，重载并收集错误

[上一章](05-sft.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](07-dpo.md)

打开 VS Code 左侧的实验文件夹，确认 `sft/adapter_config.json` 已生成。合并时用原模型和这份适配器生成独立的 `merged/`。只读课堂记录，可以直接从第 6.2 节的王磊案例开始。

## 6.1 合并权重，重新读一次

<details>
<summary>合并实验 · 在 CPU 上合并并重载模型</summary>

在[第 1 章设置好变量](01-setup.md#shell)的终端中运行。

```powershell
& $py src/train.py merge --model $model --out $run
```

</details>

传入的 `--model` 必须与第 5 章 SFT 使用的原模型完全一致。合并阶段会在 CPU 内存中加载完整模型并做前向探针校验（换成 1.7B 时会比 GPU 上慢一些），磁盘也需要预留一份完整权重的空间。跑完后核对 `$run/merged` 下不仅有 `config.json`，还有 `.safetensors` 权重和分词器文件。

> **关于加载警告**：使用 Transformers 4.57 加载合并目录时，终端可能会提示一条 Mistral 分词正则相关的 warning。我们已逐一核对合并前后的模板、词表及全部训练/测试样本的词元 ID，结果完全一致，可放心忽略，不必改动分词正则。

<a id="train-merge-adapter"></a>

### `merge_adapter()`　用同一输入对照三次加载状态

[src/train.py · 119–130 行](../src/train.py#L119-L130)

```python
def merge_adapter(base, adapter, dest, tok, ids):
    tuned = PeftModel.from_pretrained(load(base, torch.bfloat16), adapter)
    before = probe(tuned, ids)
    model = tuned.merge_and_unload(safe_merge=True)
    after = probe(model, ids)
    compare("adapter vs merged", before, after, tok)
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    del model, tuned
    reload_logits = probe(load(dest, torch.bfloat16), ids)
    compare("merged vs reload", after, reload_logits, tok)
    torch.testing.assert_close(after, reload_logits, rtol=0, atol=0)
```

函数用同一段探针前缀依次记录三个状态：

1. **合并前（`before`）**：加载原模型并挂上 `sft` 适配器，测得末位 logits。
2. **合并后（`after`）**：调用 `merge_and_unload(safe_merge=True)` 将 $W_0 + \frac{\alpha}{r} B A$ 算进主权重并卸载适配器包装。`safe_merge=True` 会拦截 NaN/Inf 等数值异常，但不会替你校验基座模型有没有选错。
3. **写盘重载后（`reload_logits`）**：保存模型和分词器、释放内存对象再重新读回，用零容差断言确认写盘与重载没有丢精度。

这里复用了第 5 章的 [probe() 和 compare()](05-sft.md#train-probe)。在 0.6B 上会看到类似下面的输出（`151657` 解码出来就是 `<tool_call>`，说明模型第一步准备调用工具）：

```text
adapter vs merged max_abs_delta 0.5 top1 151657 151657 <tool_call> <tool_call>
merged vs reload max_abs_delta 0.0 top1 151657 151657 <tool_call> <tool_call>
```

第一行首选词元一致，但部分 logits 差了 0.5——这是因为 BF16 有效位数较少，分别计算旁路和主路后相加，与合并权重后计算存在舍入与运算顺序差异（0.5 只是本次观察值，并非通用误差上限）。第二行差值为 0.0，验证了落盘重载严格一致。当然，单条探针不能代表全部题目，接下来还是要跑一遍完整评测。

## 6.2 在同一批题上重测

在编辑器里并排打开[原模型记录](../records/base.jsonl#L3)和 [SFT 记录](../records/sft.jsonl#L3)，查找“王磊”，展开自动换行，对照 `turns` 里的第一条输出。用户只给了姓名、主题和正文，没有提供邮箱和部门。

<details>
<summary>单卡实验 · 生成自己的 SFT 记录</summary>

```powershell
& $py src/evaluate.py sft --out $run
```

在同一实验目录里对照第 3 章生成的 `base.jsonl` 与本次的 `sft.jsonl`。如果跳过了基线生成，可阅读随附结果。正式比较三阶段时请使用同一组实验的数据。

</details>

在随附记录中，原模型直接给王磊编了一个邮箱；两步 SFT 之后，模型改成查询通讯录，却凭空替王磊填了 `engineering`（工程部）。两条输出在 JSON 格式上都合法，所以判断模型是否真正改善，必须逐项核对参数是不是来自用户请求或工具回执。

## 6.3 收集训练候选，别把测试题拿来造数据

打开[采样记录](../records/mine.jsonl)，搜索 `mine-2`，比较孙洁这条请求的四次回答。文件有两道题，每题四行，`sample` 从 0 到 3。

<details>
<summary>单卡实验 · 生成八条候选记录</summary>

```powershell
& $py src/evaluate.py mine --out $run
```

运行后打开自己实验目录里的 `mine.jsonl`，按同样方法核对。

</details>

背后复用的是第 3 章的三个函数：[main()](03-baseline.md#evaluate-main) 切换到 [data/mine.jsonl](../data/mine.jsonl) 并把每题重复次数设为 4，[generation_options()](03-baseline.md#evaluate-generation-options) 开启温度 0.8 的随机采样，[write_records()](03-baseline.md#evaluate-write-records) 用 `sample` 给同题多次尝试编号。

看其中的 `mine-2`（“寄信给孙洁，标题‘问候’，正文‘最近好吗？’”）：如果模型再次胡猜 `engineering` 或编造邮箱，就能保留这条请求和错误调用，再手写一条正确追问（“孙洁的邮箱是什么？也可以告诉我她在哪个部门。”）配成一对偏好数据。挑选候选时留意下面三类情况：

| 看到的内容 | 处理方式 |
| --- | --- |
| 多次采样撞出完全相同的错误 | 去重后保留有代表性的样本 |
| 回答只在措辞上和参考句不同 | 对照用户意图人工核实，避免仅凭严格匹配失败就把它当负例 |
| 输出的 JSON 本身已损坏 | 保留原文用于排查格式问题，不要人工修好后再冒充模型原输出 |

注意 `mine.jsonl` 存的是采样轨迹和评分，与 DPO 要求的 `prompt / chosen / rejected` 结构不同，不能直接改名喂给训练器。下一章把孙洁这条采样整理成标准偏好对，再用随附的偏好数据跑两步 DPO。

---

[上一章](05-sft.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](07-dpo.md)
