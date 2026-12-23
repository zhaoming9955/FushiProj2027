# 第 5 章　挂上 LoRA，完成两步 SFT

[上一章](04-mask.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](06-merge.md)

掩码核对无误后，就可以挂上 LoRA 做监督微调了。本章只跑两步参数更新（`--steps 2`），先确认目录、显存、日志和适配器保存全链路畅通，再决定要不要跑满整轮。

## 5.1 启动 SFT

```powershell
& $py src/train.py sft --model $model --out $run --steps 2
Get-ChildItem "$run/sft" -File | Select-Object Name,Length
Get-Content "$run/sft/adapter_config.json" -Encoding UTF8 | ConvertFrom-Json |
    Select-Object r,lora_alpha,lora_dropout,target_modules
```

终端跑完后，别急着盯 loss，先看这两行关键信号：一是 `base vs fresh`（刚挂上 LoRA 时，同一输入末位 logits 的最大绝对差应为 `0.0`），二是 `trainable params`——0.6B 在秩 16、七个投影下的可训练参数为 10,092,544 个；如果换成 1.7B 的同配置，按层结构计算为 17,432,576 个。

![LoRA 低秩分解与三档挂载范围](../figures/02-lora.svg)

### 从一个投影层看懂 LoRA

把输入 $x$ 写成长度为 $k$ 的列向量，投影层的权重 $W_0 \in \mathbb{R}^{d \times k}$ 把它变成长度为 $d$ 的输出。LoRA 冻结 $W_0$，在旁边加两步。先用 $A \in \mathbb{R}^{r \times k}$ 把输入压到 $r$ 维，再用 $B \in \mathbb{R}^{d \times r}$ 把它变回 $d$ 维。两条路径的结果就能相加。推理时的计算如下。

$$h = W_0 x + \frac{\alpha}{r} B A x$$

- **为什么省参数**：参数量从 $d \times k$ 降为 $r \times (d + k)$，例如当 $d=k=2048, r=16$ 时，单层参数量压缩到原来的约 1.5%。
- **为什么 `base vs fresh` 差值为 0**：初始化时 $A$ 用随机分布、$B$ 全设为 0，因此刚挂上时旁路输出严格为 0，不会破坏原模型已有的能力。
- **`alpha / r` 起什么作用**：它控制旁路增量的缩放倍数。本脚本把 `lora_alpha` 固定设为 `2 * r`，方便你在调整秩 `r` 做对比实验时，保持缩放比例（2）不变。
- **每层的七个投影。** 其中四个是你在 Proj 2 写过的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，另三个在前馈网络里，分别是 `gate_proj`、`up_proj`、`down_proj`。脚本默认用 `all`，每层七处都挂 LoRA。改成 `qv` 只训练两处的适配器，可训练参数更少。

## 5.2 对照训练代码

<a id="train-load"></a>

### `load()`　按指定精度加载权重

[src/train.py · 22–23 行](../src/train.py#L22-L23)

```python
def load(path, dtype):
    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
```

只负责把 HuggingFace 仓库或本地合并目录按指定精度载入内存，上卡动作留给调用方决定。若第 4 章分词器能顺利下载而这里报错，通常是权重下载中断或磁盘空间不足。

<a id="train-lora-config"></a>

### `lora_config()`　选择在哪些投影上训练

[src/train.py · 133–146 行](../src/train.py#L133-L146)

```python
def lora_config(args):
    modules = {
        "qv": ["q_proj", "v_proj"],
        "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all": "all-linear",
    }[args.target]
    return LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=modules,
    )
```

`--target` 对应三档挂载范围（与图 2 下半表一一对应）：`qv` 只挂查询和值投影，`attn` 覆盖全部四个注意力投影，`all` 通过 PEFT 的 `"all-linear"` 额外覆盖前馈网络的 `gate`/`up`/`down`。旁路 `lora_dropout=0.05` 仅在训练时生效，进入 `eval()` 或合并后自动关闭。

<a id="train-training-options"></a>

### `training_options()`　找到步数、批量和日志目录

[src/train.py · 149–166 行](../src/train.py#L149-L166)

```python
def training_options(args, dest):
    return {
        "output_dir": str(dest),
        "bf16": True,
        "learning_rate": 1.5e-4 if args.stage == "sft" else 1e-5,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.accum,
        "max_steps": args.steps,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "num_train_epochs": args.epochs,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "tensorboard",
        "logging_dir": str(args.out / "logs" / args.stage),
        "seed": 42,
    }
```

这份公共字典同时服务 SFT 和 DPO：单次上卡微批量为 1，配合 `--accum 2`，每累积 2 条样本更新一次参数，因此 `--steps 2` 实际只看过 4 条样本；40 条 SFT 目标跑满 1 轮需要 20 步（想按轮数训练时去掉 `--steps`，改传 `--epochs 1` 或 `3`）。

有两个工程细节值得留意：

- `gradient_checkpointing` 通过反传时重算激活值来省显存；配合冻结基座的 LoRA 训练时，必须把 `use_reentrant` 设为 `False`，否则 PyTorch 默认的重入式检查点容易触发梯度告警甚至导致旁路梯度断流。
- `save_strategy="no"` 关闭了中途定期存档，只在训练结束后由 `fit()` 统一落盘，因此中途强制打断不会留下检查点。

<a id="train-probe"></a>

### `probe()`　对同一段输入取下一词元分数

[src/train.py · 65–74 行](../src/train.py#L65-L74)

```python
@torch.no_grad()
def probe(model, ids):
    model.eval()
    x = torch.tensor([ids], device=model.device)
    return (
        model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
        .logits[0, -1]
        .float()
        .cpu()
    )
```

拿第 4 章的首条前缀做一次大小为 1 的推理，用 `logits_to_keep=1` 只取出最后一个位置对整个词表的打分（logits），再转成 float32 拷贝回 CPU 保存，避免后续权重更新或释放显存时受到影响。

<a id="train-compare"></a>

### `compare()`　读出两种差异

[src/train.py · 77–80 行](../src/train.py#L77-L80)

```python
def compare(label, a, b, tok=None):
    top_a, top_b = a.argmax().item(), b.argmax().item()
    extra = (tok.decode([top_a]), tok.decode([top_b])) if tok is not None else ()
    print(label, "max_abs_delta", (a - b).abs().max().item(), "top1", top_a, top_b, *extra)
```

`max_abs_delta` 打印两个 logits 向量逐项相减的最大绝对差，`top1` 打印分数最高的首选词元 ID（传入 `tok` 时还会同时解码出对应字符串，比如 `<tool_call>`）。函数本身只负责观测打印，是否要求零误差由外层断言决定。

<a id="train-build-sft"></a>

### `build_sft()`　挂载适配器并交给 Trainer

[src/train.py · 169–183 行](../src/train.py#L169-L183)

```python
def build_sft(model, cfg, opts, tok, rows, collate, ids):
    model.to("cuda")
    initial = probe(model, ids)
    model = get_peft_model(model, cfg)
    first = probe(model, ids)
    compare("base vs fresh", initial, first, tok)
    torch.testing.assert_close(initial, first, rtol=0, atol=0)
    return Trainer(
        model=model,
        args=TrainingArguments(**opts),
        data_collator=collate,
        processing_class=tok,
        train_dataset=rows,
        eval_dataset=supervised(tok, "sft_val"),
    )
```

挂载前后各跑一次 `probe()`，并用零容差 `assert_close` 验证“零初始化的 LoRA 不改变原模型输出”。若这里触发断言，优先排查模型是否处于 `eval()` 模式（dropout 是否关闭）以及初始化配置。校验通过后才把训练集和验证集交给 `Trainer`。

<a id="train-fit"></a>

### `fit()`　训练、验证并保存

[src/train.py · 221–230 行](../src/train.py#L221-L230)

```python
def fit(trainer, tok, dest):
    trainer.model.print_trainable_parameters()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print("train peak MiB", round(torch.cuda.max_memory_allocated() / 2**20))
    torch.cuda.reset_peak_memory_stats()
    print("validation", trainer.evaluate())
    print("eval peak MiB", round(torch.cuda.max_memory_allocated() / 2**20))
    trainer.save_model(str(dest))
    tok.save_pretrained(dest)
```

真正执行训练、验证和落盘的 API 都很直观，这里重点看中间两次 `reset_peak_memory_stats()`：它们把训练和验证的显存峰值拆开记录，方便定位哪一步吃显存。要注意，`max_memory_allocated()` 只统计当前进程由 PyTorch 分配的显存，不等同于 `nvidia-smi` 看到的整卡占用。最后把适配器和分词器写到同一目录，方便下一章合并。

## 5.3 看到哪一行才算成功

| 日志或文件 | 判断标准 |
| --- | --- |
| `trainable params` | 大于 0，且与当前模型规格和挂载范围一致 |
| `validation` | 出现有限数值的 `eval_loss`（本机两步参考约 2.1212，仅作冒烟观察而非及格线） |
| `adapter_config.json` | 能读出预期的 `r`、`lora_alpha` 和 `target_modules` |
| `adapter_model.safetensors` | 权重文件存在且大小非零 |

如果遇到显存不足（OOM），先用 `nvidia-smi` 检查是否有其他进程占卡。由于微批量已经是 1，调大 `--accum` 无法把单条超长样本再拆小，此时应先切回 0.6B，或检查是否混入了过长的自定义对话。

## 5.4 可选练习：换一组挂载配置

主线继续保留 `$run`，下面另开目录观察“秩 8 + 仅挂载 `q/v`”的参数量变化。注意这次同时改了两个变量，不要把准确率差异单独归因给秩：

```powershell
& $py src/train.py sft --model $model --out runs/qv8 --target qv --rank 8 --steps 2
```

如果要做严谨的消融对比，应控制单一变量：先固定 `rank=16` 对比 `qv`、`attn`、`all`；再固定 `all` 对比秩 `4、8、16、32`。每组换独立输出目录，保持数据、随机种子和步数相同，再按第 6 章合并并记录漏掉的具体题号。

---

[上一章](04-mask.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](06-merge.md)
