# 第 4 章　拆开多轮对话，核对训练标签

[上一章](03-baseline.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](05-sft.md)

[Proj 2 的答案掩码](../../proj2-minigpt/docs/09_sft_dataset.md)把损失集中在回答部分。张伟的邮件有三轮助手输出，程序把它拆成三条样本，每条只给当前这轮输出算损失。

可以直接对照下表和[训练对话第 1 行](../data/sft_train.jsonl#L1)。自行运行 `inspect` 需要安装[第 1 章](01-setup.md#shell)的训练依赖并准备分词器，CPU 即可，无需模型权重。

<details>
<summary>可选 · 打印三轮标签</summary>

```powershell
& $py src/train.py inspect --model $model
```

</details>

在输出里找到 `turn 1`、`turn 2`、`turn 3` 以及 `SFT targets`。使用 Qwen3-0.6B 分词器时，32 条训练对话会展开成 40 条训练目标，全部 40 条里最长的一条为 747 个词元（来自后面某条较长样本）。张伟这一条产生的前三行在同一批次里对齐到 746 个位置：

| 让模型写什么 | `masked` 前缀（填 -100） | `target` 目标（算损失） | `padding` 右侧补齐（填 -100） |
| --- | ---: | ---: | ---: |
| 查研发部张伟 | 608 | 27 | 111 |
| 用查到的邮箱发信 | 674 | 43 | 29 |
| 告知发送成功 | 735 | 11 | 0 |

如果换了聊天模板或改了工具描述，这些长度数字会相应变化。肉眼核对的重点始终不变：目标段里必须准确出现函数名、回执邮箱和末尾的结束符。

![SFT 多轮拆分与损失掩码](../figures/03-loss.svg)

图里直观展示了为什么不能让整段对话都算损失：模型需要读到系统提示、用户输入和工具回执，但不该学着去替用户提问或替系统伪造回执。

### 模板和标签各管什么

把“模型能读到什么”和“哪些位置要打分”分开理解。

1. **每一轮单独渲染聊天模板。**
   项目的 `render()` 调用聊天模板时传入 `enable_thinking=False`。Qwen3 聊天模板会在**最后一条正在生成/待学习的助手回合**前自动插入空的思考标记 `<think>\n\n</think>\n\n`，形如：
   ```text
   <|im_start|>assistant
   <think>

   </think>

   <tool_call>
   {"name": "search_contacts", "arguments": {"name": "张伟", "department": "research"}}
   </tool_call><|im_end|>
   ```
   但在多轮对话的历史回合里，模板渲染出的空思考前缀与最后一轮可能不一致。为了保证训练时的前缀格式与推理时调用 `add_generation_prompt=True` 严丝合缝，本项目选择把每个助手回合拆成独立样本单独渲染。
2. **标签填 `-100` 的作用。**
   交叉熵默认忽略值为 `-100` 的标签，这些位置不直接贡献损失。模型仍会读取前缀，回答的损失也能通过注意力沿前缀的计算路径反向传播。右侧补齐位置还要用 `attention_mask` 遮住。模型内部已做下一词元移位，例如用位置 0 的输出预测 `labels[1]`。因此在回答区，`labels` 和 `input_ids` 按同一位置填写。

## 4.1 从命令找到执行分支

<a id="train-parse-args"></a>

### `parse_args()`　识别训练命令

[src/train.py · 83–93 行](../src/train.py#L83-L93)

```python
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["inspect", "sft", "merge", "dpo"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--target", choices=["qv", "attn", "all"], default="all")
    p.add_argument("--steps", type=int, default=-1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=2)
    return p.parse_args()
```

位置参数 `stage` 选择下面四个分支。本章使用 `inspect`，保留其他参数的默认值。

<a id="train-main"></a>

### `main()`　区分四个运行分支

[src/train.py · 233–261 行](../src/train.py#L233-L261)

```python
def main():
    args = parse_args()
    check_data()
    set_seed(42)
    base, dest = stage_paths(args)
    if args.stage == "dpo":
        tok = AutoTokenizer.from_pretrained(base)
        tok.padding_side = "right"
        rows = collate = ids = None
    else:
        tok, rows, collate, ids = prepare_inputs(base)
    if args.stage == "inspect":
        preferences(tok, "dpo_train")
        print(tok.decode(rows[0]["input_ids"]))
        return
    if args.stage == "merge":
        return merge_adapter(base, args.out / "sft", dest, tok, ids)
    if not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise SystemExit("训练示例要求原生 BF16 CUDA 显卡")
    model = load(base, torch.bfloat16)
    model.config.use_cache = False
    cfg, opts = lora_config(args), training_options(args, dest)
    if args.stage == "sft":
        trainer = build_sft(model, cfg, opts, tok, rows, collate, ids)
    else:
        trainer = build_dpo(model, cfg, opts, tok)
    fit(trainer, tok, dest)
```

四个分支都会检查数据与路径，区别在于是否加载模型权重，以及接下来做什么。

| 分支 | 需要的材料 | 运行结果 |
| --- | --- | --- |
| `inspect` | 训练依赖和分词器 | 检查 SFT 标签及偏好对，打印样本后退出，不加载模型权重 |
| `sft` | 原模型和示范数据 | 在支持原生 BF16 的 CUDA 显卡上训练第一份适配器 |
| `merge` | 原模型和 SFT 适配器 | 在 CPU 上合并权重，保存并重载 |
| `dpo` | 合并后的模型和偏好对 | 跳过 SFT 数据的重复分词，加载合并权重，在支持原生 BF16 的 CUDA 显卡上训练第二份适配器 |

<a id="train-stage-paths"></a>

### `stage_paths()`　明确读哪个目录、写哪个目录

[src/train.py · 96–106 行](../src/train.py#L96-L106)

```python
def stage_paths(args):
    root = args.out
    base = root / "merged" if args.stage == "dpo" else args.model
    dest = root / ("merged" if args.stage == "merge" else args.stage)
    if args.stage == "dpo" and not (base / "config.json").is_file():
        raise SystemExit("先执行 merge，DPO 以本次合并的 SFT 为参考")
    if args.stage == "merge" and not (root / "sft" / "adapter_config.json").is_file():
        raise SystemExit("缺少 SFT 适配器")
    if args.stage != "inspect" and dest.exists():
        raise SystemExit(f"{dest} 已存在，请另选 --out，避免混用不同实验")
    return base, dest
```

打开实验目录，合并时核对 `sft/adapter_config.json`，做 DPO 时核对 `merged/config.json`。训练和合并会拒绝覆盖已经存在的目标目录。重复实验时，整组步骤都使用同一个新目录。

<a id="train-prepare-inputs"></a>

### `prepare_inputs()`　定好右侧补齐的规则

[src/train.py · 109–116 行](../src/train.py#L109-L116)

```python
def prepare_inputs(base):
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "right"
    rows = supervised(tok, "sft_train")
    collate = DataCollatorForSeq2Seq(tok, label_pad_token_id=-100)
    prefix = inspect_labels(tok, rows, collate)
    print("SFT targets", len(rows), "max length", max(len(r["input_ids"]) for r in rows))
    return tok, rows, collate, prefix
```

训练时把 `padding_side` 固定为 `"right"`，并让组批器把补齐位置的标签设为 `-100`。返回的 `prefix` 是首条样本的前缀词元 ID，会在第 5、6 章用作“探针输入”，验证挂载或合并 LoRA 前后的数值变化。

## 4.2 追踪第一条目标是怎样拼出来的

<a id="common-render"></a>

### `render()`　用同一套聊天模板生成文本

[src/common.py · 124–131 行](../src/common.py#L124-L131)

```python
def render(tok, messages, generate):
    return tok.apply_chat_template(
        messages,
        tools=TOOLS,
        tokenize=False,
        add_generation_prompt=generate,
        enable_thinking=False,
    )
```

把 `messages` 和四个工具定义交给 Qwen3 自带的聊天模板。`generate=True` 会在末尾补上等待助手开口的前缀，`False` 则用于渲染已有回复；设置 `tokenize=False` 是为了拿到纯字符串，方便下一步切分与校验。

<a id="common-split-turn"></a>

### `split_turn()`　找出当前回答从哪里开始

[src/common.py · 134–151 行](../src/common.py#L134-L151)

```python
def split_turn(tok, history, reply):
    # 每个助手回合单独渲染。历史回合的空思考前缀可能与最后一轮不同。
    prefix = render(tok, history, True)
    full = render(tok, history + [reply], False).removesuffix("\n")
    if not full.startswith(prefix) or not full.endswith(tok.eos_token):
        raise ValueError("请核对 Qwen3 模板的助手前缀和结束符")
    answer = full[len(prefix) :]
    a = tok.encode(prefix, add_special_tokens=False)
    b = tok.encode(answer, add_special_tokens=False)
    if (
        a + b != tok.encode(full, add_special_tokens=False)
        or len(b) < 2
        or b[-1] != tok.eos_token_id
    ):
        raise ValueError("分词边界不一致或缺少回答")
    if len(a) + len(b) > LIMIT:
        raise ValueError("超长样本，先检查消息长度，禁止静默截断")
    return prefix, answer, a, b
```

这段代码的做法是把“等助手开口的文本 `prefix`”和“助手答完的完整文本 `full`”都渲染出来，切掉相同前缀得到 `answer`，再分别编码成 ID 列表 `a` 和 `b`。其中有三个关键防线：

- **边界对齐检查**（`a + b != tok.encode(full, ...)`）：BPE 分词器在拼接处偶尔会把两个相邻字符合并成一个新词元，必须重编全文核对。
- **非空回答检查**（`len(b) < 2`）：因为最后一个位置固定是结束符 `eos_token_id`，长度小于 2 就意味着正文为空。
- **禁止静默截断**：超过 `LIMIT = 1536` 直接报错，防止末尾结束符被悄悄裁掉导致模型学不会停止。

如果换模型或模板时这里报边界错，可打印 `repr(prefix[-100:])` 和 `repr(full[len(prefix)-100:len(prefix)+60])` 检查换行与特殊标记。

<a id="common-supervised"></a>

### `supervised()`　让同一段对话贡献多个训练目标

[src/common.py · 154–168 行](../src/common.py#L154-L168)

```python
def supervised(tok, split):
    rows = []
    for item in read(split):
        msgs = item["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                _, _, a, b = split_turn(tok, msgs[:i], m)
                rows.append(
                    {
                        "input_ids": a + b,
                        "attention_mask": [1] * (len(a) + len(b)),
                        "labels": [-100] * len(a) + b,
                    }
                )
    return rows
```

每遇到一条助手消息，就用它之前的所有消息 `msgs[:i]` 当历史，单独切出一条训练样本。数据集中前四条多轮邮件各有三个助手回合，其余 28 条各有一个，因此 `4 × 3 + 28 = 40` 条目标。

## 4.3 验证掩码，故意让它失败一次

<a id="train-inspect-labels"></a>

### `inspect_labels()`　从原始消息独立找边界

[src/train.py · 50–62 行](../src/train.py#L50-L62)

```python
def inspect_labels(tok, rows, collate):
    first = read("sft_train")[0]["messages"]
    prefixes = [
        tok.encode(render(tok, first[:i], True), add_special_tokens=False)
        for i, m in enumerate(first)
        if m["role"] == "assistant"
    ]
    if len(prefixes) != 3:
        raise ValueError("首条课例应含三个助手回合")
    batch = collate(rows[:3])
    for i, prefix in enumerate(prefixes):
        check_target(batch, i, rows[i], prefix, tok)
    return prefixes[0]
```

如果直接从 `labels` 里找“第一个不是 `-100` 的位置”来校验自己，属于自己证明自己，边界错一位根本查不出来。这里特意重新读取第一条原始对话独立算出三个前缀长度，再送进 `check_target()`。因为函数依赖首行是三轮邮件，自己扩充数据时记得保留第一行。

<a id="train-check-target"></a>

### `check_target()`　对照组批后真实的标签

[src/train.py · 26–47 行](../src/train.py#L26-L47)

```python
def check_target(batch, index, row, prefix, tok):
    labels = batch["labels"][index]
    start, end = len(prefix), len(row["labels"])
    if row["input_ids"][:start] != prefix:
        raise ValueError("输入与独立渲染的对话前缀不符")
    masked = torch.all(labels[:start] == -100) and torch.all(labels[end:] == -100)
    target = labels[start:end]
    if not masked or not torch.equal(target, batch["input_ids"][index, start:end]):
        raise ValueError("掩码或目标错误")
    if len(target) == 0 or target[-1].item() != tok.eos_token_id:
        raise ValueError("结束符错误")
    print(
        "turn",
        index + 1,
        "masked",
        start,
        "target",
        end - start,
        "padding",
        len(labels) - end,
        tok.decode(target.tolist()),
    )
```

拿到组批器补齐后的张量后，用独立前缀长度 `start` 和有效长度 `end` 切出三段，同时核对两端全为 `-100`、中间目标段与输入完全一致、且末尾是结束符。

下面在内存里故意把前缀最后一个 `-100` 放开，测试检查函数是否真能抓出来：

<details>
<summary>可选 · 故意放开一个标签，检查程序能否发现错误</summary>

```powershell
@'
import sys
sys.path.insert(0, "src")
from train import prepare_inputs, inspect_labels
tok, rows, collate, prefix = prepare_inputs(sys.argv[1])
i = len(prefix) - 1
rows[0]["labels"][i] = rows[0]["input_ids"][i]
try:
    inspect_labels(tok, rows, collate)
except ValueError as error:
    print(error)
else:
    raise AssertionError("检查遗漏了一个前缀词元")
'@ | & $py - $model
```

</details>

看到打印“掩码或目标错误”才算通过。这一步只改了内存对象，重新跑一次 `inspect` 确认一切正常，就能进入第 5 章挂上 LoRA 开训。

---

[上一章](03-baseline.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](05-sft.md)
