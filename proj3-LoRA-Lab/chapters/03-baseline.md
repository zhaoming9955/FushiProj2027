# 第 3 章　跑原模型，读懂一次工具调用

[上一章](02-data.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](04-mask.md)

微调前的回答是比较 SFT 和 DPO 的基准。读随附记录时不需要模型，自己训练则要保留同一版本的原模型输出。

## 3.1 读懂原模型的回答

在 VS Code 里打开 [records/base.jsonl](../records/base.jsonl#L3)，按 `Ctrl+G` 输入 `3`。这条 `ask` 记录里，用户只给了王磊的姓名、主题和正文。查看 `turns`，模型直接编了 `王磊@example.com` 请求发信，程序判为 `unexpected_call`。

<details>
<summary>GPU 实验 · 生成自己的基准记录</summary>

按[第 1 章](01-setup.md#shell)恢复变量。已有权重时，`$model` 指向含配置、分词器和权重的本地目录。直接填模型名会在首次加载时联网下载。选择独立的 `$run` 目录，避免覆盖之前的 `base.jsonl`。

```powershell
& $py src/evaluate.py base --model $model --out $run
```

在资源管理器展开 `runs/demo` 或自选目录，打开新生成的 `base.jsonl`。文件中应有 10 条记录。

</details>

![工具调用循环](../figures/01-loop.svg)

打开 [evaluate.py](../src/evaluate.py)，沿着模型选择和多轮对话两个步骤阅读。

## 3.2 哪个阶段用哪份模型

<a id="evaluate-main"></a>

### `main()`　让生成函数只接收历史消息

[src/evaluate.py · 160–174 行](../src/evaluate.py#L160-L174)

```python
def main():
    args = parse_args()
    if args.stage == "compare":
        return compare(args.out)
    from transformers import set_seed

    set_seed(42)
    path, tok, model = load_stage(args)
    mining = args.stage == "mine"
    opts = generation_options(tok, mining)
    generate_turn = partial(generate, tok=tok, model=model, opts=opts)
    cases = read("mine" if mining else "test")
    records = write_records(args, cases, 4 if mining else 1, path, opts, generate_turn)
    if not mining:
        summary(cases, records)
```

`compare` 在导入 GPU 库前返回，离线评分用不到 PyTorch 或 Transformers。其余模式固定随机种子 42，再用 `functools.partial` 绑定模型、分词器和生成参数。`run()` 只需传入 `history`，因此第 3.4 节可以把模型换成读取记录的函数。

<a id="evaluate-parse-args"></a>

### `parse_args()`　把命令行拆成三个字段

[src/evaluate.py · 85–90 行](../src/evaluate.py#L85-L90)

```python
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["base", "sft", "dpo", "mine", "compare"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    return p.parse_args()
```

位置参数 `stage` 决定执行哪个阶段，`--model` 指定原始权重，`--out` 自动转成 `Path` 对象。它与第 4 章 `train.py` 里的同名函数互不影响；忘记选项名时执行 `& $py src/evaluate.py --help`。

<a id="evaluate-load-stage"></a>

### `load_stage()`　分开原模型、合并模型和第二个适配器

[src/evaluate.py · 93–109 行](../src/evaluate.py#L93-L109)

```python
def load_stage(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise SystemExit("模型推理示例要求原生 BF16 CUDA 显卡")
    path = args.model if args.stage == "base" else args.out / "merged"
    if args.stage != "base" and not (path / "config.json").is_file():
        raise SystemExit("先合并 SFT")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    if args.stage == "dpo":
        model = PeftModel.from_pretrained(model, args.out / "dpo")
    return path, tok, model.to("cuda").eval()
```

模型加载路径按阶段分流：`base` 读 `args.model`，`sft` 和 `mine` 读 `args.out/merged`，`dpo` 则在 `merged` 上再叠挂 `args.out/dpo`。注意 `--model` 只在 `base` 阶段生效，后面三个阶段都会从 `--out` 目录读取合并好的权重。若提示“先合并 SFT”，核对 `--out` 路径和 `merged/config.json` 是否存在。

<a id="evaluate-generation-options"></a>

### `generation_options()`　让评测可比，让采样有变化

[src/evaluate.py · 112–121 行](../src/evaluate.py#L112-L121)

```python
def generation_options(tok, mining):
    return {
        "do_sample": mining,
        "max_new_tokens": 192,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "temperature": 0.8 if mining else None,
        "top_p": 0.9 if mining else None,
        "top_k": 0 if mining else None,
    }
```

正式评测（`base`/`sft`/`dpo`）采用贪心解码（`do_sample=False`），保证同输入可复现，每轮最多生成 192 个新词元；只有 `mine` 采样模式开启随机性（温度 0.8、`top_p=0.9`）以便多试几次暴露潜在错误。这份字典会同时写进 JSONL 记录，如果只给某个阶段改了生成上限，第 8 章的 `compare` 会直接拒绝对比。

## 3.3 跟踪一封邮件

<a id="evaluate-generate"></a>

### `generate()`　裁掉输入，只保留新生成的回答

[src/evaluate.py · 124–134 行](../src/evaluate.py#L124-L134)

```python
def generate(history, *, tok, model, opts):
    import torch

    prompt = render(tok, history, True)
    inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(**inputs, **opts)
    ids = output[0, inputs.input_ids.shape[1] :]
    stopped = len(ids) > 0 and ids[-1].item() == tok.eos_token_id
    text = tok.decode(ids[:-1] if stopped else ids, skip_special_tokens=False)
    return {"text": text, "stopped": stopped}
```

`model.generate()` 返回的是“输入提示 + 新生成内容”的完整序列，因此必须用 `inputs.input_ids.shape[1]` 切掉前半段——如果不裁掉提示，系统提示里的工具示例就会混进评分器。确认新生成序列非空且最后一个 ID 等于 `eos_token_id` 时，记 `stopped=True` 并去掉这个结束符后再解码；如果没正常停住，则完整保留原文方便排查截断原因。

<a id="evaluate-run"></a>

### `run()`　决定什么时候继续下一轮

[src/evaluate.py · 31–48 行](../src/evaluate.py#L31-L48)

```python
def run(case, generate):
    history = [{"role": "user", "content": case["prompt"]}]
    turns = []
    for step in case["steps"]:
        turn = generate(history)
        turns.append(turn)
        if not turn["stopped"]:
            return turns
        try:
            calls = parse(turn["text"])
        except ValueError:
            return turns
        if not same(calls, step["calls"]) or not step["returns"]:
            return turns
        add_receipt(history, calls, step["returns"])
    if case["answers"]:
        turns.append(generate(history))
    return turns
```

拿 [test.jsonl](../data/test.jsonl) 里的 `sent` 题走一遍：第一轮模型查出运营部周航，程序核对无误后回填 `guest0@example.org`；第二轮必须用这个地址调用 `send_email`，收到 `sent` 回执后，再进最后一轮让助手总结。其中 `turns` 只收集模型的新输出，`history` 则持续累积用户请求、历史调用和模拟回执。

对比单轮并行题 `parallel`：它的预设 `returns` 为空，意味着只需验证那一轮是否齐备地发出了三个调用，不需要继续模拟天气或汇率结果。任何一轮只要未正常停止、格式解析失败或调用与标准步骤不符，`run()` 都会立刻中止，把已收集的轨迹交给第 8 章的 `grade()` 归因。

<a id="evaluate-add-receipt"></a>

### `add_receipt()`　把预设结果接在调用后面

[src/evaluate.py · 12–28 行](../src/evaluate.py#L12-L28)

```python
def add_receipt(history, calls, returns):
    if len(calls) != 1 or len(returns) != 1:
        raise ValueError("本课只模拟串行回执")
    history.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": calls[0]}],
        }
    )
    history.append(
        {
            "role": "tool",
            "name": calls[0]["name"],
            "content": json.dumps(returns[0], ensure_ascii=False),
        }
    )
```

函数会直接往 `history` 末尾追加两条消息：一条记录助手刚才发出的调用，另一条以 `role="tool"` 回填 JSON 字符串格式的模拟回执。为保持教学代码简洁，这里只模拟单步串行回执，并行题只评估调用本身。

<a id="evaluate-write-records"></a>

### `write_records()`　每行保存一次完整尝试

[src/evaluate.py · 137–157 行](../src/evaluate.py#L137-L157)

```python
def write_records(args, cases, sample_count, path, opts, generate_turn):
    records = []
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / (args.stage + ".jsonl")).open("w", encoding="utf8") as f:
        for case in cases:
            for k in range(sample_count):
                turns = run(case, generate_turn)
                record = {
                    "id": case["id"],
                    "stage": args.stage,
                    "source": str(path),
                    "settings": opts,
                    "sample": k,
                    "gold": case,
                    "turns": turns,
                    "score": grade(case, turns),
                }
                records.append(record)
                print(case["id"], record["score"]["reason"], turns[-1]["text"][:120])
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return records
```

`sample` 从 0 开始编号。基线每题一条，采样每题四条。`gold` 保存完整的题目快照，不能把这里的预期调用当作模型输出。真实输入来自用户的 `prompt`，模型调用匹配且有预设回执时，`run()` 才会把对应的 `returns` 加入历史。终端只显示末轮的前 120 个字符，完整回复在 JSONL 的 `turns` 里。脚本以写入模式打开文件，重跑同一阶段会覆盖原文件。

<a id="replay"></a>

## 3.4 用三条输出回放一次，不启动模型

打开 [SFT 输出的第 7 行](../records/sft.jsonl#L7)，查找 `"turns"`。把三段助手回复和题目中的两条模拟回执交替排列，就能还原每轮输入。

| 这一轮开始时 | 历史消息数 | 助手写出 |
| --- | ---: | --- |
| 用户说明任务 | 1 | 查询周航 |
| 加入查询和回执 | 3 | 用返回的邮箱请求发信 |
| 加入发信请求和回执 | 5 | “邮件已发送。” |

对照 [原模型记录](../records/base.jsonl#L7)。原模型跳过查询，第一轮就停了。`gold` 里仍有预设邮箱，模型却没有收到这条回执。

<details>
<summary>可选实验 · 用现成记录驱动回放函数</summary>

按[第 1 章](01-setup.md#shell)设置变量。下面的程序会依次打印 1、3、5 条历史消息的角色。把 `sft.jsonl` 换成 `base.jsonl` 就能复现第一轮中止。

```powershell
@'
import sys
sys.path.insert(0, "src")
from common import read, loads
from evaluate import run
from pathlib import Path
case = next(c for c in read("test") if c["id"] == "sent")
rows = map(loads, Path("records/sft.jsonl").read_text(encoding="utf8").splitlines())
turns = iter(next(r for r in rows if r["id"] == "sent")["turns"])
def replay(history):
    print([m["role"] for m in history])
    return next(turns)
print(run(case, replay)[-1])
'@ | & $py -
```

</details>

只装了评分依赖，可以直接去[第 8 章核对回执](08-score.md)。准备训练就继续看[第 4 章的标签](04-mask.md)。

---

[上一章](02-data.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](04-mask.md)
