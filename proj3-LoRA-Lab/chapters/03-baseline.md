# 第 3 章　跑原模型，读懂一次工具调用

[上一章](02-data.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](04-mask.md)

动权重之前，先给十道题留一份微调前的基线回答。后面的 SFT 和 DPO 阶段都要拿这份记录做对照，别把第一次生成的 `base.jsonl` 覆盖掉。

## 3.1 跑一次原模型

如果本地已经下好权重，把 `$model` 指向包含 `config.json`、分词器和权重的目录；首次直接填仓库名则会自动联网下载。

```powershell
& $py src/evaluate.py base --model $model --out $run
$rows = Get-Content "$run/base.jsonl" -Encoding UTF8 | ConvertFrom-Json
$rows.Count
$case = $rows | Where-Object { $_.id -eq "ask" }
$case.gold.prompt
$case.turns[0].text
$case.score.reason
```

没有 GPU 时跳过第一条，把第二条里的 `"$run/base.jsonl"` 换成 `"records/base.jsonl"`。记录共有 10 条。看其中的 `ask` 题：用户只给了王磊的姓名、主题和正文，既没给邮箱也没给部门；随附基线直接编了一个 `王磊@example.com` 发起调用，因此被判成 `unexpected_call`。

![工具调用循环](../figures/01-loop.svg)

接下来沿着 [evaluate.py](../src/evaluate.py) 的实际执行路径拆解：先看外层如何按阶段选模型，再看多轮对话循环怎样推进。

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

`compare` 分支在导入任何 GPU 库之前就提前返回，因此离线重算评分完全不依赖 PyTorch 或 Transformers。其他模式固定随机种子 42 后，用 `functools.partial` 把模型、分词器和生成参数预先绑定，只暴露一个接收 `history` 的回调 `generate_turn`——这样后面的 `run()` 既能驱动真实模型，也能像 3.4 节那样接入几行代码的离线回放函数。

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

外层循环遍历题目，内层按采样次数循环，`sample` 从 0 开始编号——基线评测每题只写一条，采样模式每题写四条。写入的 `gold` 字段只用于回放与版本核对，不会拼进模型提示。有两点需要留意：终端只截取最后一轮的前 120 个字符，判断标签是否完整闭合要直接翻 JSONL；文件以 `open("w")` 打开，重跑同一阶段会直接覆盖旧结果。

<a id="replay"></a>

## 3.4 用三条输出回放一次，不启动模型

借助 `evaluate.py` 的延迟导入设计，下面这段脚本无需 PyTorch 和模型权重就能回放一遍多轮执行循环：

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

每次调用 `replay`，程序都从 `records/sft.jsonl` 里取出一轮回答。屏幕上会依次出现 1、3、5 条历史消息。每发起一次正确的调用，就多一条助手请求和一条工具回执。把文件换成 `base.jsonl`，原模型第一轮直接请求发信，回放就停了。

只装了评分依赖，可以直接去[第 8 章核对回执](08-score.md)。准备训练就继续看[第 4 章的标签](04-mask.md)。

---

[上一章](02-data.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](04-mask.md)
