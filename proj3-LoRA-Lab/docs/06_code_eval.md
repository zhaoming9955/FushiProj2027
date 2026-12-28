# 评测代码函数详解

本文按数据流顺序逐个拆解 `bashlab/` 全部模块以及 4 个入口脚本。较长函数均按执行阶段切分为短代码块，并解释每段涉及的 Python 语法、张量操作和系统调用，帮助基础薄弱的读者跟上整条链路。

评测时数据从题库出发，依次经过推理、协议检查、跨进程沙箱执行，最终汇总成报告 JSON：

```text
JSONL 题库 --read_cases--> case 字典 --Qwen.generate_batch--> reply 文本
                                                                 |
                                                       scoring.parse_reply
                                                                 | (合法 call)
report JSON <--scoring.summarize-- verdict <--Sandbox.grade (JSON管道)--> worker.py (bwrap)
```

---

## 一、`bashlab/dataset.py`

### `load_jsonl`

```python
def load_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON 格式错误") from exc
```

- `yield` 把函数变成一个生成器：调用方每遍历一次，它才读一行并解析成 Python 字典，不用一次性把整份大文件全塞进内存。
- `if not line.strip(): continue` 跳过空白行。
- 如果某行 JSON 少了括号或引号，`except` 捕获原始错误，再通过 `raise ValueError(...) from exc` 补上具体的文件名和行号，排查格式错误时能直接定位到哪一行。

### `read_cases`（分 3 段）

**第 1 段：`smoke` 题库动态补齐双环境**

```python
def read_cases(suite="smoke"):
    if suite == "smoke":
        cases = list(load_jsonl(SMOKE / "cases.jsonl"))
        for case in cases:
            case["variants"] = [
                {"files": files, "expected": expected}
                for files, expected in variants(case["id"])
            ]
```

25 道快速题的 `cases.jsonl` 文件里只写了题号、类别、题面和参考命令，没有写死两套测试文件内容。这段代码逐题调用 `smoke.variants(case["id"])` 现场算出两组 `(文件字典, 期望输出)`，打包成统一的 `variants` 列表挂到每道题的字典上。

**第 2 段：读取正式集或单专题分片**

```python
    elif suite == "full" or suite in SHARDS:
        shard_names = list(SHARDS) if suite == "full" else [suite]
        cases = []
        for name in shard_names:
            batch = list(load_jsonl(FULL / f"{name}.jsonl"))
            if len(batch) != SHARDS[name]:
                raise ValueError(f"{name} 应有 {SHARDS[name]} 题，实际 {len(batch)} 题")
            cases.extend(batch)
    else:
        raise ValueError(f"未知题库 {suite}")
```

`SHARDS` 定义了 4 个专题的标准题数：`reading(160)`、`fields(160)`、`ordering(120)`、`workspace(60)`。选 `"full"` 时按顺序把 4 个文件全部读进来拼成 500 题；选单个专题名时只读对应文件。如果文件被误删几行，题数检查会立刻报错拦截。

**第 3 段：完整性断言**

```python
    if not cases:
        raise ValueError("题库为空")
    for key in ("id", "prompt"):
        if len({c[key].strip() for c in cases}) != len(cases):
            raise ValueError(f"题库中存在重复的 {key}")
    for case in cases:
        if len(case["variants"]) != 2:
            raise ValueError(f"{case['id']} 应有 2 组测试环境")
    return cases
```

这里用集合推导式 `{c[key].strip() for c in cases}` 去重：如果去重后的个数小于总题数，说明题库里混进了重复的题号或重复的题面。同时确认每道题都配齐了 2 组测试环境。注意 `variants` 之后只给评分器和沙箱用，绝不会放进发给模型的提示词。

---

## 二、`bashlab/smoke.py`

### `expected_lines`

```python
def expected_lines(case_id, lines):
    match case_id:
        case "bash-01": return lines
        case "bash-02": return lines[:3]
        case "bash-03": return lines[-2:]
        case "bash-04": return [s for s in lines if "ERROR" in s]
        ...
        case "bash-22": return ["ready" if any("OPEN" in s for s in lines) else "closed"]
        case _: raise KeyError(case_id)
```

Python 3.10 引入的 `match / case` 语句按题号分支，用纯 Python 逻辑算出 17 道文本快速题的标准输出行（例如 `bash-02` 取前 3 行 `lines[:3]`，`bash-04` 筛出含 `"ERROR"` 的行）。不借用 Bash 参考命令来算标准答案，可以防止“参考命令写错、标准答案跟着错”的同源失误。

### `variants`（分 3 段）

**第 1 段：Git 题、目录查找题**

```python
def variants(case_id):
    if case_id in {"bash-23", "bash-24", "bash-25"}:
        result = []
        for filename, title in [("red.txt", "Add red"), ("blue.txt", "Add blue")]:
            outputs = {"bash-23": f" M {filename}", "bash-24": title, "bash-25": filename}
            result.append(({filename: "original\n"}, outputs[case_id] + "\n"))
        return result

    if case_id in {"bash-13", "bash-14"}:
        dirs = [
            {"red.txt": "a\n", "blue.log": "b\n", "a.txt": "c\n"},
            {"old.txt.bak": "d\n", "tea.txt": "e\n", "z.TXT": "f\n", "ash.txt": "g\n"},
        ]
        if case_id == "bash-13":
            return [(files, "".join(f"{name}\n" for name in sorted(files))) for files in dirs]
        dirs[0]["nested/note.txt"] = "h\n"
        dirs[1]["nested/doc.txt"] = "i\n"
        return [
            (files, "".join(f"./{name}\n" for name in sorted(files) if name.endswith(".txt")))
            for files in dirs
        ]
```

看设计巧思：在查找 `.txt` 文件的 `bash-14` 第二组里，特意放入 `old.txt.bak`（`.txt` 不在末尾）和 `z.TXT`（大写后缀），并在子目录 `nested/` 下放文件，用来检验命令是否真正做到了递归查找、精确后缀匹配和区分大小写。

**第 2 段：路径拆分题、工作目录名题**

```python
    if case_id in {"bash-19", "bash-20"}:
        path = PurePosixPath("logs/server.log")
        answer = path.name if case_id == "bash-19" else str(path.parent)
        return [({}, answer + "\n"), ({"other.log": "idle\n"}, answer + "\n")]

    if case_id == "bash-21":
        return [({}, "classroom-a\n"), ({}, "classroom-b\n")]
```

用 `PurePosixPath` 按 Linux 斜杠规则拆出文件名 `server.log` 或目录名 `logs`（即使本机是 Windows 也不会变成反斜杠 `\`）。`bash-21` 考察打印当前目录名，沙箱里两组临时目录恰好命名为 `classroom-a` 和 `classroom-b`。

**第 3 段：常规 17 道文本题**

```python
    filename, *contents = TEXT_INPUTS[case_id]
    return [
        ({filename: content}, "".join(line + "\n" for line in expected_lines(case_id, content.splitlines())))
        for content in contents
    ]
```

`filename, *contents` 是 Python 的星号解包，把三元组拆成文件名和包含两份文本的列表 `contents`。对每份文本按行切分，交给 `expected_lines` 算出答案行，再每行补回换行符 `\n` 拼成最终期望输出字符串。

---

## 三、`bashlab/model.py`

### `read_tools` / `Qwen.__init__` / `Qwen.generate`

```python
def read_tools():
    return json.loads((SMOKE / "tools.json").read_text(encoding="utf-8"))

class Qwen:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(model_dir).resolve(strict=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True)
            .to(self.device)
            .eval()
        )

    def generate(self, prompt, tools, thinking=False, max_new_tokens=256):
        return next(self.generate_batch([prompt], tools, thinking, max_new_tokens))
```

- **延迟导入**：把 `import torch` 和 `from transformers import ...` 写在 `__init__` 里面而不是文件顶部。这样运行 `verify_benchmark.py` 或无 GPU 单测时，即使导入了本文件的 `ROOT` 或 `read_tools`，也不会花几秒去加载庞大的 PyTorch。
- **`resolve(strict=True)`**：把相对路径转成绝对路径，如果 `model_dir` 目录不存在就立刻报错，不等到后面模型加载时才报模糊异常。
- **`.eval()`**：把模型切换到评估模式，关闭 Dropout，确保推理结果确定。
- **`next(...)`**：`generate_batch` 是一个生成器（用了 `yield`），单题调用时把单条 `prompt` 放进单元素列表 `[prompt]`，用 `next()` 取出第一条也是唯一一条结果。

### `Qwen.generate_batch`（分 4 段）

**第 1 段：左填充构造批输入**

```python
    def generate_batch(self, prompts, tools, thinking=False, max_new_tokens=256):
        import torch

        tok = self.tokenizer
        tok.padding_side = "left"

        conversations = [
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
            for p in prompts
        ]
        inputs = tok.apply_chat_template(
            conversations,
            tools=tools,
            enable_thinking=thinking,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
```

训练时我们用的是**右填充**，为什么批量生成（推理）时必须改成**左填充**（`tok.padding_side = "left"`）？

因为语言模型是紧挨着输入矩阵的**最右一列**继续往后吐新词的。如果短样本在右边补了一串 pad，模型生成的第一个新词就会接在 pad 后面，中间隔着一堆废符号，输出立刻乱掉。改成左填充后，所有样本的有效结尾都对齐到了同一列 `prompt_width`：

```text
inputs["input_ids"] (shape 2 x 5，P 代表填充符 pad_token_id):
  样本 0 (实长 3): [ P,  P, p1, p2, p3]   attention_mask: [0, 0, 1, 1, 1]
  样本 1 (实长 5): [q1, q2, q3, q4, q5]   attention_mask: [1, 1, 1, 1, 1]
                                      ^
                                 prompt_width = 5
```

左边的 `attention_mask = 0` 会让自注意力机制忽略左侧的 `P`，同时让有效 token 获得连续的位置编号。`apply_chat_template` 的参数与训练代码 `encode_jsonl` 完全一致，保证前后分布不错位。

**第 2 段：贪心解码并截取新生成片段**

```python
        prompt_width = inputs["input_ids"].shape[1]
        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()

        start = perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )[:, prompt_width:].tolist()
        mean_seconds = round((perf_counter() - start) / len(prompts), 6)
```

- `inputs["attention_mask"].sum(dim=1)` 按行把 1 加起来，算出每条样本真实的输入 token 数（上例为 `[3, 5]`），不算进左侧 pad。
- `do_sample=False`（同时把采样参数 `temperature`/`top_p`/`top_k` 全置 `None`）启用确定性贪心解码：每一步直接选概率最大的词 $x_t = \arg\max_{v \in V} P_\theta(v \mid x_{<t})$。只要权重和输入不变，跑一百次输出都完全相同，适合做微调前后的严格对照。
- `model.generate` 返回的张量包含“原输入 + 新生成”两段，切片 `[:, prompt_width:]` 只切出新生成的部分。看上面的 2 样本例子（`E` 代表结束符 `<|im_end|>`）：

```text
model.generate(...) 完整输出 (shape 2 x 9):
  样本 0: [ P,  P, p1, p2, p3 | g1, g2,  E,  P]   <- 第 3 步已出 E，第 4 步被迫陪跑
  样本 1: [q1, q2, q3, q4, q5 | h1, h2, h3,  E]   <- 批内最长 L_max = 4

[:, prompt_width:] 切片后:
  样本 0: [g1, g2,  E,  P]
  样本 1: [h1, h2, h3,  E]
```

- 因为 GPU 是把一整批 24 题同时算完的，无法单测每题各自耗时，所以把整批总耗时除以批内题数得到均摊耗时 `mean_seconds`。

**第 3 段：按首个结束符截断陪跑 token**

```python
        eos = self.model.generation_config.eos_token_id
        stop_ids = eos if isinstance(eos, list) else [eos]

        for token_ids, in_len in zip(generated, input_lengths, strict=True):
            stop_pos = next((i for i, tid in enumerate(token_ids) if tid in stop_ids), None)
            if stop_pos is not None:
                token_ids = token_ids[: stop_pos + 1]
```

- 有些模型的停止符是一个整数，有些是一个列表（Qwen3 有多个结束符号），先统一包成列表 `stop_ids`。
- `zip(..., strict=True)` 要求两个列表长度必须严格相等，不等直接报错防 bug。
- `next((...), None)` 找该样本中**第一次**出现结束符的下标 `stop_pos`：
  - 样本 0 的 `[g1, g2, E, P]` 查到 `stop_pos = 2`，切片 `[:3]` 去掉后面陪跑出来的 `P`，得到真实有效长度 `3`；
  - 如果整段跑满 256 个新 token 都没出现结束符，`stop_pos` 就是 `None`，说明输出被强行截断了。

**第 4 段：解码文本并产出单题字典**

```python
            yield {
                "raw": tok.decode(token_ids, skip_special_tokens=False),
                "reply": tok.decode(token_ids, skip_special_tokens=True),
                "input_tokens": in_len,
                "output_tokens": len(token_ids),
                "seconds": mean_seconds,
                "truncated": stop_pos is None,
            }
```

保存两份解码文本：`raw` 保留 `<|im_end|>` 等特殊符号供排错，`reply` 去掉特殊符号供协议解析器检查；`truncated` 为 `True` 表示模型撞到了长度上限没说完。

---

## 四、`bashlab/scoring.py`

### `make_validators` / `unique_keys`

```python
def make_validators(tools):
    validators = {}
    for tool in tools:
        fn = tool["function"]
        Draft202012Validator.check_schema(fn["parameters"])
        validators[fn["name"]] = Draft202012Validator(fn["parameters"])
    return validators

def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 中存在重复键")
    return obj
```

- `make_validators` 先用 `check_schema` 验证工具定义文件 `tools.json` 本身没写错，再把每个工具的参数规则编译成一个 `Draft202012Validator` 对象存进字典，后面验证几百题时不用重复编译。
- `unique_keys` 是传给 `json.loads` 的安全钩子。Python 默认解析 `{"name": "a", "name": "b"}` 时不会报错，而是静默让后一个 `"b"` 覆盖 `"a"`；`object_pairs_hook` 会在构造字典前把原始键值对列表 `pairs` 交给 `unique_keys`，一旦转成 `dict` 后长度变短了，说明有重复键，立刻抛错拒收。

### `parse_reply`（分 3 段）

**第 1 段：思考模式剥离**

```python
def parse_reply(reply, thinking=False):
    if thinking:
        _, found_end, reply = reply.partition("</think>")
        if not found_end:
            return "invalid", None
```

`str.partition(sep)` 会把字符串从第一次出现分隔符的地方切成三段 `(前文, 分隔符, 后文)`。如果开启了思考模式（`thinking=True`），但模型光顾着思考没写出闭合标签 `</think>`，`found_end` 为空串，直接判 `"invalid"`。关闭思考模式时跳过这段。

**第 2 段：正则整串匹配单个 `<tool_call>`**

```python
    text = reply.strip()
    match = TOOL_CALL_RE.fullmatch(text)
    if not match:
        if not text or "tool_call" in text or text.startswith(("{", "[", "~~~", "```")):
            return "invalid", None
        return "no_call", None
```

注意用的是 **`fullmatch`** 而不是 `search`：`fullmatch` 要求整个 `text` 从头到尾刚好是一个 `<tool_call>...</tool_call>`。如果模型在标签外面写了“好的，命令如下：”或者一口气吐了两个 `<tool_call>`，都会匹配失败。

匹配失败后再细分成两种原因：
- 如果文本为空、残留了半截 `tool_call` 字样，或者以 `{`、`[`、Markdown 代码块开头，说明模型想调工具但格式写坏了，返回 `"invalid"`；
- 否则认为模型是用普通自然语言回复的，返回 `"no_call"`。

**第 3 段：解析 JSON 并校验结构**

```python
    try:
        call = json.loads(match[1], object_pairs_hook=unique_keys)
    except ValueError:
        return "invalid", None

    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return "invalid", None
    if not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
        return "invalid", None
    return "call", call
```

`match[1]` 取出标签中间的文本，用 `unique_keys` 解析成 JSON。接着检查三件事：最外层是字典、键集合不多不少恰好等于 `{"name", "arguments"}`、`name` 是字符串且 `arguments` 是字典。全部通过才返回 `("call", call)`。

### `score`

```python
def score(case, result, validators, sandbox, thinking=False):
    action, call = parse_reply(result["reply"], thinking)
    if result["truncated"]:
        verdict = {"reason": "truncated"}
    elif action != "call":
        verdict = {"reason": "missed_call" if action == "no_call" else "invalid_format"}
    elif call["name"] != "bash":
        verdict = {"reason": "wrong_tool"}
    elif not validators["bash"].is_valid(call["arguments"]):
        verdict = {"reason": "invalid_arguments"}
    else:
        verdict = sandbox.grade(case, call["arguments"]["command"])

    return {"action": action, "parsed": call, **verdict, "passed": verdict["reason"] == "ok"}
```

这是一个典型的“短路漏斗”：按截断 → 协议格式 → 工具名 → 参数 Schema 逐关排查，前面任一关失败就立刻停下记账，**不把脏命令送进沙箱**。只有全部 4 关都通过，才进入 `else` 分支调用 `sandbox.grade` 执行真实 Bash 命令。最后用字典解包 `**verdict` 合并所有字段，并打上布尔值 `passed`。

### `summarize`（分 2 段）

**第 1 段：分类计数、总量累加**

```python
def summarize(rows):
    by_category = {}
    for row in rows:
        group = by_category.setdefault(row["category"], {"total": 0, "passed": 0})
        group["total"] += 1
        group["passed"] += int(row["passed"])

    passed = sum(row["passed"] for row in rows)
    seconds = sum(row["seconds"] for row in rows)
    tokens = sum(row["output_tokens"] for row in rows)
```

`dict.setdefault(key, default)` 在键第一次出现时自动初始化 `{"total": 0, "passed": 0}` 并返回该字典引用，省去写 `if key not in ...`。`int(True) == 1`、`int(False) == 0`，方便直接累加各细分类别的通过题数。

**第 2 段：输出汇总指标**

```python
    return {
        "total": len(rows),
        "passed": passed,
        "task_accuracy": passed / len(rows),
        "by_category": by_category,
        "valid_calls": sum("runs" in row for row in rows),
        "reasons": dict(Counter(row["reason"] for row in rows)),
        "mean_generation_seconds": round(seconds / len(rows), 3),
        "output_tokens_per_second": round(tokens / seconds, 2) if seconds else None,
    }
```

- `valid_calls` 利用了一个简单判断：只有真正进入 `sandbox.grade` 执行过的题目字典里才会有 `"runs"` 键，数一下有多少条包含 `"runs"` 就是有效调用总数。
- `Counter` 是标准库计数器，自动统计每种 `reason` 出现次数。
- 数学对应：`task_accuracy` = $\frac{1}{N}\sum_i \mathbb{I}(\text{passed}_i)$，`output_tokens_per_second` = $\frac{\sum_i L_i}{\sum_i t_i}$（静态 batch 下受利用率 $\bar{L}/\bar{L}_{\max}$ 影响，见 [04_results.md](04_results.md) 第 4 节）。

---

## 五、`bashlab/runner.py`

如果每评一道题就重新启动一次 `wsl.exe` 和 `python3`，500 题光启动进程就要耗掉好几分钟。`runner.py` 的做法是：**只启动一个常驻后台子进程 `worker.py`**，主进程通过标准输入（`stdin`）和标准输出（`stdout`）管道不断发题、收结果。

### `Sandbox`

```python
class Sandbox:
    def __init__(self, process):
        self.process = process
        self.info = self.receive()

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("沙箱工作进程未启动或已退出，请检查 bwrap 与环境配置")
        return json.loads(line)

    def grade(self, case, command):
        self.process.stdin.write(json.dumps([case, command]) + "\n")
        self.process.stdin.flush()
        return self.receive()
```

通信协议叫 JSON-Lines（一问一答各占一行）：
1. 创建 `Sandbox` 对象时，立刻调用 `self.receive()` 等工作进程发来第一行握手 JSON（内含内核版本和 `bwrap` 版本）。如果工作进程探针失败崩溃了，管道关闭，`readline()` 会立刻返回空字符串 `""`，触发 `RuntimeError` 停掉评测。
2. 评测每道题时，`grade` 把 `[case, command]` 转成单行 JSON 加换行符写进子进程的 `stdin`，必须紧跟 `flush()` 强制把缓冲区推出去（否则数据滞留在缓冲区里，两端会互相死等），再调 `self.receive()` 等子进程吐回一行判分 JSON。

### `open_sandbox`（分 2 段）

**第 1 段：按平台拼装启动命令**

```python
@contextmanager
def open_sandbox():
    if os.name == "nt":
        distro = os.environ.get("BASHLAB_DISTRO", DEFAULT_DISTRO)
        cmd = [
            "wsl.exe", "-d", distro, "-u", "nobody",
            "--exec", "/usr/bin/python3", "-I", "-B", "bashlab/worker.py",
        ]
    else:
        cmd = [sys.executable, "-I", "-B", "bashlab/worker.py"]
```

- `os.name == "nt"` 是 Python 判断当前是不是 Windows 的标准写法。在 Windows 下调用 `wsl.exe` 切到 Linux 非特权用户 `nobody` 启动工作进程；在原生 Linux 服务器上直接用当前 Python 解释器 `sys.executable` 启动。
- 传给 Python 的两个安全标志：`-I`（隔离模式）忽略外部 `PYTHONPATH` 等环境变量，`-B` 禁止生成 `__pycache__/*.pyc`（`nobody` 对宿主机目录是只读的，不该尝试写文件）。

**第 2 段：拉起常驻进程并确保退出清理**

```python
    with subprocess.Popen(
        cmd, cwd=PROJECT_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as process:
        try:
            yield Sandbox(process)
        finally:
            process.stdin.close()
```

`@contextmanager` 配合 `yield` 让 `open_sandbox()` 可以用 `with open_sandbox() as sandbox:` 的写法调用。不管中间评测正常结束还是中途报错，`finally` 都会把 `process.stdin` 关掉；远端 `worker.py` 的 `for line in sys.stdin:` 读到文件结尾后就会自动退出，不会在系统里留下僵尸进程。

---

## 六、`bashlab/worker.py`

这个文件运行在 Linux 端，每收到一道题的命令，就现建临时目录、现搭一次性 Bubblewrap + seccomp 沙箱跑完即毁。

### `prepare_directory`

```python
def prepare_directory(directory, files):
    directory.mkdir()
    for name, body in files.items():
        match = SAFE_FILENAME_RE.fullmatch(name)
        if not match or WINDOWS_RESERVED_RE.fullmatch(match[1]):
            raise ValueError(f"非法练习文件名 {name!r}")
        if not isinstance(body, str) or len(body) > MAX_FILE_BYTES:
            raise ValueError(f"练习文件内容异常 {name}")

        path = directory / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(body.encode("utf-8"))
```

把题目字典里的虚拟文件真正落到 `/tmp` 下新建的临时目录里。写入前先用正则检查文件名只允许常规小写字母、数字和单层 `nested/` 目录（防止出现 `../../etc/passwd` 路径穿越），检查体积不超过 8 KiB，最后用 `write_bytes` 直接按 UTF-8 LF 字节写入（防止某些环境下文本模式自动改写换行符）。

### `socket_filter`

```python
def socket_filter(stream):
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(SCMP_ACT_ALLOW))
    if not ctx:
        raise RuntimeError("seccomp_init failed")

    try:
        deny = SCMP_ACT_ERRNO_BASE | errno.EPERM
        for name in BLOCKED_SYSCALLS:
            num = lib.seccomp_syscall_resolve_name(name)
            if num < 0 or lib.seccomp_rule_add(ctx, deny, num, 0):
                raise RuntimeError(f"seccomp rule failed: {name!r}")
        if lib.seccomp_export_bpf(ctx, stream.fileno()):
            raise RuntimeError("seccomp_export_bpf failed")
    finally:
        lib.seccomp_release(ctx)
```

Python 标准库没有内置 seccomp 接口，这里用 `ctypes.CDLL` 直接调用 Linux 系统自带的 C 动态库 `libseccomp.so.2`：
1. `seccomp_init(SCMP_ACT_ALLOW)` 创建一个默认放行的规则上下文（`restype = ctypes.c_void_p` 告诉 ctypes 返回值是 64 位指针，避免被截断成 32 位整数导致段错误）。
2. 循环遍历 `("socket", "connect", "io_uring_setup")`，先查出每个系统调用在当前 CPU 架构下的编号 `num`，再添加拦截规则：一旦沙箱内进程调用它们，内核直接返回 `EPERM`（拒绝访问）。
3. `seccomp_export_bpf` 把规则编译成内核能直接读懂的 BPF 字节码，写进临时文件 `stream`。
4. `finally` 中必须调用 `seccomp_release(ctx)` 释放 C 侧申请的堆内存，避免长时间跑 500 题造成内存泄漏。

### `build_sandbox_args`（分 4 段）

`build_sandbox_args` 不执行命令，只负责把“限制资源的 `prlimit` + 隔离环境的 `bwrap` + 执行脚本的 `bash`”按套娃顺序拼成一个命令行参数列表。

**第 1 段：`prlimit` 资源上限**

```python
def build_sandbox_args(directory, rules_fd, command):
    sandbox_cwd = "/" + directory.name
    args = [
        PRLIMIT, f"--cpu={CPU_LIMIT_SECONDS}", f"--as={MEMORY_LIMIT_BYTES}",
        f"--fsize={MAX_FILE_SIZE_BYTES}", f"--nofile={MAX_OPEN_FILES}", "--core=0",
    ]
    if os.getuid() == 65534:
        args.append(f"--nproc={MAX_PROCESSES}")
```

最外层套上 Linux 工具 `prlimit`，为子进程锁死资源上限：CPU 最多跑 3 秒、虚拟内存上限 512 MiB、单文件上限 128 KiB、最多同时打开 128 个文件、不生成 core 文件。

为什么 `--nproc=64`（进程/线程总数上限）要加 `if os.getuid() == 65534`？因为 Linux 的 `RLIMIT_NPROC` 是按**整个机器同一个用户 UID** 统计的。在 WSL 的 `nobody`（UID 65534）下没有其他程序，64 绰绰有余；但在多任务原生 Linux 服务器上，当前普通用户可能已经开了 200 个后台线程，此时如果硬设 `--nproc=64`，连 `bwrap` 自己都创建不出子进程，会直接报错。

**第 2 段：命名空间、能力剥离、seccomp**

```python
    args.extend(["--", BWRAP, "--unshare-all", "--unshare-user"])
    if "--disable-userns" in BWRAP_HELP:
        args.append("--disable-userns")
    args.extend(["--new-session", "--die-with-parent", "--cap-drop", "ALL", "--seccomp", str(rules_fd)])
    if "--clearenv" in BWRAP_HELP:
        args.append("--clearenv")
```

- `--` 告诉 `prlimit` 选项到此结束，后面是实际要运行的 `bwrap`。
- `--unshare-all --unshare-user` 把网络、进程树、挂载点、用户命名空间全部隔离；`--cap-drop ALL` 剥光全部 Linux 特权能力；`--die-with-parent` 确保父进程退出时沙箱子进程立刻跟着销毁；`--seccomp <rules_fd>` 加载刚才导出的禁网 BPF 规则。
- 不同版本 Ubuntu 自带的 `bwrap` 版本不同（Ubuntu 20.04 是 `0.4.0`，Ubuntu 24.04 是 `0.9.0`），通过检查启动时缓存的 `BWRAP_HELP` 动态决定是否传新版本才支持的 `--disable-userns` 和 `--clearenv`。

**第 3 段：只读挂载系统命令库、题目目录**

```python
    args.extend([
        "--ro-bind", "/usr/bin", "/usr/bin",
        "--ro-bind", "/usr/lib", "/usr/lib",
        "--ro-bind", "/usr/lib64", "/usr/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", AWK_TARGET, "/etc/alternatives/awk",
        "--dev", "/dev",
    ])
    if "--size" in BWRAP_HELP:
        args.extend(["--size", str(TMPFS_SIZE_BYTES)])
    args.extend([
        "--tmpfs", "/tmp",
        "--ro-bind", str(directory), sandbox_cwd,
        "--chdir", sandbox_cwd,
        "--remount-ro", "/",
    ])
```

`--ro-bind A B` 把宿主机目录 `A` 以**只读**方式挂到沙箱内的 `B`。这里只放进了运行基本命令必需的 `/usr/bin`、`/usr/lib`、`/usr/lib64` 和当前题目的目录（挂载成 `/classroom-a` 或 `/classroom-b`），并切换工作目录 `--chdir` 进去；宿主的 `/home`、`/mnt`、`/root` 根本没挂，沙箱内完全看不到。`AWK_TARGET` 自动读取宿主机 `/etc/alternatives/awk` 的真实目标（兼容 `gawk` 或 `mawk`）。`--tmpfs /tmp` 给一块独立临时内存盘，`--remount-ro /` 把根目录也锁成只读。

**第 4 段：固定环境变量、执行 Bash**

```python
    for key, value in ENV.items():
        args.extend(["--setenv", key, value])
    args.extend(["--", "/bin/bash", "--noprofile", "--norc", "-o", "pipefail", "-c", command])
    return args
```

显式注入干净的环境变量（固定 `LC_ALL=C` 保证 `sort` 顺序一致、`GIT_PAGER=cat` 禁止 Git 启动交互式分页器），最后启动不读任何用户配置文件（`--noprofile --norc`）且开启管道报错传播（`-o pipefail`）的 Bash，把模型的 `command` 原封不动作为 `-c` 的单个参数执行（不拼接字符串，避免额外注入风险）。

### `launch`（分 2 段）

**第 1 段：导出 BPF 并透传描述符运行子进程**

```python
def launch(directory, command):
    with (
        tempfile.TemporaryFile() as rules,
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
    ):
        socket_filter(rules)
        rules.seek(0)
        args = build_sandbox_args(directory, rules.fileno(), command)

        proc = subprocess.run(
            args, cwd="/", env=ENV, stdin=subprocess.DEVNULL,
            stdout=stdout_file, stderr=stderr_file,
            pass_fds=(rules.fileno(),), timeout=WALL_TIMEOUT_SECONDS, check=False,
        )
```

这里有两个新手容易忽略的系统编程细节：
1. **`rules.seek(0)`**：`socket_filter(rules)` 写完 BPF 字节码后，文件读写指针停在文件末尾；必须先 `seek(0)` 拨回开头，后面的 `bwrap` 才能从第 0 字节读到完整规则。
2. **`pass_fds=(rules.fileno(),)`**：Python 默认会关闭所有子进程不需要的文件描述符（防句柄泄露），这里必须把 `rules` 的描述符编号列入白名单传给 `bwrap`。用临时文件而不是内存管道收集 `stdout`/`stderr`，也能防止子进程疯狂输出时撑爆管道导致死锁。

**第 2 段：读取输出、拦截基础设施报错**

```python
        stdout_file.seek(0)
        stderr_file.seek(0)
        err = stderr_file.read().decode(errors="replace")
        if err.startswith(("bwrap:", "prlimit:")):
            raise RuntimeError(err)

        out = stdout_file.read().decode(errors="replace").replace("\r\n", "\n")
        return proc.returncode, out, err
```

把 `stdout_file`、`stderr_file` 指针拨回开头读取内容（`errors="replace"` 保证模型输出乱码字节时不会导致解码崩溃）。如果错误信息是 `bwrap:` 或 `prlimit:` 打头，说明沙箱本身启动失败而不是模型命令写错，必须直接抛 `RuntimeError` 中断整轮评测。

### `probe`

```python
def probe():
    global BWRAP_HELP
    if os.getuid() == 0:
        raise RuntimeError("请以非 root 普通用户运行沙箱工作进程")

    BWRAP_HELP = subprocess.check_output([BWRAP, "--help"], text=True)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_dir:
        folder = Path(tmp_dir) / "classroom-a"
        prepare_directory(folder, {"sample.txt": "ok\n"})
        code, out, err = launch(folder, ISOLATION_PROBE_SCRIPT)
        if code != 0 or out != "isolated\n" or err:
            raise RuntimeError((code, out, err))
```

工作进程启动后第一件事就是跑 `probe()`：先拒绝 `root`（UID 0），再采集 `bwrap --help` 存进全局变量 `BWRAP_HELP`，接着建一个临时测试目录执行内置的 `ISOLATION_PROBE_SCRIPT`——脚本会亲自尝试去写只读文件（必须触发 `EROFS`）、去查宿主 `/mnt` `/home`（必须不存在）、去建网络 `socket()`（必须触发 `PermissionError`）。全部断言通过才会打印 `"isolated\n"`，否则立刻报错停机。

### `setup_git_scene` / `run_one`（分 3 段）

```python
def setup_git_scene(directory, variant_index, variant):
    title, changes = GIT_SCENES[variant.get("scene", "smoke")][variant_index]
    subprocess.run(
        ["/bin/bash", "-c", GIT_BASE.format(title=title) + changes],
        cwd=directory, env=ENV, check=True, timeout=WALL_TIMEOUT_SECONDS, stdout=subprocess.DEVNULL,
    )
```

只对 Git 题调用：按内置常量脚本执行 `git init`、初始提交、把全部练习文件提交入库，然后只修改其中一部分文件，特意留下未修改的已跟踪文件作为干扰项。脚本全程不碰任何模型输入。

**`run_one` 第 1 段：建临时目录、写文件、建 Git 仓库**

```python
def run_one(case, variant_index, variant, command):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_dir:
        directory = Path(tmp_dir) / ("classroom-a", "classroom-b")[variant_index]
        prepare_directory(directory, variant["files"])

        if case["category"] == "git":
            setup_git_scene(directory, variant_index, variant)
```

`TemporaryDirectory` 是上下文管理器：进入 `with` 在 `/tmp` 下新建随机目录，里面建 `classroom-a`（第 0 组）或 `classroom-b`（第 1 组），离开 `with` 自动把整个临时目录彻底删掉，两组测试彼此完全独立。

**`run_one` 第 2 段：NUL 防护、进沙箱执行**

```python
        if "\x00" in command:
            return {"reason": "execution_error", "stderr": "Bash argv contains NUL"}

        try:
            code, actual, err = launch(directory, command)
        except subprocess.TimeoutExpired:
            return {"reason": "timeout"}
```

Linux 底层 C 字符串以空字节 `\x00` 结尾，如果模型输出里混了 `\x00`，传给 `subprocess` 会直接抛 `ValueError`，这里提前拦截判 `execution_error`。命令超过 6 秒未结束时 `launch` 抛 `TimeoutExpired`，捕获后温和记作 `timeout`。

**`run_one` 第 3 段：判定单组结果**

```python
        expected = variant["expected"]
        grep_miss = code == 1 and "grep" in command
        if err.strip() or (code != 0 and not grep_miss):
            reason = "execution_error"
        elif actual == expected:
            reason = "ok"
        else:
            reason = "wrong_output"

        return {"reason": reason, "stdout": actual, "expected": expected, "stderr": err, "exit_code": code}
```

按 [03_evaluation.md](03_evaluation.md) 第 3 节的规则逐条判定：`stderr` 有报错或非零退出码（除含 `grep` 且退出码为 1 的零匹配外）记 `execution_error`；否则严格比对 `actual == expected` 决定 `ok` 还是 `wrong_output`，并把实际输出和期望输出一并返回方便事后复盘错题。

### `grade` / `main`

```python
def grade(case, command):
    runs = [run_one(case, i, v, command) for i, v in enumerate(case["variants"])]
    reason = next((r["reason"] for r in runs if r["reason"] != "ok"), "ok")
    return {"runs": runs, "reason": reason, "passed": reason == "ok"}

def main():
    probe()
    sandbox_version = subprocess.check_output([BWRAP, "--version"], text=True).strip()
    print(json.dumps({"bash": "/bin/bash", "kernel": platform.release(), "sandbox": sandbox_version}), flush=True)
    for line in sys.stdin:
        case, command = json.loads(line)
        print(json.dumps(grade(case, command)), flush=True)
```

- `grade` 依次跑完两组环境，用 `next(..., "ok")` 找第一组没通过的原因作为整题失败原因；只有两组全是 `"ok"` 时 `passed` 才为 `True`。
- `main` 是工作进程死循环入口：先跑 `probe()` 自检，通过后立即把环境版本 JSON 刷到 `stdout`（对应 `Sandbox.__init__` 里的首次 `receive()`），接着每从 `stdin` 读到一行题目就判分并立刻 `flush=True` 写回结果，直到父进程关闭 `stdin`。

---

## 七、评测入口脚本

### `evaluate.py`：`run_batches`（分 2 段）

**第 1 段：按批生成回复**

```python
def run_batches(cases, model, tools, validators, sandbox, batch_size, thinking, max_new_tokens, partial_path):
    rows = []
    with partial_path.open("w", encoding="utf8") as progress:
        for start in range(0, len(cases), batch_size):
            batch = cases[start : start + batch_size]
            prompts = [c["prompt"] for c in batch]
            results = model.generate_batch(prompts, tools, thinking, max_new_tokens)
```

`range(0, len(cases), batch_size)` 每次步进 24 题，抽出这一批的 24 条题面交给 GPU 并行生成。

**第 2 段：逐题打分并实时落盘 `.partial.jsonl`**

```python
            for case, result in zip(batch, results, strict=True):
                verdict = score(case, result, validators, sandbox, thinking)
                metadata = {k: v for k, v in case.items() if k != "variants"}
                row = {**metadata, **result, **verdict}
                rows.append(row)
                progress.write(json.dumps(row, ensure_ascii=False) + "\n")
                progress.flush()

            print(f"[{len(rows)}/{len(cases)}] {summarize(rows)['reasons']}", flush=True)
    return rows
```

每评完一题就做两件事：去掉体积较大的测试文件字典 `variants`（只保留题号、类别、题面、参考解及判分明细），然后立刻写入同目录的 `.partial.jsonl` 并 `flush()` 刷盘。这样即使评测中途电脑断电或手动中止，已经跑完的题目记录也不会白费。

### `evaluate.py`：`evaluate`（分 3 段）

**第 1 段：参数校验、准备题库、输出路径**

```python
def evaluate(model_dir=MODEL, suite="smoke", *, batch_size=24, thinking=False, max_new_tokens=256, out=None):
    if batch_size < 1:
        raise ValueError("batch_size 必须为正数")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens 必须为正数")

    model_path = Path(model_dir)
    tools = read_tools()
    validators = make_validators(tools)
    cases = read_cases(suite)

    report_path = Path(out) if out is not None else ROOT / "outputs" / f"bash_{suite}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = report_path.with_suffix(".partial.jsonl")
```

参数列表里的 `*` 表示后面的 `batch_size` 等参数必须用关键字方式传入（如 `batch_size=24`），防止调用时位置传串。`with_suffix(".partial.jsonl")` 把报告名 `lora_full.json` 变成旁边的进度文件 `lora_full.partial.jsonl`。

**第 2 段：拉起沙箱、加载模型、执行批评测**

```python
    with open_sandbox() as sandbox:
        print(sandbox.info, flush=True)
        model = Qwen(model_path)
        rows = run_batches(cases, model, tools, validators, sandbox, batch_size, thinking, max_new_tokens, partial_path)
```

刻意把 `open_sandbox()` 放在 `Qwen(model_path)` 之前：如果 WSL 或 `bwrap` 环境没配好，1 秒内探针就会报错提醒，不必等几十秒把 3.4 GB 模型加载进显存后再发现沙箱起不来。

**第 3 段：汇总写入完整报告 JSON**

```python
    report = {
        "suite": suite, **sandbox.info, "batch_size": batch_size,
        "timing": "batch generation time divided by batch size",
        "model": model_path.name, "device": model.device, "dtype": str(model.model.dtype),
        "thinking": thinking, "do_sample": False, "max_new_tokens": max_new_tokens,
        "system": SYSTEM, "tools": tools, "summary": summarize(rows), "samples": rows,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(report_path)
    return report
```

把本次实验的全部上下文（题库、沙箱版本、批大小、模型名、精度、固定提示词、工具定义、汇总统计以及逐题明细）打包写成一份自包含的 JSON 文件，日后回看历史实验时不用再猜当时用的是什么配置。

### `run_experiment.py` / `infer.py` / `verify_benchmark.py`

```python
# run_experiment.py
def main() -> None:
    report = evaluate(
        model_dir=MODEL_DIR, suite=SUITE, batch_size=BATCH_SIZE,
        thinking=THINKING, max_new_tokens=MAX_NEW_TOKENS, out=OUT_FILE,
    )
    print(f"整题通过率 {report['summary']['task_accuracy']:.1%}")
```

```python
# infer.py
if __name__ == "__main__":
    model = Qwen(MODEL_DIR)
    tools = read_tools() if USE_TOOLS else None
    result = model.generate(PROMPT, tools, THINKING, MAX_NEW_TOKENS)
    print(result["reply"])
    print(f"[{model.device} | {result['output_tokens']} tokens | {result['seconds']} s | truncated={result['truncated']}]")
```

```python
# verify_benchmark.py
def verify(shard=SHARD):
    cases = read_cases(shard or "full")
    failures = 0

    with open_sandbox() as sandbox:
        print(sandbox.info, flush=True)
        for i, case in enumerate(cases, 1):
            result = sandbox.grade(case, case["reference"])
            if result["reason"] != "ok":
                failures += 1
                print(case["id"], case["reference"], result, flush=True)
            if i % 50 == 0:
                print(f"{i}/{len(cases)}", flush=True)

    print(f"通过 {len(cases) - failures}/{len(cases)} 题")
    if failures:
        raise SystemExit(1)
```

三个脚本都把常用配置放在文件最上方，改完直接运行即可：
- `run_experiment.py`：跑完整评测并打印百分比通过率（`:.1%` 把 `0.484` 格式化成 `48.4%`）；
- `infer.py`：不启动沙箱、只看单句输出，可把 `USE_TOOLS` 改成 `False` 直观测试微调后的模型在不传工具时是否还能正常聊天而不误触发 `<tool_call>`；
- `verify_benchmark.py`：完全不加载模型，把题库每道题自带的标准参考命令直接送进沙箱跑一遍，用来确认沙箱和题库本身没有问题（预期输出 `通过 500/500 题`）。
