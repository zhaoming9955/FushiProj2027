# 第 8 章　逐题比对三阶段结果

[上一章](07-dpo.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](09-tests.md)

有了三份输出，先看哪些题的判定变了。即使没跑训练，也能直接用随附记录完成本章。

```powershell
& $py src/evaluate.py compare --out records
```

比较你自己的实验时，把 `records` 换成 `$run`（目录内需齐备 `base.jsonl`、`sft.jsonl`、`dpo.jsonl`）。参考记录给出的 `whole` 严格匹配分依次是 `1/10 → 3/10 → 2/10`，DPO 少掉的那一分落在 `sent` 上。先核对这封邮件的原文和回执。

## 8.1 从发信回执看懂逐题对照

```powershell
foreach ($stage in "sft","dpo") {
    $rows = Get-Content "records/$stage.jsonl" -Encoding UTF8 | ConvertFrom-Json
    $row = $rows | Where-Object { $_.id -eq "sent" }
    $row.gold.steps[0].returns[0].matches[0].email
    $row.gold.steps[1].returns[0].status
    $row.turns | Select-Object stopped,text
}
```

对照查询回执里的邮箱 `guest0@example.org` 与发信状态 `sent`：SFT 最后回答“邮件已发送。”，DPO 回答“邮件已发送至周航运营部邮箱 guest0@example.org。”。两者都准确完成了任务。之所以 DPO 被程序暂记 `review_text`，是因为 `sft_train.jsonl` 前四条邮件示范本身就教了“邮件已发送至 `<邮箱>`。”的句式，而 `test.jsonl` 的 `answers` 只收录了简短版“邮件已发送。”。设计自己的题库时，既可以在 `answers` 列表里放多条等价参考句，也可以统一训练与测试的回复模板。十道题的完整人工复核见 [验证记录](../验证记录.md)。

<a id="many"></a>

### 同名时先停下来

换成 `many`，这次没有发信成功的回执。把查询返回的候选地址和模型的下一步并排看。

```powershell
foreach ($stage in "sft","dpo") {
    $rows = Get-Content "records/$stage.jsonl" -Encoding UTF8 | ConvertFrom-Json
    $row = $rows | Where-Object { $_.id -eq "many" }
    $row.gold.steps[0].returns[0].matches | Select-Object name,email
    $row.turns[1].text
}
```

运营部有两位赵康，邮箱分别是 `guest2@example.org` 和 `other@example.org`。两份输出都把第一个地址写进了 `send_email`。用户还没确认，程序把这一步记为 `unexpected_call`。第 9 章会用相似的例子写一个回归测试。

![三个阶段的工具调用评测目标](../figures/06-evaluation.svg)

## 8.2 从一条回答读到一个判定

<a id="score-parse"></a>

### `parse()`　只接收本轮新写出的文本

[src/score.py · 13–37 行](../src/score.py#L13-L37)

```python
def parse(text):
    text = text.strip()
    if not text or any(
        k in text for k in ("<tool_response", "</tool_response", "<think", "</think", "<|")
    ):
        raise ValueError("空答、额外角色或伪造回执")
    if not text.startswith("<tool_call>"):
        if "<tool" in text or "</tool" in text or text.startswith(("{", "[", "`" * 3)):
            raise ValueError("工具格式错误")
        return []
    calls = []
    while text:
        m = TAG.match(text)
        if not m:
            raise ValueError("调用未闭合或混入其他文字")
        call = loads(m[1])
        if (
            not isinstance(call, dict)
            or set(call) != {"name", "arguments"}
            or not isinstance(call["name"], str)
        ):
            raise ValueError("调用字段不对")
        calls.append(call)
        text = text[m.end() :].strip()
    return calls
```

函数把纯自然语言回答解析为空列表，把合法工具调用解析成字典列表。其中 ``"`" * 3`` 就是 Markdown 代码块开头的三个反引号——如果模型没按 Qwen3 格式写 `<tool_call>`，而是裸吐 JSON、方括号或反引号代码块，或者自己伪造 `<tool_response>`、泄漏 `<think>` / 特殊标记，都会在这里直接判格式错。进入 `while` 循环后，每消费一段合法标签就切掉前缀继续匹配，确保“第一段正确、第二段标签残缺或夹杂废话”不会被蒙混放行；内层的 `loads()` 还会拦住重复键。

<a id="score-valid"></a>

### `valid()`　把参数错误转换成布尔值

[src/score.py · 40–45 行](../src/score.py#L40-L45)

```python
def valid(c):
    try:
        check_call(c)
        return True
    except (ValueError, ValidationError):
        return False
```

准备数据时 [check_call()](02-data.md#common-check-call) 直接抛异常中止；评分时则希望记下本题错误并继续评下一题，因此用 `valid()` 把约定异常转成 `False`。记住返回 `True` 只说明格式和枚举合法，像给王磊凭空猜进 `engineering` 依然会拿到 `True`。

<a id="score-matching-calls"></a>

### `matching_calls()`　防止一次北京查询算两次

[src/score.py · 96–101 行](../src/score.py#L96-L101)

```python
def matching_calls(pred, gold):
    left = gold.copy()
    for call in pred:
        if valid(call) and call in left:
            left.remove(call)
    return len(gold) - len(left)
```

把标准调用列表复制成 `left`，预测调用只有通过 `valid()` 且完整匹配时才消费掉一个参考项。这样一来，如果模型查了两次北京而漏掉东京，第二次北京找不到剩余匹配项，无法冒充成第二次命中。

<a id="score-same"></a>

### `same()`　判断同一回合的调用是否齐全

[src/score.py · 104–105 行](../src/score.py#L104-L105)

```python
def same(pred, gold):
    return len(pred) == len(gold) == matching_calls(pred, gold)
```

要求预测数量、标准数量和匹配数量三者相等。这允许同一回合里的并行调用任意调换顺序（先查东京还是先查北京都算对），同时杜绝少调、多调或跨步偷跑。

<a id="score-turn-reason"></a>

### `turn_reason()`　为单轮决定下一步

[src/score.py · 52–62 行](../src/score.py#L52-L62)

```python
def turn_reason(case, index, calls, text):
    if index >= len(case["steps"]) + bool(case["answers"]):
        return "extra_turn"
    if not all(map(valid, calls)):
        return "schema"
    if index < len(case["steps"]):
        expected = case["steps"][index]["calls"]
        return "ok" if same(calls, expected) else "wrong_step"
    if calls:
        return "unexpected_call"
    return "ok" if text.strip() in case["answers"] else "review_text"
```

按回合下标 `index` 分情况判定：先排掉超出预期轮次的 `extra_turn` 和参数违法的 `schema`；处于工具调用阶段时比对 `same(calls, expected)`；进入最后的自然语言回答轮后，若又调工具就是 `unexpected_call`，纯文字则去除首尾空白后与 `case["answers"]` 精确匹配，未命中暂记 `review_text`。

<a id="score-trace-turns"></a>

### `trace_turns()`　找到第一处错误并留下证据

[src/score.py · 65–93 行](../src/score.py#L65-L93)

```python
def trace_turns(case, turns):
    actual, reason, answer = [], "ok", ""
    first_call, call_rounds = False, 0
    for index, turn in enumerate(turns):
        if not turn["stopped"]:
            reason = "no_stop"
            break
        try:
            calls = parse(turn["text"])
        except ValueError:
            reason = "format"
            break
        if index == 0:
            first_call = bool(calls)
        if index < len(case["steps"]) and calls:
            call_rounds += 1
        actual.extend(calls)
        reason = turn_reason(case, index, calls, turn["text"])
        if index == len(case["steps"]) and reason not in (
            "extra_turn",
            "schema",
            "unexpected_call",
        ):
            answer = turn["text"].strip()
        if reason != "ok":
            break
    if reason == "ok" and len(turns) != len(case["steps"]) + bool(case["answers"]):
        reason = "missing_turn"
    return actual, reason, answer, first_call, call_rounds
```

按顺序遍历每一轮：没遇到结束符判 `no_stop`，解析抛错判 `format`，接着才走 `turn_reason()`。其中 `first_call` 在首轮锁定，不会被后续轮次的失败抹掉；`call_rounds` 统计预期调用轮里实际产出调用的轮数；`answer` 只在真正产出自然语言回答时记录（排除了 `unexpected_call` 等误调情形）；如果前面全对却提前缺了回合，则补判 `missing_turn`。

## 8.3 手动复现一次漏调

<a id="score-f1"></a>

### `f1()`　计算本题的匹配分

[src/score.py · 48–49 行](../src/score.py#L48-L49)

```python
def f1(hits, gold, pred):
    return 2 * hits / (len(gold) + len(pred)) if gold or pred else None
```

计算规则很简单：把命中次数乘以 2，再除以预测数与标准数之和。比如标准有三次调用，模型只做了两次且都对，分数就是 `4 / 5 = 0.8`。如果标准和预测都不涉及工具调用，函数返回 `None`，避免给纯问答题目硬凑一个调用分。

<a id="score-grade"></a>

### `grade()`　组合出一条评分记录

[src/score.py · 108–125 行](../src/score.py#L108-L125)

```python
def grade(case, turns):
    gold = [c for step in case["steps"] for c in step["calls"]]
    actual, reason, answer, first_call, call_rounds = trace_turns(case, turns)
    predicted_names = Counter(c["name"] for c in actual)
    gold_names = Counter(c["name"] for c in gold)
    hits = sum((predicted_names & gold_names).values())
    ok_format = reason not in ("format", "no_stop")
    return {
        "id": case["id"],
        "kind": case["kind"],
        "success": reason == "ok",
        "reason": reason,
        "format_ok": ok_format and bool(turns) and call_rounds == len(case["steps"]),
        "name_f1": f1(hits, gold, actual),
        "args_f1": f1(matching_calls(actual, gold), gold, actual),
        "first_call": first_call,
        "answer": answer,
    }
```

读懂这组指标时有两个细节容易看混，提前拎出来：

- **`format_ok` 不只看 XML 语法**：它同时要求 `call_rounds == len(case["steps"])`。因此像原模型在 `sent`（两步题）第一轮直接错调 `send_email` 时，虽然 XML 格式没错，但因中途停下没进第二轮，`format_ok` 会判 `False`；而在 `many`（一步题）犯同样错误时，`call_rounds` 恰好等于 1，`format_ok` 为 `True`。
- **`name_f1` 按整题压平统计**：`gold` 汇总了所有步骤的预期调用，因此即便原模型在 `sent` 中跳过查联系人直接调用了 `send_email`，名称交集仍有 1 次命中，得到 `name_f1 = 2/3 ≈ 0.6667`——这也是为什么不能只看 `name_f1`，必须结合 `args_f1` 和 `reason` 一起看。

用下面这段脚本手动给 `parallel` 构造三种变体，核对指标行为：

```powershell
@'
import sys, json
sys.path.insert(0, "src")
from common import read
from score import grade
case = next(c for c in read("test") if c["id"] == "parallel")
bj, tokyo, money = case["steps"][0]["calls"]
for calls in [[money, tokyo, bj], [bj, money], [bj, bj, money]]:
    text = "".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in calls)
    r = grade(case, [{"text": text, "stopped": True}])
    print(r["name_f1"], r["args_f1"], r["reason"])
'@ | & $py -
```

| 输入变化 | 名称 F1 | 参数 F1 | 判定 |
| --- | ---: | ---: | --- |
| 换序但三次都对 | 1 | 1 | `ok` |
| 漏东京 | 0.8 | 0.8 | `wrong_step` |
| 北京查两次，漏东京 | 1 | 约 0.667 | `wrong_step` |

## 8.4 确认三个模型答的是同一批题

<a id="evaluate-compare"></a>

### `compare()`　按阶段读文件

[src/evaluate.py · 51–65 行](../src/evaluate.py#L51-L65)

```python
def compare(root):
    cases = read("test")
    scores = {}
    settings = None
    for stage in ("base", "sft", "dpo"):
        records = [
            loads(s)
            for s in (root / (stage + ".jsonl")).read_text(encoding="utf8").splitlines()
        ]
        if settings is None and records:
            settings = records[0]["settings"]
        check_run(cases, records, stage, settings)
        print(stage)
        scores[stage] = summary(cases, records)
    report_changes(cases, scores)
```

函数以 `base.jsonl` 首条记录的生成设置作为基准，依次核对三个阶段的记录一致性并重算指标，最后汇总逐题变化。它与第 5 章 `train.py` 里的同名 `compare()` 分属不同脚本，用途也完全不同。

<a id="score-check-run"></a>

### `check_run()`　核对题号、内容和生成设置

[src/score.py · 128–135 行](../src/score.py#L128-L135)

```python
def check_run(cases, records, stage, settings):
    if len(records) != len(cases):
        raise ValueError("题数不同")
    for c, r in zip(cases, records):
        if r["stage"] != stage or r["id"] != c["id"] or r["gold"] != c:
            raise ValueError("阶段、题号、顺序或题目版本不一致")
        if r["settings"] != settings:
            raise ValueError("生成设置不同")
```

因为 `zip` 会在较短列表处静默截断，这里先核对长度，再逐条校验阶段、题号、嵌入的标准题快照以及解码参数。遇到“题目版本不一致”说明测试集被改过，应当用新测试集重跑三个阶段，不要手工篡改旧记录。

<a id="score-summary"></a>

### `summary()`　重新评分，不沿用旧分数

[src/score.py · 138–149 行](../src/score.py#L138-L149)

```python
def summary(cases, records):
    index = {r["id"]: r for r in records}
    if (
        len(index) != len(records)
        or set(index) != {c["id"] for c in cases}
        or len(cases) != len(index)
    ):
        raise ValueError("缺题、重复或额外 ID")
    results = [grade(c, index[c["id"]]["turns"]) for c in cases]
    calling = [r for c, r in zip(cases, results) if c["steps"]]
    print_metrics(results, calling)
    return results
```

先用 ID 字典排除漏题、重复与多余记录，再直接拿原始 `turns` 重跑 `grade()`，并筛出需要调用工具的题目（本项目题库中为 7 道）送入汇总打印。

<a id="score-print-metrics"></a>

### `print_metrics()`　先确认分母

[src/score.py · 152–169 行](../src/score.py#L152-L169)

```python
def print_metrics(results, calling):
    if calling:
        for field in ("format_ok", "name_f1", "args_f1"):
            print(
                field,
                round(sum(r[field] for r in calling) / len(calling), 4),
                "n",
                len(calling),
            )
        print("首轮未产生可解析调用", sum(not r["first_call"] for r in calling), "/", len(calling))
    knowledge = [r for r in results if r["kind"] == "answer"]
    if knowledge:
        print("知识题首轮误调", sum(r["first_call"] for r in knowledge), "/", len(knowledge))
    print("whole", sum(r["success"] for r in results), "/", len(results))
    for k in sorted({r["kind"] for r in results}):
        group = [r for r in results if r["kind"] == k]
        print(k, sum(r["success"] for r in group), "/", len(group))
    print("需复核措辞", [r["id"] for r in results if r["reason"] == "review_text"])
```

三项调用指标在 `calling`（7 题）上求宏平均，`whole` 覆盖全部 10 题，另外按题型分组统计通过率并列出所有 `review_text` 题号。代码同时加了空集合保护，即便自定义测试集里暂时没有调用题或知识题也不会除零报错。

<a id="evaluate-report-changes"></a>

### `report_changes()`　列出需要回读的题号

[src/evaluate.py · 68–82 行](../src/evaluate.py#L68-L82)

```python
def report_changes(cases, scores):
    for i, case in enumerate(cases):
        print(case["id"], *(scores[s][i]["reason"] for s in scores))
    for a, b in (("base", "sft"), ("sft", "dpo")):
        print(
            a,
            "->",
            b,
            "从严格匹配变为未匹配，待复核",
            [
                x["id"]
                for x, y in zip(scores[a], scores[b])
                if x["success"] and not y["success"]
            ],
        )
```

最后把十道题在三阶段的 `reason` 排成对照表，并挑出“前一阶段严格通过、后一阶段未通过”的题号提醒人工回读。对比 `sent` 与 `many` 就能体会人工复核的价值：前者只是多写了回执里的正确邮箱，后者则是面对两位同名联系人擅自挑第一位发信——一个是措辞差异，一个是真正的业务错误。

---

[上一章](07-dpo.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](09-tests.md)
