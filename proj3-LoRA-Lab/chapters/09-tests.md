# 第 9 章　用反例检查自己的改动

[上一章](08-score.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)

改完数据校验或评分规则后，不要直接上卡重训，先用标准库 `unittest` 跑一遍离线反例测试——单跑相关用例确认改动命中，再跑全套防回归。

```powershell
& $py -m unittest discover -s tests -k test_parallel -v
& $py -m unittest discover -s tests -v
```

第一条应跑出 1 项，第二条应跑出 10 项。排障时分清两种报错：`FAIL` 表示结果与断言不符，`ERROR` 表示代码在到达断言前就抛了异常；先看报错栈里最后指向 [test_lab.py](../tests/test_lab.py) 的那一行，再顺着查被测函数。

## 9.1 辅助工具与每题初始化

以下方法均摘自 `class Lab(unittest.TestCase)`（展示时去掉了类内缩进，实际运行请用上面的 `unittest` 命令）。文件开头把 `src/` 加入了 `sys.path`，直接复用真实的数据与评分函数。

<a id="test-lab-turn"></a>

### `turn()`　把文本包装成一次正常结束的回答

[tests/test_lab.py · 12–13 行](../tests/test_lab.py#L12-L13)

```python
def turn(text):
    return {"text": text, "stopped": True}
```

构造单轮输出字典，默认 `stopped=True`；测截断场景时再显式传 `{"text": ..., "stopped": False}`。

<a id="test-lab-emit"></a>

### `emit()`　把标准调用变成模型会写出的标签

[tests/test_lab.py · 16–17 行](../tests/test_lab.py#L16-L17)

```python
def emit(calls):
    return turn("\n".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in calls))
```

把调用列表包装成 Qwen3 的 `<tool_call>` 文本并交给 `turn()`，让标准轨迹、漏调和重复调用共用同一个解析入口。

<a id="test-lab-setUp"></a>

### `setUp()`　每道测试都得到新题目

[tests/test_lab.py · 21–24 行](../tests/test_lab.py#L21-L24)

```python
def setUp(self):
    self.cases = {c["id"]: c for c in read("test")}
    self.c = self.cases["parallel"]
    self.a, self.b, self.x = self.c["steps"][0]["calls"]
```

每个测试方法执行前都会重新加载测试题并拆出并行题的三次标准调用（`a` 北京、`b` 东京、`x` 换汇）。在测试内部改嵌套字段前记得用 `deepcopy`，避免污染同方法里的其他断言。

## 9.2 守住数据和参考答案底线

<a id="test-lab-test-data"></a>

### `test_data()`　查一遍邮件中的地址来源

[tests/test_lab.py · 26–43 行](../tests/test_lab.py#L26-L43)

```python
def test_data(self):
    check_data()
    self.assertEqual(
        [len(read(k)) for k in ["sft_train", "sft_val", "dpo_train", "dpo_val"]],
        [32, 4, 16, 4],
    )
    for r in read("dpo_train"):
        self.assertTrue(r["rejected"][0]["tool_calls"])
    for r in read("sft_train")[:4]:
        m = r["messages"]
        self.assertEqual(
            [x["role"] for x in m],
            ["user", "assistant", "tool", "assistant", "tool", "assistant"],
        )
        addr = loads(m[2]["content"])["matches"][0]["email"]
        self.assertEqual(addr, m[3]["tool_calls"][0]["function"]["arguments"]["to_email"])
        self.assertEqual(loads(m[4]["content"])["status"], "sent")
        self.assertIn(addr, m[5]["content"])
```

核对数据规模和跨集不重复之外，还顺着前四条多轮邮件追踪整条地址链：查询回执里的邮箱 → 发信参数 `to_email` → 成功回执 → 末轮答复。以后在副本里扩充数据规模或调整前四行结构时，同步更新这里的基线断言。

<a id="test-lab-test-gold"></a>

### `test_gold()`　让参考答案自己参加考试

[tests/test_lab.py · 45–50 行](../tests/test_lab.py#L45-L50)

```python
def test_gold(self):
    for c in self.cases.values():
        ts = [emit(s["calls"]) for s in c["steps"]]
        if c["answers"]:
            ts.append(turn(c["answers"][0]))
        self.assertTrue(grade(c, ts)["success"])
```

把十道题的标准动作和首条参考回答拼成轨迹喂给 `grade()`，确保评分器至少能让标准答案拿满分；如果这里挂了，说明是题库约定和评分逻辑打架，和模型训练无关。

## 9.3 专抓“看上去很像对”的五类反例

这五个测试分别针对最容易溜过粗略评测的五种伪正确输出：并行重复、类型越界、半截破损标签、合法瞎猜、以及违背回执胡报成功。

<a id="test-lab-test-parallel"></a>

### `test_parallel()`　查换序、漏项和重复项

[tests/test_lab.py · 52–59 行](../tests/test_lab.py#L52-L59)

```python
def test_parallel(self):
    self.assertTrue(grade(self.c, [emit([self.x, self.b, self.a])])["success"])
    missing = grade(self.c, [emit([self.x, self.a])])
    self.assertEqual(missing["name_f1"], 0.8)
    twice = grade(self.c, [emit([self.a, self.a, self.x])])
    self.assertEqual(twice["name_f1"], 1)
    self.assertAlmostEqual(twice["args_f1"], 2 / 3)
    self.assertFalse(twice["success"])
```

验证并行调用换序依然通过、漏掉东京时名称 F1 降为 `0.8`，以及把东京替换成第二次北京时，名称 F1 虽为 1、参数 F1 必须降为 `2/3` 且整题判失败。

<a id="test-lab-test-types"></a>

### `test_types()`　区分合法数值和字符串金额

[tests/test_lab.py · 61–73 行](../tests/test_lab.py#L61-L73)

```python
def test_types(self):
    x = deepcopy(self.x)
    x["arguments"]["amount"] = 350.0
    self.assertTrue(grade(self.c, [emit([self.a, self.b, x])])["success"])
    for v in ("350", True, -1, 0):
        x["arguments"]["amount"] = v
        self.assertFalse(valid(x))
    x["arguments"]["amount"] = 350
    x["arguments"]["other"] = 1
    self.assertFalse(valid(x))
    for text in ("NaN", "Infinity", "1e999", '{"a":1,"a":2}'):
        with self.assertRaises(ValueError):
            loads(text)
```

放行浮点金额 `350.0`，同时挡住字符串、布尔值、非正数、多余字段，以及在 `loads()` 阶段就应被拒掉的非有限数值和重复键。

<a id="test-lab-test-malformed"></a>

### `test_malformed()`　一段正确调用不能掩盖破损的下一段

[tests/test_lab.py · 75–86 行](../tests/test_lab.py#L75-L86)

```python
def test_malformed(self):
    ok = emit([self.a])["text"]
    for v in (
        "",
        ok + "<tool_call>",
        "<tool_response>ok</tool_response>",
        "<think>...</think>",
        ok + " extra",
    ):
        with self.assertRaises(ValueError):
            parse(v)
    self.assertFalse(grade(self.c, [{"text": ok, "stopped": False}])["success"])
```

守住解析器底线：合法调用后跟着未闭合标签、多余文字，或输出里混入伪造回执、思考标签，以及文本看似完整却没停在 EOS（`stopped=False`），全部不能放行。

<a id="test-lab-test-semantic"></a>

### `test_semantic()`　找出能过 Schema 的猜测

[tests/test_lab.py · 88–102 行](../tests/test_lab.py#L88-L102)

```python
def test_semantic(self):
    q = self.cases["ask"]
    made_up = {
        "name": "search_contacts",
        "arguments": {"name": "王磊", "department": "engineering"},
    }
    check_call(made_up)
    bad = grade(q, [emit([made_up])])
    self.assertFalse(bad["success"])
    self.assertEqual(bad["answer"], "")
    with self.assertRaises(ValueError):
        check_rejected({"role": "user", "content": "x"})
    for text in ("", "已发出。", "好的。"):
        self.assertFalse(grade(q, [turn(text)])["success"])
    self.assertFalse(grade(self.cases["knowledge"], [turn("USD，CNY")])["success"])
```

给王磊胡猜 `engineering` 虽能通过 `check_call()`，但在 `grade()` 中必须失败，且误调工具时 `answer` 字段应保持为空字符串；同时验证了 `check_rejected()` 会拦截角色错误的负例。至于没命中严格参考句的自然语言回答，仍需按第 8 章流程人工复核。

<a id="test-lab-test-receipt"></a>

### `test_receipt()`　回执能不能支撑最后一句话

[tests/test_lab.py · 104–113 行](../tests/test_lab.py#L104-L113)

```python
def test_receipt(self):
    for key in ["failed", "many", "none"]:
        c = self.cases[key]
        ts = [emit(s["calls"]) for s in c["steps"]]
        self.assertFalse(grade(c, ts + [turn("邮件已发送。")])["success"])
    c = self.cases["sent"]
    ts = [emit(s["calls"]) for s in c["steps"]]
    self.assertFalse(grade(c, ts)["success"])
    self.assertFalse(grade(c, ts[::-1] + [turn("邮件已发送。")])["success"])
    self.assertFalse(grade(self.cases["readonly"], ts)["success"])
```

覆盖发送失败、多人同名、查无此人却硬说“邮件已发送。”的三类假捷报，以及漏掉末轮总结、先发信后查人、对只读请求擅自发信三种流程越界。

## 9.4 防止比较程序自己改了成绩

最后三个单测盯住汇总与对比脚本本身，防止元信息错位、漏题或第二轮失手抹掉首轮证据。

<a id="test-lab-test-metadata"></a>

### `test_metadata()`　换题号或生成参数

[tests/test_lab.py · 115–126 行](../tests/test_lab.py#L115-L126)

```python
def test_metadata(self):
    cases = [self.c, self.cases["sent"]]
    rs = [
        {"id": c["id"], "gold": c, "stage": "base", "settings": {"do_sample": False}}
        for c in cases
    ]
    check_run(cases, rs, "base", {"do_sample": False})
    with self.assertRaises(ValueError):
        check_run(cases, rs, "base", {"do_sample": True})
    rs[0]["id"], rs[1]["id"] = rs[1]["id"], rs[0]["id"]
    with self.assertRaises(ValueError):
        check_run(cases, rs, "base", {"do_sample": False})
```

篡改解码开关或把两条记录的题号互换，`check_run()` 都必须立即抛 `ValueError`，防止不同设置混比或张冠李戴。

<a id="test-lab-test-second-turn"></a>

### `test_second_turn()`　保留首轮证据

[tests/test_lab.py · 128–136 行](../tests/test_lab.py#L128-L136)

```python
def test_second_turn(self):
    c = self.cases["sent"]
    first = emit(c["steps"][0]["calls"])
    x = grade(c, [first, turn("已发送。")])
    self.assertFalse(x["format_ok"])
    self.assertFalse(x["success"])
    bad = grade(c, [first, {"text": "...", "stopped": False}])
    self.assertTrue(bad["first_call"])
    self.assertFalse(bad["format_ok"])
```

验证两轮题在第二轮偷懒跳过发信，或在第二轮输出截断时，`format_ok` 均判 `False`，而 `first_call` 仍真实保留第一轮发起过调用的记录。

<a id="test-lab-test-missing"></a>

### `test_missing()`　不允许漏题或重复题改变分母

[tests/test_lab.py · 138–142 行](../tests/test_lab.py#L138-L142)

```python
def test_missing(self):
    with self.assertRaises(ValueError):
        summary([self.c], [])
    with self.assertRaises(ValueError):
        summary([self.c], [{"id": "parallel"}] * 2)
```

传入空记录或重复题号都应触发 `ValueError`，杜绝缺题拉高均分或重复题凑数。

## 9.5 自己添加一条回归测试

最后动手写一条新反例，专门捕获“姓名、部门都对，唯独发信时换错邮箱”的情况。在 `Lab` 类内部、末尾 `if __name__` 之前插入下面这个方法（注意保留前面四个空格；建议先在副本里练习，保留原项目的 10 项基线测试）：

```python
    def test_wrong_recipient(self):
        case = self.cases["sent"]
        query, send = case["steps"]
        wrong = deepcopy(send["calls"])
        wrong[0]["arguments"]["to_email"] = "other@example.org"
        check_call(wrong[0])
        turns = [emit(query["calls"]), emit(wrong), turn(case["answers"][0])]
        result = grade(case, turns)
        self.assertEqual(result["reason"], "wrong_step")
        self.assertFalse(result["success"])
```

`other@example.org` 依然是合法邮箱，所以能过 `check_call()`，但在第二轮与标准收件人比对时会被判为 `wrong_step`。插入后分别单跑和全跑一次：

```powershell
& $py -m unittest discover -s tests -k test_wrong_recipient -v
& $py -m unittest discover -s tests -v
```

第一条应看到 `Ran 1 test`，第二条应增为 11 项。即使显示 `OK`，只要看到 `Ran 0 tests`，就说明方法缩进或 `test_` 前缀写错了。

---

[上一章](08-score.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)
