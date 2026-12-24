# 第 2 章　检查工具定义和 JSONL 数据

[上一章](01-setup.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](03-baseline.md)

打开 [sft_train.jsonl](../data/sft_train.jsonl#L1) 的第 1 行。张伟是训练示范里的联系人，周航和赵康则出现在测试题里。读懂一条示范，就能辨认模型在测试时漏掉了哪一步。

## 2.1 展开六条消息

在 VS Code 的“运行和调试”里选择“检查数据”，点击绿色三角。训练集有 32 条 SFT 对话、16 对 DPO 样本，两种验证集各 4 条，另有 2 道采样题和 10 道测试题。

双击文件后用“查看 → 自动换行”展开长行，查找 `wei.zhang@example.org`。同一地址依次出现在查询回执、发信参数和最终答复里。第一条对话的消息从 0 开始编号，下标 1 和 3 的助手消息正文为空，动作写在 `tool_calls` 中。

| 下标 | 角色 | 重点核对什么 |
| --- | --- | --- |
| 0 | 用户 | 姓名、部门、主题、正文 |
| 1 | 助手 | `tool_calls[0].function.arguments.department` 应为 `research` |
| 2 | 通讯录（tool） | 查看 `content` 中的 `matches[0].email` |
| 3 | 助手 | `to_email` 应等于上一步回执里的邮箱 |
| 4 | 邮件服务（tool） | 回执 `status` 为 `sent` |
| 5 | 助手 | 收到成功回执后，才可以报告发送成功 |

缺少邮箱时，本项目要求有姓名和部门才可以查通讯录。如果用户只给了姓名，应追问邮箱或部门。只请求查地址时不能发信，主题与正文也要由用户提供。

## 2.2 从文件读出 Python 对象

[common.py](../src/common.py) 顶部的 `DATA` 根据脚本位置定位 `data/` 目录，`TOOLS` 载入 [tools.json](../data/tools.json)，`SCHEMAS` 再按工具名建立参数约束索引。下面四个底层函数负责把文本安全解析成 Python 对象。

<a id="common-read"></a>

### `read()`　从文件名找到数据

[src/common.py · 35–38 行](../src/common.py#L35-L38)

```python
def read(split):
    return [
        loads(s) for s in (DATA / (split + ".jsonl")).read_text(encoding="utf8").splitlines()
    ]
```

传入 `"sft_train"` 即可读出列表，比如 `read("sft_train")[0]` 就是刚才那条张伟的记录。函数会自动拼接 `.jsonl` 后缀；编辑数据文件时请保证每条记录占独立一行，也别在中间留空行。

<a id="common-loads"></a>

### `loads()`　让文件和模型输出共用同一套解析规则

[src/common.py · 26–27 行](../src/common.py#L26-L27)

```python
def loads(s):
    return json.loads(s, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)
```

标准的 `json.loads` 对重复键和 `NaN` 默认放行，这里通过三个回调把两类隐患提前拦在解析阶段。第 8 章解析模型输出时复用的也是同一个入口。

<a id="common-unique"></a>

### `unique()`　拒绝重复的键

[src/common.py · 12–16 行](../src/common.py#L12-L16)

```python
def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 键重复")
    return obj
```

`object_pairs_hook` 会把当前对象的所有键值对按出现顺序传进来。转成字典后如果长度变短，就说明后写的键悄悄覆盖了同名键——如果模型在一次调用里同时输出两个 `to_email`，程序应当立即报错，而不是默认采用后一个地址。

<a id="common-finite"></a>

### `finite()`　排除无穷大和非数

[src/common.py · 19–23 行](../src/common.py#L19-L23)

```python
def finite(s):
    x = float(s)
    if not math.isfinite(x):
        raise ValueError("非有限数值")
    return x
```

`parse_constant` 会把 `NaN`、`Infinity` 交给它，`parse_float` 还会拦截像 `1e999` 这样溢出成无穷大的浮点字面量。带引号的 `"350"` 在这一层仍只是普通字符串，要等到下一层 Schema 校验才判断能不能当金额。

## 2.3 看懂每一层检查

解析出对象后，校验按“单次调用 → 整段对话 → 单份切分 → 跨集合去重”逐层收紧。

<a id="common-check-call"></a>

### `check_call()`　核对工具名和参数

[src/common.py · 41–50 行](../src/common.py#L41-L50)

```python
def check_call(c):
    if (
        not isinstance(c, dict)
        or set(c) != {"name", "arguments"}
        or not isinstance(c["name"], str)
    ):
        raise ValueError("调用结构不对")
    if c["name"] not in SCHEMAS:
        raise ValueError("未知工具")
    jsonschema.validate(c["arguments"], SCHEMAS[c["name"]])
```

函数接收 `tool_calls[0]["function"]`，要求外层恰好只有 `name` 和 `arguments` 两个键；确认工具存在后，再按 `SCHEMAS` 做参数类型、必填项（`required`）、枚举值（`enum`）和禁止多余字段（`additionalProperties: false`）校验。通过时返回 `None`，失败直接抛异常。四个工具的常见误填如下：

| 函数 | 参数示例 | 常见误填 |
| --- | --- | --- |
| `get_weather` | `city="北京", unit="celsius"` | 把单位填成“摄氏度” |
| `convert_currency` | `amount=350, from_currency="USD", to_currency="CNY"` | 把金额写成字符串 `"350"` |
| `search_contacts` | `name="张伟", department="research"` | 把部门译错或凭空猜一个部门 |
| `send_email` | `to_email`、`subject`、`body` | 漏掉主题或填入未经确认的地址 |

<a id="common-check-messages"></a>

### `check_messages()`　区分回执、回答和调用

[src/common.py · 53–60 行](../src/common.py#L53-L60)

```python
def check_messages(messages):
    for msg in messages:
        if msg["role"] == "tool":
            loads(msg["content"])
        if msg["role"] == "assistant" and not (msg["content"].strip() or msg.get("tool_calls")):
            raise ValueError("空回答")
        for call in msg.get("tool_calls", []):
            check_call(call["function"])
```

工具回执（`role="tool"`）里的 `content` 必须是合法 JSON 字符串；助手消息如果既无正文又无调用就算空答；存在 `tool_calls` 时逐条进入 `check_call()`。至于“发信邮箱是否真来自上一条回执”这类跨消息语义校验，则交由第 9 章的单元测试覆盖。

<a id="common-check-rejected"></a>

### `check_rejected()`　给 DPO 负例做基本结构把关

[src/common.py · 63–77 行](../src/common.py#L63-L77)

```python
def check_rejected(msg):
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        raise ValueError("负例角色必须为 assistant")
    calls = msg.get("tool_calls") or []
    if not (isinstance(msg.get("content"), str) and msg["content"].strip() or calls):
        raise ValueError("负例为空回答")
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if (
            not isinstance(fn, dict)
            or set(fn) != {"name", "arguments"}
            or not isinstance(fn["name"], str)
            or not isinstance(fn["arguments"], dict)
        ):
            raise ValueError("负例调用外层结构不对")
```

DPO 负例里故意包含“把金额写成字符串”这类反面教材，因此不能直接套正例的 `jsonschema` 规则；但角色拼错、空内容或 `tool_calls` 缺字段依然属于脏数据，由这个函数单独拦下。

<a id="common-check-split"></a>

### `check_split()`　检查一份训练或验证文件

[src/common.py · 80–97 行](../src/common.py#L80-L97)

```python
def check_split(task, part):
    prompts = set()
    for row in read(task + "_" + part):
        if task == "sft":
            messages = row["messages"]
        else:
            win, lose = row["chosen"], row["rejected"]
            if win == lose or len(win) != 1 or len(lose) != 1:
                raise ValueError("偏好对无效")
            check_rejected(lose[0])
            messages = row["prompt"] + win
        question = messages[0]["content"]
        if not question.strip() or question in prompts or messages[-1]["role"] != "assistant":
            raise ValueError(f"请求为空、重复或末轮角色错误：{question}")
        check_messages(messages)
        prompts.add(question)
    print(task, part, len(prompts))
    return prompts
```

`task` 区分 `sft` 和 `dpo`，`part` 区分 `train` 和 `val`。SFT 直接校验整段对话；DPO 确认正负例各为一条且互不相同后，负例走 `check_rejected()`，正例拼上提示走完整的 `check_messages()`。最后返回本文件的首轮问题集合供跨集去重。

<a id="common-check-cases"></a>

### `check_cases()`　核对采样题与测试题

[src/common.py · 100–110 行](../src/common.py#L100-L110)

```python
def check_cases(part, seen):
    ids = set()
    for case in read(part):
        if case["id"] in ids or case["prompt"] in seen:
            raise ValueError("题目重复")
        ids.add(case["id"])
        seen.add(case["prompt"])
        for step in case["steps"]:
            for call in step["calls"]:
                check_call(call)
    print(part, len(ids))
```

除了防止题号或题干与已有集合撞车，这里还会把 `steps` 里的标准调用全过一遍 `check_call()`，避免拿着本身就违法的参考答案去给模型打分。

<a id="common-check-data"></a>

### `check_data()`　找出跨组的重复请求

[src/common.py · 113–121 行](../src/common.py#L113-L121)

```python
def check_data():
    seen = set()
    for part in ("train", "val"):
        group = check_split("sft", part) | check_split("dpo", part)
        if group & seen:
            raise ValueError("跨集合重复")
        seen.update(group)
    check_cases("mine", seen)
    check_cases("test", seen)
```

直接运行 `src/common.py` 就从这里进入。同属训练组（或同属验证组）的 SFT 与 DPO 允许复用相同问题（本项目 16 对 DPO 训练提示均来自 SFT 训练集），因此用 `|` 合并后再与历史集合 `seen` 求交集 `&`，排除训练、验证、采样、测试四组之间完全相同的请求。要注意这只是字符串精确去重——只换人名或城市就能绕过去重，正式扩充语料时还得按场景模板切分集合。

## 2.4 在内存里故意改错

在 [tools.json](../data/tools.json) 搜索 `department`，对照 `enum` 允许填写的部门代码。尝试判断“研发部”、`engineering`、`research` 三种写法分别能否通过校验。可直接核对下方解释，或用[第 1 章的终端设置](01-setup.md#shell)运行小实验。

<details>
<summary>可选实验 · 只修改内存中的部门字段</summary>

```powershell
@'
import sys
sys.path.insert(0, "src")
from common import read, check_call
from jsonschema import ValidationError
call = read("sft_train")[0]["messages"][1]["tool_calls"][0]["function"]
for value in ["研发部", "engineering", "research"]:
    call["arguments"]["department"] = value
    try:
        check_call(call)
    except ValidationError:
        print(value, "枚举不合法")
    else:
        print(value, "Schema 通过")
'@ | & $py -
```

</details>

你会看到 `"研发部"` 被拦下，而 `"engineering"` 和 `"research"` 都能通过 Schema——但真正符合用户所说“研发部”的只有 `research`。所以即使字段通过了检查，也要回到用户原话核对。只装了评分依赖，可以接着做[第 3.4 节的离线回放](03-baseline.md#replay)。

---

[上一章](01-setup.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](03-baseline.md)
