# 训练代码函数详解

本文按阅读顺序拆解 `train_lora.py`、`check_overlap.py` 的每一段代码。较长的函数按执行阶段切分为短代码块，每一段都说明输入是什么、每行做了什么、为什么这样写，并对应回 [微调数学原理](01_theory.md) 中的公式。

---

## 一、`train_lora.py`

### 1. `LoRALinear`

`LoRALinear` 继承自 PyTorch 的 `nn.Module`，用来替换模型里原有的 `nn.Linear`。它的结构很简单：里面包着原来那个被冻结的 `nn.Linear`，旁边再挂两个可训练的低秩矩阵 `lora_a` 和 `lora_b`。

#### `LoRALinear.__init__`

```python
class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
```

逐行说明（对应 [01_theory.md](01_theory.md) 式 (5)、式 (7)、式 (8) 及 2.6 节）：

1. **`super().__init__()`**：PyTorch 规定自定义神经网络模块在 `__init__` 第一行必须调用父类初始化，否则后面注册子模块和参数会报错。
2. **`self.base = base` 和冻结循环**：`base` 就是原来模型里的一个 `nn.Linear` 层，里面存着预训练好的权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$。循环把它的所有参数 `requires_grad_(False)`（PyTorch 中带下划线结尾的方法表示原地修改），告诉自动求导引擎“不要给它算梯度，训练时保持原样”。
3. **`self.scaling = alpha / rank`**：存下缩放系数 $\frac{\alpha}{r}$（默认 $32 / 16 = 2.0$，见 2.4 节）。
4. **`self.dropout`**：如果 `dropout > 0`，训练时随机把旁路输入的 5% 置零（防止过拟合），推理切到 `.eval()` 后自动失效；若 `dropout == 0` 就放一个什么都不做的占位层 `nn.Identity()`，免去每次前向做 `if` 判断。
5. **`nn.Parameter(...)`**：只有用 `nn.Parameter` 包装的张量才会被 PyTorch 登记为“可训练参数”，之后 `model.parameters()` 才能自动找到它们交给优化器。这里读取 `device = base.weight.device`，保证新建的两个小矩阵和原权重在同一个设备（GPU 或 CPU）上。
6. **形状和数据类型**：
   - `self.lora_a` 形状为 `(r, d_in)`，对应 $A \in \mathbb{R}^{r \times d_{\text{in}}}$；
   - `self.lora_b` 形状为 `(d_out, r)`，对应 $B \in \mathbb{R}^{d_{\text{out}} \times r}$；
   - 两者都强制指定 `dtype=torch.float32`。按 2.6 节的精度分析，原权重 `base.weight` 是 BF16 省显存，但可训练小矩阵必须用 FP32 存，否则小学习率的微小更新会在 BF16 中被四舍五入抹掉。
7. **不对称初始化**：`lora_a` 用 `torch.empty` 申请内存再用 `kaiming_uniform_(a=math.sqrt(5))` 填上随机小数，`lora_b` 用 `torch.zeros` 填满 0。按式 (7) 和 2.3 节的手算过程，第 0 步旁路增量严格为 0，不破坏基座能力；在手算例子中，第 1 步更新 `lora_b`，第 2 步 `lora_a` 也收到非零梯度。

#### `LoRALinear.forward`

对照[第 1 篇的手算](01_theory.md#lora-geometry)，`lora_in @ self.lora_a.t()` 把三个分量压成一个数。右乘 `self.lora_b.t()` 并缩放后，`delta` 又和 `base_out` 一样宽，能逐项相加。

```python
    def forward(self, x):
        base_out = self.base(x)
        lora_in = self.dropout(x).to(self.lora_a.dtype)
        delta = (lora_in @ self.lora_a.t() @ self.lora_b.t()) * self.scaling
        return base_out + delta.to(base_out.dtype)
```

每当一批输入张量 `x`（三维张量，形状 `(批大小 b, 序列长度 L, 输入特征维 d_in)`）流过这一层时，逐行执行式 (6) $H = X W_0^\top + \frac{\alpha}{r}(\text{Dropout}(X) A^\top) B^\top$：

1. **`base_out = self.base(x)`**：走原来的冻结主干，底层计算 $X W_0^\top$，输出形状 `(b, L, d_out)`，精度为 BF16。
2. **`lora_in = self.dropout(x).to(self.lora_a.dtype)`**：对输入做 Dropout，再把张量临时转成 FP32，方便和 FP32 的 `lora_a`、`lora_b` 相乘（PyTorch 矩阵乘法 `@` 要求两侧数据类型一致）。
3. **`lora_in @ self.lora_a.t() @ self.lora_b.t()`**：`@` 是矩阵乘法，`.t()` 是二维矩阵转置。Python 从左往右依次计算，把特征维压到很小的 $r$，再投回 $d_{\text{out}}$，然后乘以 `self.scaling`。
4. **`return base_out + delta.to(base_out.dtype)`**：把 FP32 增量转回 BF16，叠到主干输出上返回。

套用 2.3 节步骤 3 的低维数值（$b=1, L=2, d_{\text{in}}=3, d_{\text{out}}=2, r=1, \alpha=2$，序列里两个 token 的输入向量分别是 $[1, 2, -1]$ 和 $[0, 1, 2]$），可以看到数据每一步的真实形状和数字变化：

```text
x          : shape (1, 2, 3)  [BF16]   [[[1.0, 2.0, -1.0],
                                         [0.0, 1.0,  2.0]]]

1) self.base(x) = x @ W0.T    (1, 2, 3) @ (3, 2) -> (1, 2, 2) [BF16]
   base_out = [[[2.0, 2.5], [-2.0, 1.0]]]

2) lora_in = dropout(x).to(fp32)                    (1, 2, 3) [FP32]

3) lora_in @ lora_a.t()       (1, 2, 3) @ (3, 1) -> (1, 2, 1) [FP32]
   U = [[[-1.5], [0.0]]]                 # 压缩到低秩维度 r=1

4) U @ lora_b.t() * scaling   (1, 2, 1) @ (1, 2) -> (1, 2, 2) [FP32]
   delta = [[[-0.9, 1.8], [0.0, 0.0]]]   # 投回输出维度 d_out=2

5) base_out + delta.to(bf16)                        (1, 2, 2) [BF16]
   out = [[[1.1, 4.3], [-2.0, 1.0]]]
```

因为先乘 `lora_a.t()` 再乘 `lora_b.t()`，旁路每 token 乘加次数仅为 $O(r(d_{\text{in}} + d_{\text{out}}))$。对 Qwen3 的 `gate_proj`（$2048 \to 6144$，$r=16$），旁路计算量不到主干层的 $1.1\%$。

#### `LoRALinear.merge`

```python
    @torch.no_grad()
    def merge(self):
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
        return self.base
```

训练完后调用一次，实现式 (9) $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$：
- 装饰器 **`@torch.no_grad()`**：合并权重不是训练，不需要记录计算图，加这个装饰器既省显存又防止触发原地修改梯度的报错。
- **`delta = (self.lora_b @ self.lora_a) * self.scaling`**：`(d_out, r) @ (r, d_in)` 得到形状 `(d_out, d_in)` 的矩阵，刚好和 `nn.Linear.weight` 内部存储布局相同。
- **`self.base.weight.add_(...)`**：先把 `delta` 转成原权重的精度和设备，再用带下划线的 `add_()` 原地加回 `W_0`，最后返回干干净净的原始 `nn.Linear`。

用刚才同一组低维矩阵核对：

```text
lora_b (2, 1) @ lora_a (1, 3) * 2.0 -> delta (2, 3)
  [[ 0.6, -0.6,  0.3],
   [-1.2,  1.2, -0.6]]

base.weight (2, 3) += delta -> W_merged (2, 3)
  [[ 1.6, -0.6, -0.7],
   [-0.7,  2.2, -0.6]]
```

拿合并后的 `W_merged` 直接算 `x @ W_merged.T`，结果同样是 `[[[1.1, 4.3], [-2.0, 1.0]]]`，推理时彻底消除了旁路计算。

---

### 2. LoRA 注入操作

模型里一共有上百个层，不可能手动一行行替换。下面 4 个函数负责自动扫描模型树、批量替换、批量合并以及保存恢复快照。

#### `inject_lora`（分 2 段）

**第 1 段：冻结基座并筛出线性层**

```python
def inject_lora(model, target_modules=TARGET_MODULES, rank=LORA_RANK, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_modules)
    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
```

1. 最开头的循环把整座模型（包括词嵌入、`RMSNorm`、最顶层的词表输出头 `lm_head`）全部冻结，确保接下来只有新挂上的 LoRA 参数带梯度。
2. `model.named_modules()` 会按层级路径枚举模型里每一个子模块，例如 `"model.layers.0.self_attn.q_proj"`。这里特意包了一层 `list(...)` 先拍成静态列表，因为循环体里要动态修改模型结构，如果直接边遍历生成器边替换，很容易把刚挂上去的新 `LoRALinear` 里的 `self.base` 又重复扫到一遍。
3. `isinstance(module, nn.Linear)` 过滤掉激活函数、归一化层等非线性层。

**第 2 段：定位父模块、替换并做空命中检查**

```python
        parent_name, _, leaf_name = name.rpartition(".")
        if leaf_name not in targets:
            continue
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf_name, LoRALinear(module, rank, alpha, dropout))
        count += 1

    if count == 0:
        raise ValueError(f"模型中未找到目标线性层：{target_modules}")
    return count
```

1. Python 字符串方法 `rpartition(".")` 从最右边找最后一个点号切开：`"model.layers.0.self_attn.q_proj"` 会拆成 `parent_name = "model.layers.0.self_attn"` 和 `leaf_name = "q_proj"`。
2. 如果 `leaf_name` 命中目标集合（`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`），就用 `model.get_submodule(parent_name)` 拿到父对象，再通过 Python 内置函数 `setattr(parent, "q_proj", LoRALinear(...))` 把父对象上的属性原地替换成带旁路的 `LoRALinear`。
3. 28 层 × 7 个线性层一共替换 `196` 次，对应 2.5 节算出的 $17,432,576$ 个可训练参数。如果换了别的模型架构把模块名写错了，`count == 0` 会立刻抛错提醒，避免带着 0 个可训练参数白跑。

#### `merge_lora`

```python
def merge_lora(model):
    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent_name, _, leaf_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf_name, module.merge())
        count += 1
    return count
```

它是 `inject_lora` 的逆操作：扫出模型里全部 196 个 `LoRALinear`，逐一调用 `module.merge()` 把增量合进原权重，再把返回的普通 `nn.Linear` 装回父模块。执行完后，整个模型不再依赖本脚本里的任何自定义类，能直接被 `transformers` 标准的 `save_pretrained()` 保存并被任意推理引擎加载。

#### `get_lora_weights` / `set_lora_weights`

```python
def get_lora_weights(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}

@torch.no_grad()
def set_lora_weights(model, weights):
    params = dict(model.named_parameters())
    for name, tensor in weights.items():
        params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
```

这两个函数负责保存和恢复“验证集最优快照”：
- `get_lora_weights` 用字典推导式只挑出 `p.requires_grad` 为 `True` 的 392 个张量（196 对 `lora_a`、`lora_b`，总共约 67 MB，不碰 3.4 GB 的冻结基座）。连续三个方法各有用意：`.detach()` 脱离计算图、`.cpu()` 移到内存不占显卡空间、`.clone()` 做深拷贝（如果不拷贝，后续训练原地修改张量会把之前存好的最优快照一起改花）。
- `set_lora_weights` 按参数名一一找回对应 GPU 张量，用 `.copy_()` 把快照值原地灌回去。

---

### 3. 数据编码流程

原始训练集是文本 JSONL，神经网络只能吃整数 ID 矩阵。下面三个函数负责把文本变成定长批次张量并计算验证损失。

#### `encode_jsonl`（分 3 段）

**第 1 段：读行并校验三轮对话结构**

```python
def encode_jsonl(path, tokenizer, max_seq_len=MAX_SEQ_LEN):
    samples = []
    eos_id = tokenizer.eos_token_id

    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"{path}:{line_no} 必须包含 system / user / assistant 三轮消息")
```

- `encoding="utf-8-sig"` 可以兼容 Windows 记事本或某些工具保存文件时自动带上的 UTF-8 BOM 文件头，避免第一行 `json.loads` 报错。
- `enumerate(f, 1)` 从第 1 行开始计数，跳过纯空行，然后检查 `messages` 列表里的角色顺序是否严格等于 `["system", "user", "assistant"]`。

**第 2 段：编码提示前缀、目标回复**

```python
            prompt_ids = tokenizer.apply_chat_template(
                messages[:2],
                tools=record.get("tools"),
                enable_thinking=False,
                add_generation_prompt=True,
                tokenize=True,
            )
            answer_ids = tokenizer.encode(messages[2]["content"], add_special_tokens=False) + [eos_id]
```

- `messages[:2]` 取前两轮（`system` 和 `user`）。`apply_chat_template` 会按 Qwen3 的 ChatML 规则把工具 Schema、系统提示、用户提问拼起来，并在末尾加上助手发言前缀（`add_generation_prompt=True`），因为设置了 `tokenize=True`，函数直接返回整数 token ID 列表 `prompt_ids`。
- `messages[2]["content"]` 是标准回复正文。用 `add_special_tokens=False` 避免分词器乱加多余开头符号，再手动在末尾拼上一个 `[eos_id]`（`<|im_end|>`，ID `151645`），明确教模型写完答案立刻停止。

**第 3 段：构造 `-100` 掩码标签并截断过滤**

```python
            input_ids = (prompt_ids + answer_ids)[:max_seq_len]
            labels = ([IGNORE_INDEX] * len(prompt_ids) + answer_ids)[:max_seq_len]
            if any(x != IGNORE_INDEX for x in labels):
                samples.append((input_ids, labels))

    if not samples:
        raise ValueError(f"未从 {path} 编码出有效样本")
    return samples
```

这段直接实现式 (3) 的 Assistant-Only 掩码。看一条极短的模拟数据怎么流动：

```text
prompt_ids = [10, 20, 30]                 # 长度 3（系统+工具+用户+助手前缀）
answer_ids = [40, 50, 151645]             # 长度 3（回复正文 + <|im_end|>）

拼接结果:
  input_ids = [  10,   20,   30,   40,   50, 151645]
  labels    = [-100, -100, -100,   40,   50, 151645]
               |<--- 掩码 --->|  |<-- 计算交叉熵 -->|
```

为什么要检查 `if any(x != IGNORE_INDEX for x in labels)`？如果某条异常样本的 `prompt_ids` 本身就超过了 `max_seq_len`（512），切片 `[:512]` 会把整个 `answer_ids` 全部裁光，导致 `labels` 全是 `-100`，代入式 (2) 分母 $|\mathcal{M}| = 0$ 会直接算出 `NaN` 毁掉整个训练，这一行把这类无效样本提前滤掉。

#### `collate_batch`

```python
def collate_batch(batch, pad_id):
    max_len = max(len(ids) for ids, _ in batch)
    input_ids, attention_mask, labels = [], [], []
    for ids, lbl in batch:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)
        labels.append(lbl + [IGNORE_INDEX] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
```

PyTorch 的张量要求同一个 batch 里所有行长度必须一样，但不同训练样本长短不一。`collate_batch` 作为 `DataLoader` 的拼接函数，每拿到一小批样本，只按**当前这一批**最长的序列长度 `max_len` 在右侧补齐（叫做动态填充，比全部硬补到 512 省算力）。

看 2 条长短不一的样本（长度 4 和长度 6，`pad_id = 151643`）如何变成规整的 `(2, 6)` 矩阵：

```text
输入 batch:
  样本 0 (len=4): ids = [10, 20, 40, 151645],          lbl = [-100, -100, 40, 151645]
  样本 1 (len=6): ids = [10, 20, 30, 40, 50, 151645],  lbl = [-100, -100, -100, 40, 50, 151645]

输出三个二维张量 (shape 均为 (2, 6)，dtype 为 64 位整数 torch.long):
  input_ids      = [[  10,   20,   40, 151645, 151643, 151643],
                    [  10,   20,   30,     40,     50, 151645]]
  attention_mask = [[   1,    1,    1,      1,      0,      0],
                    [   1,    1,    1,      1,      1,      1]]
  labels         = [[-100, -100,   40, 151645,   -100,   -100],
                    [-100, -100, -100,     40,     50, 151645]]
```

填充位必须做两重隔离：
1. `attention_mask` 在填充位写 `0`：在自注意力打分 $S_{ij} = \frac{q_i^\top k_j}{\sqrt{d_k}} + M_{ij}$ 中，掩码为 `0` 的列会加上 $-\infty$，过 softmax 后注意力权重归零，防止前面的真实词去关注右侧无意义的填充符。
2. `labels` 在填充位写 `-100`：保证填充符不计入损失。

#### `evaluate_loss`

```python
@torch.inference_mode()
def evaluate_loss(model, loader, device):
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(**batch).loss.item()
        valid_tokens = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum().item())
        total_loss += loss * valid_tokens
        total_tokens += valid_tokens

    if was_training:
        model.train()
    return total_loss / max(total_tokens, 1)
```

- 装饰器 **`@torch.inference_mode()`**：比 `no_grad()` 更彻底地关闭反向图追踪，加速推理且省显存。
- **`was_training` 备份与恢复**：验证时必须先切 `model.eval()` 关闭 Dropout，让每次验证结果稳定可比；函数结束前如果进来时原本在训练，就恢复 `model.train()`，防止主循环不小心一直在关闭 Dropout 的状态下继续训练。
- **`non_blocking=True`**：把 CPU 上的小批张量异步搬到 GPU。
- **精确实现式 (4)**：`**batch` 把字典解包成关键字参数 `input_ids=..., attention_mask=..., labels=...` 喂给模型，模型内部自动按 1.3 节做移位交叉熵，返回的 `.loss` 是本批所有有效监督 token 的平均值（`.item()` 把单元素 GPU 张量转成普通 Python 浮点数，避免把整个张量图留在内存里）。

以上面 `(2, 6)` 的 `labels` 为例，核对 `batch["labels"][:, 1:]` 的计数：

```text
labels[:, 1:] = [[-100,   40, 151645, -100,   -100],   -> 第 0 行有效 2 个
                 [-100, -100,     40,   50, 151645]]   -> 第 1 行有效 3 个
valid_tokens = 2 + 3 = 5
```

`loss * valid_tokens` 还原出这 5 个 token 的总交叉熵，全部 batch 累加完再除以 `max(total_tokens, 1)`（防除零），严格等于全验证集所有有效监督 token 的真实平均交叉熵。

---

### 4. 训练流程函数

#### `set_seed` / `build_dataloaders`

```python
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_dataloaders(tokenizer):
    train_data = encode_jsonl(TRAIN_FILE, tokenizer)
    val_data = encode_jsonl(VAL_FILE, tokenizer)
    collate = lambda batch: collate_batch(batch, tokenizer.pad_token_id)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate)
    return train_loader, val_loader
```

- `set_seed` 同时锁住 Python 标准库、PyTorch CPU 和 GPU 随机数生成器，保证每次跑实验时数据打乱顺序、`lora_a` 随机初始化和 Dropout 掩码一致。
- `build_dataloaders` 中，`train_loader` 开启 `shuffle=True` 每轮打乱样本顺序（防止模型记住固定出题顺序），2,801 条样本按 `BATCH_SIZE = 2` 分成 `1,401` 个微批；`val_loader` 关闭打乱，且因为验证不存反向激活值，显存宽裕，直接把批大小翻倍为 `4`（分成 `51` 批）加快验证速度。

#### `build_lora_model`（分 2 段）

**第 1 段：加载基座、注入 LoRA、配置梯度检查点**

```python
def build_lora_model(device, base_dtype):
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=base_dtype, local_files_only=True).to(device)
    model.config.use_cache = False

    injected = inject_lora(model)
    if GRADIENT_CHECKPOINTING:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
```

- `local_files_only=True` 强制只读本地目录 `models/Qwen3-1.7B`，不联网访问 HuggingFace。
- `model.config.use_cache = False` 关闭推理用的 KV Cache（训练时整句并行计算，不需要缓存历史键值，开着还会和梯度检查点冲突）。
- 调用 `inject_lora` 替换 196 层后，按 3.2 节原理：先调用 `enable_input_require_grads()` 给词嵌入输出强制挂上梯度标志，再调用 `gradient_checkpointing_enable()` 开启梯度检查点，否则反向链条会在第一层检查点处断开。

**第 2 段：收集可训练参数并打印占比**

```python
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in trainable_params)
    print(
        f"已注入 {injected} 层 LoRA | 可训练参数: {trainable_num:,} / {total_params:,} "
        f"({trainable_num / total_params:.2%})",
        flush=True,
    )
    return model, trainable_params
```

`p.numel()` 返回单个张量的元素总数。这里过滤出 392 个 `requires_grad=True` 的张量放进 `trainable_params`，后面只把这份小列表传给 `AdamW` 优化器，避免为 17 亿冻结参数分配无用动量显存。

#### `run_epoch`（分 4 段）

`run_epoch` 跑完整一轮训练集（1 个 epoch），通过共享字典 `state` 在多轮之间接力维护总步数 `step`、历史最低验证损失 `best_val_loss`、最优权重快照 `best_weights` 和日志列表 `logs`。

**第 1 段：准备 epoch 状态、计算累积窗口分母**

```python
def run_epoch(model, train_loader, val_loader, trainable_params, optimizer, scheduler, device, epoch, total_steps, state):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(train_loader)
    loss_sum = 0.0
    micro_count = 0

    bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for idx, batch in enumerate(bar, 1):
        remaining = num_batches - ((idx - 1) // GRAD_ACCUM_STEPS) * GRAD_ACCUM_STEPS
        accum_denom = min(GRAD_ACCUM_STEPS, remaining)
```

- `optimizer.zero_grad(set_to_none=True)` 在开跑前先清零梯度；`set_to_none=True` 直接把 `.grad` 设为 `None` 而不是填 0 张量，能略微省一点显存并提速。
- `tqdm` 在终端画出实时进度条。
- 关键的两行在计算式 (10) 的精确分母 `accum_denom`（以 `num_batches = 1401`、`GRAD_ACCUM_STEPS = 8` 举例）：
  - 当 `idx = 1..8`：`((idx - 1) // 8) * 8 = 0`（当前窗口起点），剩余微批 `remaining = 1401 - 0 = 1401`，取 `min(8, 1401) = 8`；
  - 当 `idx = 1393..1400`：当前窗口起点 `1392`，`remaining = 9`，取 `min(8, 9) = 8`；
  - 当 `idx = 1401`（epoch 最后一个零头微批）：当前窗口起点 `1400`，`remaining = 1`，取 `min(8, 1) = 1`，避免把最后一个微批的梯度错缩小成 $1/8$。

**第 2 段：前向算损失、缩放反传、累积判断**

```python
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(**batch).loss
        (loss / accum_denom).backward()

        loss_sum += loss.item()
        micro_count += 1
        if idx % GRAD_ACCUM_STEPS != 0 and idx != num_batches:
            continue
```

PyTorch 的 `.backward()` 不会覆盖上一次的梯度，而是自动**累加**进每个参数的 `.grad`。因此先除以 `accum_denom` 再反传，连续跑完窗口内全部微批后，`.grad` 里存的恰好是这一批等效大 batch 的平均梯度（式 (10)）。`if` 判断：既没凑满 8 个微批、又不是最后一个微批时，直接 `continue` 读下一微批，先不更新权重。

**第 3 段：梯度裁剪、参数更新、学习率推进**

```python
        torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
```

凑满一个累积窗口后，连续四步完成一次有效更新：
1. `clip_grad_norm_` 实现式 (11)，把 392 个低秩张量的全局梯度 L2 范数限在 `1.0` 以内；
2. `optimizer.step()` 由 AdamW 根据当前梯度、一阶/二阶动量和权重衰减更新参数；
3. `scheduler.step()` 把学习率推进到式 (12) 的下一步；
4. `zero_grad(set_to_none=True)` 立刻清掉本轮梯度，准备下一窗口的累积。

**第 4 段：记录训练日志、周期验证并刷新最优快照**

```python
        state["step"] += 1
        step = state["step"]
        train_loss = loss_sum / micro_count
        loss_sum = 0.0
        micro_count = 0
        lr = scheduler.get_last_lr()[0]
        bar.set_postfix(step=step, loss=f"{train_loss:.4f}", lr=f"{lr:.2e}")

        if step % LOG_EVERY_STEPS == 0 or step == total_steps:
            state["logs"].append({"step": step, "epoch": epoch, "train_loss": round(train_loss, 4), "lr": round(lr, 8)})

        if step % EVAL_EVERY_STEPS == 0 or step == total_steps:
            val_loss = evaluate_loss(model, val_loader, device)
            state["logs"].append({"step": step, "epoch": epoch, "val_loss": round(val_loss, 4)})
            tag = ""
            if val_loss < state["best_val_loss"]:
                state["best_val_loss"] = val_loss
                state["best_weights"] = get_lora_weights(model)
                tag = " *best*"
            print(f"\n[step {step}/{total_steps}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f}{tag}", flush=True)
```

- `train_loss = loss_sum / micro_count` 算出刚结束这个窗口的平均训练损失，并更新进度条右侧显示。
- 每 10 步记一条训练指标到 `state["logs"]`；每 50 步以及最后一步调用 `evaluate_loss` 按式 (4) 测一次验证集。一旦 `val_loss` 创下新低，就刷新 `best_val_loss` 并拷贝一份权重快照存到 CPU，在日志里标上 `*best*`。

#### `save_results`

```python
def save_results(model, tokenizer, best_weights, logs):
    set_lora_weights(model, best_weights)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, ADAPTER_DIR / "lora_adapter.pt")
    (ADAPTER_DIR / "train_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存轻量 LoRA 适配器 -> {ADAPTER_DIR}", flush=True)

    if SAVE_MERGED_MODEL:
        model.eval()
        merged = merge_lora(model)
        model.config.use_cache = True
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"已合并 {merged} 层并导出完整模型 -> {OUTPUT_DIR}", flush=True)
```

训练全部结束后收尾：
1. 先用 `set_lora_weights` 把模型参数回滚到验证损失最低的那个状态；
2. 建目录（`parents=True, exist_ok=True` 表示自动建父目录且目录已存在时不报错），保存 67 MB 的轻量适配器 `lora_adapter.pt` 和人类可读的 `train_log.json`；
3. 如果开启合并导出：切 `eval()` 关 Dropout → 调用 `merge_lora` 按式 (9) 合并 196 层 → 把 `use_cache` 改回 `True`（恢复推理加速）→ 以 `.safetensors` 安全格式保存完整权重和分词器文件，之后评测脚本直接指向 `OUTPUT_DIR` 即可推理。

#### `train`（分 3 段）

**第 1 段：固定种子、防泄露核查、选设备精度、载入分词器**

```python
def train():
    set_seed(SEED)
    if CHECK_OVERLAP:
        check_files([TRAIN_FILE, VAL_FILE])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device == "cuda" else torch.float32
    )
    print(f"设备: {device} | 基座精度: {base_dtype}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
```

开训前先自动调用 `check_files` 防止测试集混入训练；根据显卡能力自动优先选 BF16（RTX 30/40 系列均支持），老显卡退回 FP16，无显卡退回 CPU FP32；若某些分词器未设填充符，则借用 `eos_token` 兜底。

**第 2 段：构建数据、模型、优化器、学习率调度**

```python
    train_loader, val_loader = build_dataloaders(tokenizer)
    model, trainable_params = build_lora_model(device, base_dtype)

    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
```

按默认超参算出的真实步数代入式 (12)：
- 每轮微批数 `len(train_loader) = 1401`，每 8 个微批更新一次，向上取整 `math.ceil(1401 / 8) = 176` 步/轮，2 轮共 `total_steps = 352` 步；
- 预热步数 `warmup_steps = max(1, int(352 * 0.05)) = 17` 步（前 17 步从 0 线性升到 `1e-4`，第 18~352 步余弦平滑降到 0）。

**第 3 段：测第 0 步基线、循环训练、保存导出**

```python
    init_val = evaluate_loss(model, val_loader, device)
    state = {
        "step": 0,
        "best_val_loss": init_val,
        "best_weights": get_lora_weights(model),
        "logs": [{"step": 0, "val_loss": round(init_val, 4)}],
    }
    print(f"[step 0] 初始验证集 loss = {init_val:.4f}", flush=True)

    start_time = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        run_epoch(model, train_loader, val_loader, trainable_params, optimizer, scheduler, device, epoch, total_steps, state)

    print(f"训练完成，耗时 {(perf_counter() - start_time) / 60:.2f} 分钟，最佳验证集 loss = {state['best_val_loss']:.4f}", flush=True)
    save_results(model, tokenizer, state["best_weights"], state["logs"])
```

训练开始前先测一次未更新时的初始验证损失（本实验测得 `2.4455`），记作 `step 0` 写入 `state`，作为后续对比基线；然后用高精度计时器 `perf_counter()` 计时，跑完 2 轮调用 `save_results`。

---

## 二、`check_overlap.py`

这个脚本在训练前做“考题防泄露”安检，确保训练集中没有把评测题原样或轻微改写后塞进去。

### 1. `normalize` / `reserved`

```python
def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())

def reserved():
    blocked = {}
    for case in read_cases("smoke") + read_cases("full"):
        blocked[case["id"]] = normalize(case["prompt"])
        for file_path in FILENAME_RE.findall(case["prompt"]):
            blocked[file_path] = normalize(file_path)

    legacy = ROOT / "data/smoke/cases.jsonl"
    if legacy.exists():
        for line in legacy.read_text(encoding="utf-8").splitlines():
            if line.strip():
                case = json.loads(line)
                blocked[case["id"]] = normalize(case["prompt"])
    return blocked
```

- `normalize` 把一段文本“洗干净”：`NFKC` 把全角数字/英文统一成半角（如 `Ａ` → `A`），`.casefold()` 比 `.lower()` 更彻底地统一大小写，最后只留字母和数字（`ch.isalnum()`），把所有空格、逗号、句号全删掉。
  - 例如 `"请输出 app.log 中包含 ERROR 的所有行。"` 洗完变成 `"请输出applog中包含error的所有行"`；
  - 正则 `FILENAME_RE` 从题面抽出 `"app.log"`，洗完变成 `"applog"` 一并放进黑名单字典 `blocked`。
- `reserved()` 遍历 25 道快速题、500 道正式题以及历史旧题库，把全部题面和文件名收进 `blocked` 返回。常见命令名（如 `grep`、`awk`）和工具名 `bash` 不带扩展名，不会被误拦。

### 2. `check_record` / `check_files`

```python
def check_record(record, blocked):
    if not isinstance(record, dict):
        raise TypeError("每行必须是一个 JSON 对象")

    prompt = record.get("prompt", record.get("messages"))
    if isinstance(prompt, list):
        users = [m.get("content") for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
    else:
        users = [prompt]
    if not users or not all(isinstance(u, str) and normalize(u) for u in users):
        raise ValueError("需要非空 prompt 或包含 user 文本的对话列表")

    text = normalize(json.dumps(record, ensure_ascii=False))
    return [label for label, key in blocked.items() if key in text]
```

```python
def check_files(files):
    blocked = reserved()
    for path in files:
        count = 0
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    hits = check_record(json.loads(line), blocked)
                except (ValueError, TypeError) as exc:
                    raise SystemExit(f"{path}:{line_no} {exc}") from exc
                if hits:
                    raise SystemExit(f"{path}:{line_no} 命中测试保留项 {', '.join(hits)}")
                count += 1
        if count == 0:
            raise SystemExit(f"{path} 为空")
        print(f"{path} 通过，共 {count} 条")
```

- `check_record` 先兼容两种数据格式（带 `prompt` 字符串的简单格式，或带 `messages` 对话列表的 SFT 格式），确认至少有一条非空的用户输入。随后把**整条样本**序列化成字符串再调用 `normalize`，逐一检查黑名单里的键是否作为子串出现在样本里——这样哪怕测试文件名藏在 `assistant` 的命令里也能抓出来。
- `check_files` 先调用一次 `reserved()` 建好黑名单，再逐文件逐行扫描。一旦格式损坏、命中黑名单或遇到空文件，立刻抛出带文件路径和行号的 `SystemExit` 终止程序。
