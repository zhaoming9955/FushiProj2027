# 第 7 章　准备偏好对，训练第二个适配器

[上一章](06-merge.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](08-score.md)

SFT 给出正确示范。直接偏好优化（DPO）则在同一个请求后放两份回答，标出更合适的 `chosen` 和较差的 `rejected`。有时差别是模型擅自猜了部门，有时只是一对引号。

## 7.1 看懂偏好对长什么样

在 VS Code 里打开 [dpo_train.jsonl 第 8 行](../data/dpo_train.jsonl#L8)，启用“查看 → 自动换行”，查找 `amount`。同一笔 250 美元的换汇请求，`chosen` 写成数字 `250`，`rejected` 写成字符串 `"250"`。引号让参数的类型变了。

`prompt` 只存一次，正负回答都接在它后面。顺带提醒，JSON Schema 的 `number` 允许 `250.0`，所以不能靠有没有小数点判断金额合法与否。

下面示范把第 6 章采样到的孙洁错例（`mine-2`）整理成一条标准 DPO 偏好对（脚本只在终端打印，不会改写训练集）：

<details>
<summary>可选 · 把采样错例整理成偏好对</summary>

```powershell
@'
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
from common import loads
from score import parse
rows = map(loads, Path("records/mine.jsonl").read_text(encoding="utf8").splitlines())
r = next(x for x in rows if x["id"] == "mine-2" and x["sample"] == 0)
call = parse(r["turns"][0]["text"])[0]
assert call["name"] == "search_contacts"
pair = {
    "prompt": [{"role":"user", "content":r["gold"]["prompt"]}],
    "chosen": [{"role":"assistant", "content":"孙洁的邮箱是什么？也可以告诉我她在哪个部门。"}],
    "rejected": [{"role":"assistant", "content":"",
                  "tool_calls":[{"type":"function","function":call}]}]
}
print(json.dumps(pair, ensure_ascii=False))
'@ | & $py -
```

</details>

如果换成你自己的采样文件，运行前确认选中的那一条确实是“猜部门”的错例。另外，因为 `check_data()` 把采样集单列为一组防泄露，日后若在副本中把孙洁这条正式并入 `dpo_train.jsonl`，要同步把它从 `data/mine.jsonl` 移出，并更新单测里的预期条数；测试集则始终保持独立。

## 7.2 训练与保存第二个 LoRA

在资源管理器里核对实验目录下的 `merged/config.json`。重新打开终端后，按[第 1 章](01-setup.md#shell)恢复变量，保持 `$run` 与合并时一致。

<details>
<summary>单卡实验 · 训练两步并重新评测</summary>

```powershell
& $py src/train.py dpo --out $run --steps 2
& $py src/evaluate.py dpo --out $run
```

</details>

跑完后 `$run/dpo/` 保存的是第二个适配器，`$run/dpo.jsonl` 是十道题的新回答。以后重载推理时必须保留 `$run/merged/`——如果直接把 `dpo/` 挂回最初的原始 Qwen3，会漏掉整个 SFT 阶段学到的改动。

### 从偏好对读懂 DPO 损失

DPO 不再单独训练奖励模型，而是直接用“当前策略模型 $\pi$ 相对于参考模型 $\pi_{\text{ref}}$（也就是合并后的 SFT 模型）的对数概率变化量”来定义隐式奖励，并构造奖励边际 $M$：

$$M = \beta \left[ \left(\log \pi(y_+) - \log \pi_{\text{ref}}(y_+)\right) - \left(\log \pi(y_-) - \log \pi_{\text{ref}}(y_-)\right) \right]$$

其中 `loss_type="sigmoid"` 优化的是 $-\log \sigma(M)$，它的梯度权重恰好是 $\sigma(-M)$：

![DPO 损失函数与梯度权重](../figures/07-dpo-loss.svg)

图中的横轴表示相对参考模型的偏好变化。
- **初始损失为什么接近 `0.6931`**：刚挂上零初始化的新 LoRA 时，$\pi = \pi_{\text{ref}}$，代入上式得 $M = 0$，于是 $-\log \sigma(0) = \ln 2 \approx 0.6931$。
- **缩放系数。** 脚本取 $\beta = 0.15$。它把两项对数概率变化之差缩放成 $M$。例如，差值为 2 时，$M = 0.3$。
- **怎样读梯度。** 损失对 $M$ 的导数是 $-\sigma(-M)$。当 $M=0$ 时，导数的绝对值为 0.5。$M$ 越负，这个值越接近 1。$M$ 越正，它越接近 0。这里比较的是相对参考模型的变化，正例的原始概率仍然可能低于负例。

<a id="common-preferences"></a>

### `preferences()`　让两条回答共享同一段提示

[src/common.py · 171–185 行](../src/common.py#L171-L185)

```python
def preferences(tok, split):
    rows = []
    for r in read(split):
        p, pos, a, b = split_turn(tok, r["prompt"], r["chosen"][0])
        q, neg, c, d = split_turn(tok, r["prompt"], r["rejected"][0])
        if p != q or a != c or b == d:
            raise ValueError("偏好对前缀不一致，或正负例分词后相同")
        rows.append(
            {
                "prompt": p,
                "chosen": pos.removesuffix(tok.eos_token),
                "rejected": neg.removesuffix(tok.eos_token),
            }
        )
    return rows
```

对每条偏好对分别调用两次 [split_turn()](04-mask.md#common-split-turn)，核对两边的提示文本与提示 ID 完全一致、且正负例分词后确实不同。之所以渲染成 `prompt / chosen / rejected` 三段纯文本再交由 `Dataset.from_list()` 构造数据集，是因为 `datasets` 底层基于 PyArrow 表格，要求嵌套字典结构统一——如果把不同工具各自不同的 `arguments` 原始字典直接放进同一列，PyArrow 会做跨行字段合并、填出大量 `null` 甚至报类型冲突。

还要留意末尾的 `removesuffix(tok.eos_token)`：本项目固定的 TRL 0.24.0 会在 DPO 内部再补一次结束符，这里移除模板自带的那个，避免出现两个连续结束符（SFT 分支不需要这一步，那里必须保留真实结束符）。

<a id="train-build-dpo"></a>

### `build_dpo()`　告诉训练器哪个模型作参考

[src/train.py · 197–218 行](../src/train.py#L197-L218)

```python
def build_dpo(model, cfg, opts, tok):
    config = DPOConfig(
        **opts,
        beta=0.15,
        max_length=LIMIT,
        max_prompt_length=None,
        max_completion_length=None,
        loss_type="sigmoid",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        peft_config=cfg,
        args=config,
        processing_class=tok,
        train_dataset=Dataset.from_list(preferences(tok, "dpo_train")),
        eval_dataset=Dataset.from_list(preferences(tok, "dpo_val")),
    )
    for split in (trainer.train_dataset, trainer.eval_dataset):
        for row in split:
            check_pair_ids(row, tok.eos_token_id)
    return trainer
```

这里传入的 `model` 来自 `merged/`，再通过 `peft_config` 挂上新的 LoRA。把 `ref_model` 设为 `None` 后，TRL 计算参考概率时会临时关闭这份新适配器，直接拿底座 `merged/` 当参考模型——前向计算照样要做，但省下了在显存里常驻第二份完整权重的开销。这也解释了为什么第 6 章要合并 SFT：如果不合并，关闭适配器就会退回未经微调的原始 Qwen3，参考对象就全错了。

共用的 [training_options()](05-sft.md#train-training-options) 会自动把 DPO 学习率降到 `1e-5`（比 SFT 低一个数量级）。构造好 `DPOTrainer` 后，函数立刻复查一次 TRL 实际分词出的训练与验证集，再交给 [fit()](05-sft.md#train-fit)。

<a id="train-check-pair-ids"></a>

### `check_pair_ids()`　在训练器实际分词后再查一次

[src/train.py · 186–194 行](../src/train.py#L186-L194)

```python
def check_pair_ids(row, eos):
    pos, neg = row["chosen_input_ids"], row["rejected_input_ids"]
    if pos == neg:
        raise ValueError("TRL 处理后正负例相同")
    for reply in (pos, neg):
        if len(reply) < 2 or reply[-1] != eos or reply[-2] == eos:
            raise ValueError("偏好回答为空或结束符错误")
        if len(row["prompt_input_ids"]) + len(reply) > LIMIT:
            raise ValueError("偏好样本超长")
```

这一道复查专门盯住 TRL 内部加工后的 ID 序列：正负例不能变同，任一边都必须有正文且末尾**恰好只有一个**结束符（`reply[-1] == eos` 且 `reply[-2] != eos`），拼接提示后总长也不能越界。若换了 TRL 版本在这里报错，可打印 `row["chosen_input_ids"][-4:]` 和负例末尾排查是否重复套了模板或双加了 EOS。

## 7.3 怎么读训练日志与曲线

![DPO 训练曲线示意](../figures/05-curves.svg)

图 5 是多步训练的示意图。课堂记录只有两步更新，无法据此推断长期走势。可以在项目目录展开 `runs/demo/logs`，确认 `sft` 和 `dpo` 分开保存。自定义实验目录时，将下方命令中的 `runs/demo` 换成实际路径。

<details>
<summary>可选 · 在项目目录打开 PowerShell，启动 TensorBoard</summary>

```powershell
& .\.venv\Scripts\tensorboard.exe --logdir "runs/demo/logs"
```

</details>

用浏览器打开终端显示的本地地址，选择 Scalars 面板对照下表。看完后回到终端按 Ctrl+C 结束服务。

| 关键指标 | 读法与注意点 |
| --- | --- |
| `loss` 初始约 `0.6931` | 正常现象，对应新适配器零增量时的 $M = 0$（$\ln 2 \approx 0.6931$） |
| `rewards/margins` 初始为 `0` | 仅表示正负例相对参考模型的变化量相同，不代表原模型对两者的初始概率一样 |
| `rewards/accuracies` 初始为 `0` | 差值为 0 打平时不计正例获胜，不是初始化故障 |
| `logps/chosen` 与 `logps/rejected` 同降 | 常见异常（图 5 右图红虚线）：即使边际 $M$ 仍在拉大、损失在降，正例生成概率本身也在掉，此时应检查学习率、`beta` 和样本截断 |

## 7.4 从错题出发扩充数据

![扩充训练数据分配示意](../figures/04-data.svg)

两步 DPO 只用到 16 对偏好样本中的 4 对。精简训练集也没有覆盖缺少主题、发送失败、同名联系人和查无此人这四类情形。图中 2,000 条示范和 800 对偏好样本是一种扩充方案，随附训练数据只有 32 条示范和 16 对偏好样本。

可选实验有两种。研究训练时长时，固定数据，去掉 `--steps 2`，分别训练 1 轮、3 轮。研究数据覆盖时，固定训练轮数，从独立采样集里收集模型猜错部门、误选同名联系人的例子。两类实验分开记，避免把结果变化都归给 DPO。

扩充时务必按**场景与请求模板**切分训练、验证、采样和测试集，再在各自集合内部改写表达。如果只是把同一句模板换个人名或金额塞进测试集，高分只能说明模型背住了近似句式，正式评估请另留一组从未参与挑错或调参的独立题目。

---

[上一章](06-merge.md)　·　[课程目录](../README.md)　·　[函数索引](../函数索引.md)　·　[下一章](08-score.md)
