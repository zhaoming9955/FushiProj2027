# 01 · `config.py` 精读：用 `@dataclass` 管好超参与参数量估算

对应代码：[src/config.py](../src/config.py)

## 一、文件功能概述
完成 Proj 1 后，我们已经能写出定长滑窗 MLP 语言模型；但进入 Proj 2 的 Transformer 架构后，模型涉及层数、头数、隐藏维、上下文长度、位置编码模式、归一化类型等近 10 个超参数，而且这些超参数要在注意力层、解码器组装、训练循环、权重保存与推理加载 5 个文件中处处对齐。如果继续散落在各处传参，极易出现“训练时 6 层、推理时写成 4 层”的低级错位。

`config.py` 用 Python 标准库的 `@dataclass` 把所有架构超参打包成一个自检对象 `GPTConfig`，并顺手提供**不变量校验**和**理论参数量公式估算**。

以本项目默认 17.6M 档位为例，输入一个配置对象：

```python
GPTConfig(vocab_size=50257, block_size=256, n_layer=6, n_head=4, n_embd=256, arch_mode="gpt2")
```

经过 `config.py` 校验与计算后，立刻得到：
* 自动推导的单头维度：`head_dim = 256 // 4 = 64`（$\sqrt{d_k} = 8$）；
* 精确的理论参数分布：词表共享嵌入 `12.87M` + 位置嵌入 `0.07M` + 6 层主体 `4.72M` = **`17.65M`**。

本文件与上下游的分工：
1. `config.py`：定义唯一权威配置对象，防止非法超参组合进入模型构建；
2. `attention.py` / `model.py`：直接读取 `config.n_head`、`config.head_dim`、`config.arch_mode` 组装网络；
3. `train.py` / `generate.py`：通过 `config.to_dict()` 随权重落盘，加载推理时用 `GPTConfig.from_dict()` 100% 还原结构。

---

## 二、各部件及其功能

### 1. `@dataclass class GPTConfig` 与 `__post_init__`
`@dataclass` 是 Python 3.7+ 引入的语法糖（本阶段新解锁），能自动为类生成 `__init__`、`__repr__` 和相等比较 `__eq__`，等价于 C/C++ 里带默认值的配置结构体。

| 字段 | 默认值 | 含义与设计考量 |
| --- | ---: | --- |
| `vocab_size` | `50257` | `tiktoken` 的 `gpt2` BPE 词表大小（含 `<\|endoftext\|>=50256`） |
| `block_size` | `256` | 最大上下文窗口长度 $T$（覆盖 TinyStories 均长 ~198 tokens 的完整篇幅） |
| `n_layer` | `6` | Transformer Block 堆叠层数 $L$ |
| `n_head` | `4` | 多头自注意力的头数 $n_h$ |
| `n_embd` | `256` | 隐藏向量维度 $C$（即论文里的 $d_{\text{model}}$） |
| `dropout` | `0.1` | 抑制 158 万 token 规模语料上的过拟合 |
| `bias` | `False` | 关闭线性层与归一化偏置，对齐 LLaMA / Qwen 现代极简设计 |
| `arch_mode` | `"gpt2"` | `"gpt2"`（绝对位置编码 + LayerNorm）或 `"modern"`（RoPE + RMSNorm） |

**为什么必须写 `__post_init__`？**
`@dataclass` 在 `__init__` 赋值结束后会自动调用 `__post_init__`。这里把三个常见踩坑前置拦截：
* `n_embd % n_head != 0`：多头拆分要把维度 $C$ 均分给 $n_h$ 个头，除不尽会直接导致 `.view()` 崩溃；
* `arch_mode == "modern"` 且 `head_dim % 2 != 0`：RoPE 需要把每个头的维度两两配对做二维平面旋转，奇数维度无法配对；
* `dropout` 不在 `[0, 1)` 区间内：漏检会造成无意义的静默配置错误。

### 2. `build_preset_config()` 与 `estimate_params()`
* `build_preset_config(preset, arch_mode)` 预置了 **`17m`（默认，6L/4H/256D）** 与 **`30m`（进阶，6L/6H/384D）** 两个档位，两者单头维度均为 `64`，方便单卡 8G/16G/24G GPU 灵活切换。
* `estimate_params(config)` 逐项累加权重共享后的理论参数量，并与大模型领域最经典的经验公式 **$12 L d^2 + V d$** 对比：

| 模块 | 参数量公式（`bias=False`） | 默认 17M 档位数值（`gpt2`） | 默认 17M 档位数值（`modern`） |
| --- | --- | ---: | ---: |
| 词嵌入 `wte`（与 `lm_head` 共享） | $V \cdot d$ | 12,865,792 | 12,865,792 |
| 绝对位置嵌入 `wpe` | $T \cdot d$（`modern` 为 0） | 65,536 | 0 |
| 每层 Attention（`q/k/v/o_proj`） | $4 d^2$ | 262,144 / 层 | 262,144 / 层 |
| 每层 MLP（`fc_up` $d\to 4d$ + `fc_down` $4d\to d$） | $8 d^2$ | 524,288 / 层 | 524,288 / 层 |
| 6 层 Block（含 12 个 Norm）+ `final_norm` | $L(12 d^2 + 2 d) + d$ | 4,721,920 | 4,721,920 |
| **精确总参数量** | — | **17,653,248 (17.65M)** | **17,587,712 (17.59M)** |
| **经验公式 $12 L d^2 + V d$** | $6 \times 12 \times 256^2 + 50257 \times 256$ | **17,584,384 (17.58M)** | **17,584,384 (17.58M)** |

可以看到，经验公式 $12 L d^2 + V d$ 与精确总参数量的误差不到 **0.4%**！

### 3. 文件末尾冒烟自测
运行 `python -m src.config`，验证了三个断言：
1. `gpt2` 与 `modern` 两种预设的 `head_dim == 64` 且总参数量与经验公式比值落在 `[0.99, 1.02]`；
2. 故意传入 `GPTConfig(n_embd=250, n_head=4)` 确认触发 `ValueError`；
3. `to_dict()` 与 `from_dict()` 序列化往返结果完全相等。

---

## 三、设计思考与延伸
细心的同学会发现，在 17.6M 参数里，**词表嵌入 `wte` 占了 12.87M（约 73%）**，而 6 层 Transformer 主体只占 **4.72M（约 27%）**。这是因为 `gpt2` 词表高达 50,257 个 token，在小模型维度 `d=256` 下 $V \cdot d$ 占大头；但随着模型按比例放大到 **Proj 3 的 Qwen2.5-7B**（$d = 3584, L = 28$），$12 L d^2$ 会随 $d^2$ 平方级暴涨至数十亿，Embedding 占比反而缩小到不足 10%。这正是为什么面试官常考 **$12 L d^2$** 经验公式。
