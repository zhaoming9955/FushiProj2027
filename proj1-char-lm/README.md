# Proj 1｜从 Bigram 到 MLP 的字符级语言模型

用 TinyShakespeare 的英文剧本训练一个字符级语言模型。沿用 Proj 0 的字符编号、Embedding 和交叉熵，从相邻字符的计数入手，再用神经网络做同一道题。语料只含 ASCII 字符，参考实验在 CPU 上十几秒就能跑完。

这份独立讲义按 Day 10–14 安排，5 天共 25 小时。参加训练营的同学按首页的 Day 8–10 进度走，共 12 小时。[逐文件开发地图](DEVELOPMENT.md)列出了每个文件的输入、输出和测试方法。

讲义在 `docs/`，参考实现在 `src/`，9 项手算测试在 `tests/`，参考权重和生成样本在 `reference/`。

## 从单次预测到逐字生成

Proj 0 给四个科目打分，Proj 1 给每个可能接在后面的字符打分。参考 MLP 每次读最近 16 个字符，开头不够 16 个就用起始符从左边补齐。看第 10 条样本，模型写出 `ROMEO` 后抽到了冒号。窗口右移一格，模型读到 `ROMEO:`，接着生成换行符。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/03-model-1.svg#still">
  <img width="100%" src="../assets/progression/03-model-1.svg" alt="模型在 ROMEO 后生成冒号，再把冒号接回输入，接着生成换行符。">
</picture>

参考 MLP 把 16 个 32 维向量拼成 512 个数，经过 128 维隐藏层、批归一化和 tanh 激活，给词表中的 67 个符号打分。采样时会排除起始符，抽到结束符或达到长度上限就停止。

Bigram 只看前一个字符。图里截取了它和 MLP 各自第 10 条样本的前六个字符。两次生成都从空白开始，采样温度为 `0.8`。

图里的六个字符只是样本开头，困惑度（PPL）用整个验证集计算。用同一份数据和词表比较时，PPL 越低，说明模型总体上给原文中实际出现的字符分配了更高的概率。

<picture>
  <source media="(max-width: 720px) and (prefers-reduced-motion: reduce)" srcset="../assets/progression/04-result-1-mobile.svg#still">
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/04-result-1.svg#still">
  <source media="(max-width: 720px)" srcset="../assets/progression/04-result-1-mobile.svg">
  <img width="100%" src="../assets/progression/04-result-1.svg" alt="第 10 条样本的开头。Bigram 生成 DOLAgr，验证集 PPL 为 11.65。MLP 生成 ROMEO:，验证集 PPL 为 6.83。">
</picture>

这条样本有角色名、冒号和换行，台词却以 `Ofoul` 开头，写到长度上限就被截断了。参考 MLP 生成的 20 条样本里，有 3 条符合对白格式并自然结束。

<a id="calculation"></a>

### 从相邻字符的次数算出概率

Proj 0 把整个题干归到一科。这里把每一对相邻字符都当成一道预测题。假设词表只有 0 和 1，跟在 0 后面的字符依次是 0、1、1。给两种后继各补一次计数，五格中有三格属于 1。下一步抽到 1 的概率就是 0.6。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/12-bigram.svg#still">
  <img width="100%" src="../assets/progression/12-bigram.svg" alt="0 后面出现一次 0、两次 1。每格加一后，两个后继的概率分别是 2/5 和 3/5。">
</picture>

[对照本节讲义](docs/02_bigram_count.md) · [下一段 · 只计算最新一行注意力](../proj2-minigpt/README.md#calculation)

## 本地交互演示

安装依赖后可直接体验仓库附带的 `reference/mlp/model.pt`。运行 `python -m src.mlp_lm` 后，页面优先读取你训练的 `runs/mlp/model.pt`。

在本项目目录激活虚拟环境，运行 `python demo.py`，浏览器会自动打开本机页面。输入英文开头，调整温度、续写长度和随机种子，点「续写剧本」。保留种子、改变温度，观察拼写与对白格式的变化。

![项目交互演示截图](demo.png)

页面共用仓库根目录的 [demo_ui](../demo_ui/)，请保留该目录。运行时保持终端开启，按 Ctrl+C 停止。若新增权重，重启演示即可。端口占用时可用 `python demo.py --port 0` 自动选择空闲端口。

## 第一次运行（统一使用本地 `.venv`）

1. 从 [Python 官网](https://www.python.org/downloads/windows/) 安装 64 位 Python 3.12 或 3.13。在项目根目录 `proj1-char-lm/` 打开终端，创建并激活本项目的 `.venv` 虚拟环境：

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   python -c "import torch, matplotlib; print(torch.__version__, matplotlib.__version__)"
   ```

   **macOS / Linux：**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -c "import torch, matplotlib; print(torch.__version__, matplotlib.__version__)"
   ```

   > 若 PowerShell 执行 `.\.venv\Scripts\Activate.ps1` 提示“禁止运行脚本”，可运行一次 `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser`；也可以不激活环境，直接把下文所有 `python` 替换为 `.\.venv\Scripts\python.exe`。

2. 用随项目附带的参考模型续写一段剧本对白。`--prefix` 指定开头，命令行会以 `"ROMEO:"` 开头续写：

   ```powershell
   python -m src.app --prefix "ROMEO:"
   ```

训练默认用 CPU（十余秒即可完成 3,600 步）。如已安装 CUDA 版 PyTorch，也可给 MLP 加 `--device cuda`。

## 逐文件精读讲义

除 [逐文件开发地图](DEVELOPMENT.md) 与 [Day 11 白板推导](BIGRAM_MATH.md) 外，`docs/` 目录按开发顺序为每个代码文件提供了逐部件精读与避坑笔记：

| 阶段 | 对应代码 | 逐文件精读讲义 | 核心看点 |
| --- | --- | --- | --- |
| Day 10 | [src/lm_data.py](src/lm_data.py) | [docs/01_lm_data.md](docs/01_lm_data.md) | 整段 8:1:1 划分、防泄漏词表、不跨段滑窗、`bincount` 计数与温度采样 |
| Day 10 | [src/bigram_count.py](src/bigram_count.py) | [docs/02_bigram_count.md](docs/02_bigram_count.md) | 加法平滑、平均 NLL / PPL、纯 ASCII 转移热力图与 0/20 成形原因分析 |
| Day 11 | [src/bigram_nn.py](src/bigram_nn.py) | [docs/03_bigram_nn.md](docs/03_bigram_nn.md) | 3×3 小表 SGD 收敛、解析权重与 `Embedding` 省内存等价核对 |
| Day 12–13 | [src/mlp_lm.py](src/mlp_lm.py) | [docs/04_mlp_lm.md](docs/04_mlp_lm.md) | Bengio 风格 MLP、输出层 0.01 缩放、BatchNorm、`deepcopy` 选优与原子保存 |
| Day 14 | [src/app.py](src/app.py) | [docs/05_app.md](docs/05_app.md) | Checkpoint 恢复、OOV 前缀处理与终端交互续写 |
| 全程自检 | [tests/test_project.py](tests/test_project.py) | [docs/06_tests.md](docs/06_tests.md) | 9 项纯 ASCII 手算单元测试全景速查与常见隐蔽 Bug 排雷 |

## Day 10–14 开发安排

每天讲授约 90 分钟，动手约 210 分钟。`runs/` 是学生本地实验目录，运行对应命令时自动创建。

| 日期 | 讲授 90 分钟 | 动手 210 分钟与当天验收 |
| --- | --- | --- |
| **Day 10** | 链式法则、条件概率、字符级 Bigram、加法平滑与按概率抽样 | 45 分钟手算短句的窗口和转移，105 分钟依次完成 `src/lm_data.py` 与 `src/bigram_count.py`，60 分钟看热力图和第一批生成文本。能指出亮色格子的两个轴。 |
| **Day 11** | One-hot、无偏置 Linear、softmax 与 NLL。按[白板讲义](BIGRAM_MATH.md)推进 | 45 分钟手推一个概率行，120 分钟完成 `src/bigram_nn.py`，45 分钟对照手算和程序。能报告小表收敛误差和全语料的 Loss 差。 |
| **Day 12** | Bengio 风格的定长上下文、Embedding 与形状变化 | 45 分钟画窗口和形状，120 分钟写 `src/mlp_lm.py` 的模型与最小训练循环，45 分钟跑 30 步。能检查 `X`、`Y` 和初始 Loss。 |
| **Day 13** | 按段切分、学习率、BatchNorm 与 `train()` / `eval()` | 45 分钟核对训练和验证口径，105 分钟完成评估、保存和绘图部分，60 分钟做控制变量实验。能从曲线读出两种窗口长度下的验证损失。 |
| **Day 14** | MLP 的窗口限制、RNN 的长距离梯度问题、Attention 如何让不同位置直接交互 | 60 分钟完成 `src/app.py`，90 分钟整理模型对照和失败样本，60 分钟写实验记录并提交 Git。能运行交互续写并给出证据支持结论。 |

### Day 10 · 从数相邻字符开始

先把短句 `a\nb` 当作三个字符。设窗口为 2，在纸上写出 `[BOS, BOS] -> a`、`[BOS, a] -> \n`、`[a, \n] -> b`、`[\n, b] -> EOS`。Bigram 用窗口 1。用 `counts[i, j]` 记录当前字符 `i` 转到下一字符 `j` 的次数。每格加上 `alpha` 再除以该行总数，每行概率加起来是 1。

```powershell
python -m src.bigram_count
```

打开 `runs/bigram_count/heatmap.png`。纵轴是当前字符，横轴是下一个字符。色条是概率的十进制对数，颜色越亮代表概率越大。`\n` 表示换行，`<SPC>` 表示空格。找一下 `t` 后面最亮的 `h`、`q` 后面最亮的 `u`，再打开 `samples.txt` 观察生成效果。可加 `--alpha 1.0 --output runs/bigram_alpha_1` 做平滑对照。

### Day 11 · 核对神经 Bigram

```powershell
python -m src.bigram_nn
```

看终端前半段，3×3 小表从均匀预测开始，500 步 SGD 后交叉熵应接近理论最小值 `0.881422`。全语料部分用解析权重，验证集里计数 NLL 与神经交叉熵应都在 `2.454994` 左右。

### Day 12 · 拼接字符向量

跟着 `forward()` 按下表写模型。`B` 是批内预测题数，`T` 是上下文窗口，`D` 是字符向量长度，`H` 是隐藏层宽度，`V` 是词表大小：

| 操作 | 张量形状 | 含义 |
| --- | --- | --- |
| 输入 | `(B, T)` | 每行是一道题的上下文编号 |
| Embedding | `(B, T, D)` | 为每个位置查一个长度为 D 的向量 |
| Flatten | `(B, T × D)` | 按原有顺序横向拼成一个长向量 |
| Linear、可选 BN、Tanh | `(B, H)` | 编码这些位置的组合 |
| 输出 Linear | `(B, V)` | 为词表中的每个候选字符给一个分数 |

```powershell
python -m src.mlp_lm --no-batchnorm --steps 30 --eval-every 15 --output runs/day12
```

默认语料下，第一行形状应为 `X (875013, 16)`、`Y (875013,)`，初始 Loss 应接近 `ln(67) = 4.2047`。手敲完模型类即可运行 `python -m unittest discover -s tests -k test_mlp_shape -v` 检查形状与初始 Loss。

### Day 13 · 每次只改一个参数

先用 400 步对比学习率（CPU 几秒即可跑完）：

```powershell
python -m src.mlp_lm --steps 400 --eval-every 400 --lr 0.0003 --output runs/lr_low
python -m src.mlp_lm --steps 400 --eval-every 400 --lr 0.003 --output runs/lr_middle
python -m src.mlp_lm --steps 400 --eval-every 400 --lr 0.03 --output runs/lr_high
```

实测第 400 步的 Val Loss 分别是 `2.7916`、`2.3319`、`2.3846`，`lr=0.003` 最稳健。接着跑三组 3,600 步控制变量对照：

```powershell
python -m src.mlp_lm --output runs/mlp
python -m src.mlp_lm --no-batchnorm --output runs/no_batchnorm
python -m src.mlp_lm --block-size 32 --output runs/context32
```

程序保留验证 Loss 最低一步的 `model.pt`。曲线中训练线来自固定的 4,096 道题，验证线使用完整验证集；最后打印的 Train Loss 在完整训练集上计算。

### Day 14 · 续写、对比和提交

```powershell
python -m src.app --checkpoint runs/mlp/model.pt
python -m src.app --prefix "ROMEO:" --temperature 0.8
python -m unittest discover -s tests -v
```

选定配置后，加上 `--test` 报告测试集。参考结果的复现命令如下：

```powershell
python -m src.bigram_count --test --output runs/final_bigram_count
python -m src.bigram_nn --test --output runs/final_bigram_nn
python -m src.mlp_lm --test --output runs/final_mlp
```

## 参考实验

Windows CPU，Python 3.13.9、PyTorch 2.9.1+cpu、Matplotlib 3.10.6。训练、验证、测试分别为 `5,777`、`722`、`723` 段对白（对应 `875,013`、`117,056`、`116,098` 个目标 token）。随机种子 `42`，词表只统计训练集，`min_count = 2`，共 **`67`** 个 token（仅出现 1 次的 `'$'` 映射为 `<UNK>`）。以 `0.8` 温度从空前缀采样 20 段，每段最多 `120` token。

| 模型 | 参数量 | Train Loss | Val Loss | Val PPL | Test Loss | 自然成形 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 计数 Bigram（`alpha = 0.1`） | 4,489（查表） | 2.4531 | 2.4550 | 11.65 | 2.4562 | 0/20 |
| 神经 Bigram（同一组解析概率） | 4,489 | 2.4531 | 2.4550 | 11.65 | 2.4562 | 与计数法同分布 |
| MLP，`T=16`，关闭 BN | 76,451 | 1.9101 | 1.9468 | 7.01 | — | 7/20 |
| **参考 MLP，`T=16`，开启 BN** | **76,707** | **1.8862** | **1.9213** | **6.83** | **1.9180** | **3/20** |
| MLP，`T=32`，开启 BN | 142,243 | 1.9465 | 1.9939 | 7.34 | — | 3/20 |

三组 MLP 均使用 3,600 步、学习率 `0.003`、批大小 `128`、`D=32`、`H=128`。参考 MLP 相对计数基线将 Val Loss 降低 **`0.5337` nats/token（21.7%）**，PPL 从 `11.65` 降至 **`6.83`**。

两组开启批归一化的 MLP，窗口从 `T=16` 扩大到 `T=32`，第一层就多了 `16 × 32 × 128 = 65,536` 个权重。两组都训练 3,600 步后，长窗口的验证损失反而更高（`1.9939` 对 `1.9213`）。Proj 2 会换一种处理位置的办法，让不同位置共用同一组投影权重。

第 4 条样本在句末抽到了结束符 `<EOS>`。角色名和换行都在，台词里却有 `mastit` 这样的拼写。

```text
FORTES:
What me to mastit bistest why bearch londespee a lomberised.
```

- 计数基准的[热力图](reference/bigram_count/heatmap.png)、[指标](reference/bigram_count/metrics.json)和[原始生成](reference/bigram_count/samples.txt)。
- 神经 Bigram 的[等价性检查结果](reference/bigram_nn/metrics.json)。
- MLP 的[训练曲线](reference/mlp/loss.png)、[指标](reference/mlp/metrics.json)、[原始生成](reference/mlp/samples.txt)和[权重](reference/mlp/model.pt)。

## 常见卡点与复试

| 现象或问题 | 怎么检查或回答 |
| --- | --- |
| 第一批窗口都在重复 BOS | 只有每段的第一道题应该是全 BOS。观察第二道题，最右边应当是该段的第一个字符。检查 `context = context[1:] + [next_id]` 是否在循环里。 |
| 交叉熵提示类型或形状不对 | `logits` 应是 `(B, V)` 浮点张量，`Y` 是 `(B,)` 的 `torch.long` 字符编号。 |
| 单条续写触发 BatchNorm 报错 | 先执行 `model.eval()`。有 BatchNorm 的训练批大小至少为 2。 |
| Anaconda 导入 PyTorch 出现 `OMP: Error #15` | 用上面的独立 `.venv`。若本机复用 Anaconda + MKL 环境，在 PowerShell 当前会话设置 `$env:MKL_THREADING_LAYER = 'SEQUENTIAL'`。 |
| One-hot 与 Embedding | One-hot 是只有一个位置为 1 的指示向量，乘权重矩阵等价于取出权重的一行。Embedding 直接索引该行，向量维度可以远小于词表。 |
| 交叉熵与极大似然 | 序列的条件概率相乘，取对数后各步概率的对数相加。在真实字符上最小化平均负对数概率，等价于最大化训练序列似然。 |
| MLP 的窗口长度与参数量 | 首层权重形状是 `(H, T × D)`，窗口从 16 扩到 32 增加 65,536 个位置专属权重，且缺乏位置共享（实测 Val Loss 反而从 1.9213 退化到 1.9939）。Attention 让不同位置共享变换并可直接交互。 |

## 语料与资料

`data/corpus.txt` 收录了英文剧本 **TinyShakespeare**。把换行符统一为 LF 后，全文共 `1,115,394` 个字符，按空行分成 `7,222` 段对白，共有 65 种 ASCII 字符。来源为 Andrej Karpathy [`char-rnn`](https://github.com/karpathy/char-rnn) 整理自莎士比亚公版剧作（[授权说明](data/LICENSE)）。Bengio 论文用词级输入，本课借用其分布式表示与前馈预测思路，改成字符级。[Bengio 等，2003，A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)
