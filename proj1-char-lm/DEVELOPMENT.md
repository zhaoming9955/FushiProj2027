# Proj 1 文件结构与逐文件开发顺序

目标是把 Proj 0 的整句分类改造成下一字符分类，并用预测分布反复采样，直至生成英文剧本对白（TinyShakespeare，纯 ASCII 语料，零编码与字体兼容风险）。代码采用与 Proj 0、Proj 2 一致的 `src/` 包结构，统一通过 `python -m src.模块名` 运行。

每次只开发一个文件，先读本页对应的职责与验收，再写第一行。先把小例子手算对，再转到完整语料。

## 项目结构

```text
proj1-char-lm/
├── DEVELOPMENT.md             # 开工前的文件地图与 Day 10–14 开发顺序
├── requirements.txt           # 环境依赖
├── .gitignore                 # 忽略本地环境、缓存和临时训练输出
├── data/
│   ├── corpus.txt             # TinyShakespeare 纯 ASCII 英文剧本，段间空一行
│   └── LICENSE                # 上游语料授权声明（MIT / Public Domain）
├── src/                       # 核心代码包（统一用 python -m src.xxx 运行）
│   ├── __init__.py
│   ├── lm_data.py             # 读文本、整段划分、词表、滑窗与字符采样
│   ├── bigram_count.py        # 计数、平滑、NLL、热力图与生成
│   ├── bigram_nn.py           # One-hot 网络训练、NLL 等价验证
│   ├── mlp_lm.py              # MLP、训练、评估、曲线与模型保存
│   └── app.py                 # 加载训练好的 MLP，交互续写
├── docs/                      # 逐文件精读讲义（按开发顺序编号）
│   ├── 01_lm_data.md          # src/lm_data.py 精读
│   ├── 02_bigram_count.md     # src/bigram_count.py 精读
│   ├── 03_bigram_nn.md        # src/bigram_nn.py 精读
│   ├── 04_mlp_lm.md           # src/mlp_lm.py 精读
│   ├── 05_app.md              # src/app.py 精读
│   └── 06_tests.md            # tests/test_project.py 精读
├── tests/
│   └── test_project.py        # 用纯 ASCII 手算样本检查最容易写错的行为
├── BIGRAM_MATH.md             # Day 11 可直接板书的推导
├── README.md                  # 零基础运行手册、课表与实验记录
└── reference/                 # 参考实验生成的模型、图和文本
```

## 实际开发顺序

| 顺序 | 文件 | 写之前先确认它负责什么 | 写完怎么检查 |
| --- | --- | --- | --- |
| 1 | `DEVELOPMENT.md` | 在实现前确定目录、接口、顺序和验收方式。 | 从头读一遍，确定后面的文件只依赖已定义的接口。 |
| 2 | `requirements.txt` | 列出运行所需的 PyTorch、Matplotlib 版本。 | 安装到隔离环境并导入两个库。 |
| 3 | `.gitignore` | 避免把本地环境、缓存和学生反复训练的结果夹进作业。 | 检查模式匹配对应目录。 |
| 4 | `data/corpus.txt` | 提供纯 ASCII 的 TinyShakespeare 剧本对白，空行分段、段内保留换行。 | 检查纯 ASCII 字符集、对白段数与换行边界。 |
| 5 | `data/LICENSE` | 随语料附上上游授权声明。 | 与 `karpathy/char-rnn` 核对来源。 |
| 6 | `tests/test_project.py`（[精读](docs/06_tests.md)） | 用纯 ASCII 短句钉住滑窗、计数、等价性、初始化和权重往返加载。 | 对每一项先观察缺实现时的失败，再看新增文件让它通过。 |
| 7 · Day 10 | `src/lm_data.py`（[精读](docs/01_lm_data.md)） | 读入并按整段划分，建立训练词表，把字符编码为整数，用 BOS 补齐窗口，最后加入 EOS；封装单步随机抽样。 | 用 `["a\nb", "c"]` 逐项手算每个输入和标签，确认窗口不跨段。 |
| 8 · Day 10 | `src/bigram_count.py`（[精读](docs/02_bigram_count.md)） | 对窗口长度为 1 的样本累计转移次数，计算平滑概率和平均 NLL，画纯 ASCII 热力图并逐字采样。 | 手算小矩阵、检查行和，再运行 `python -m src.bigram_count`。 |
| 9 · Day 11 | `src/bigram_nn.py`（[精读](docs/03_bigram_nn.md)） | 用 One-hot 和无偏置线性层拟合一个小矩阵，再在全语料上用解析权重校验计数概率和交叉熵。 | 运行 `python -m src.bigram_nn`，检查小样本收敛误差及全语料等价性。 |
| 10 · Day 12–13 | `src/mlp_lm.py`（[精读](docs/04_mlp_lm.md)） | 把 Embedding 按位置拼接，训练 MLP；支持对照超参数、评估、保存 best-val 模型、续写和记录实验。 | 检查形状、初始化损失、保存/加载一致性，再跑 CPU 对照实验。 |
| 11 · Day 14 | `src/app.py`（[精读](docs/05_app.md)） | 从 checkpoint 恢复模型与词表，用命令参数或终端循环读英文前缀并续写。 | 练习带前缀、空前缀、未知字符、退出和缺 checkpoint。 |
| 12 · Day 11 讲义 | `BIGRAM_MATH.md` | 讲清链式法则、NLL、条件熵、困惑度与平滑后的有限权重解。 | 用 Day 11 的实际输出核对讲义。 |
| 13 · Day 14 验收 | `reference/` | 用脚本逐项生成可复现模型、图、指标和采样文本。 | 用保存的权重直接运行 `python -m src.app`，核对样本与 Val Loss。 |
| 14 · Day 10–14 讲义 | `README.md` | 给学生运行命令、每天目标、操作练习、报错处理和实测结果。 | 依文档重跑课堂命令并检查产物。 |

## 先约定的接口和口径

- `src/lm_data.py` 提供 `read_blocks(path)`、`split_blocks(blocks, seed)`、`build_vocab(train_blocks, min_count)`、`build_dataset(blocks, vocab, context_size)`、`count_transitions(inputs, targets, vocab_size)`、`sample_next(logits, temperature, generator)` 与 `is_structured_block(text, ended)`。词表是按编号排列的字符串列表，前三项为 `<BOS>`、`<EOS>`、`<UNK>`。Bigram 和 MLP 用同一批目标，含换行与 EOS。
- `src/bigram_count.py` 提供 `count_probabilities(counts, alpha)` 和 `mean_nll(probabilities, inputs, targets)`。在所有模型共用的词表上平滑，损失按 token 平均。
- `src/bigram_nn.py` 提供 `fit_tiny_bigram(counts, alpha)` 和 `analytic_logits(counts, alpha)`。前者用真实梯度训练帮助观察收敛，后者验证全语料的解析解。
- `src/mlp_lm.py` 提供 `MLPLanguageModel(vocab_size, block_size, embed_dim, hidden_dim, use_batchnorm)`、`save_checkpoint(path, model, vocab)`、`load_checkpoint(path, device)` 和 `generate(model, vocab, prefix, max_new_tokens, temperature, generator)`。默认 CPU。训练时看验证损失选权重，显式要求时才报告测试集。
- 默认同一固定种子划分 8:1:1，划分后再建立词表。生成时允许模型自行决定换行和结束，统一记录 20 次无前缀采样中自然形成剧本对白（自主采到 EOS、无 `<UNK>`、首行为 `Speaker:` 且后接非空台词）的段数。同一份报告公布随机种子、温度、Loss 和困惑度。
