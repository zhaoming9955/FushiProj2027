# Proj 0 文件结构与逐文件开发顺序

项目目标：让一条 408 中文题干依次经过 **字符编码 -> Embedding -> 分类头**，输出四门科目的概率。全程使用 Python、PyTorch、pandas 和 Matplotlib，在本地 CPU 上即可跑通。

开发原则：**每次只开发一个文件**，写之前确认输入/输出形状，写完立刻运行该文件自带的自测。先纸上手算，再用完整题库训练。

---

## 项目结构

```text
proj0-408-classifier/
├── README.md                  # 项目总览、环境配置、实验结果与课堂观察点
├── PREREQUISITES.md           # 开工前必读知识与热身练习
├── DEVELOPMENT.md             # 本文档：文件地图与 Day 8–9 开发顺序
├── requirements.txt           # 依赖清单（放宽次版本，减少学生装包冲突）
├── .gitignore                 # 忽略本地题库、模型权重、词表和缓存
├── docs/                      # 逐文件精读讲义（按开发顺序编号）
│   ├── 01_vocab.md
│   ├── 02_prepare_data.md
│   ├── 03_dataset.md
│   ├── 04_model.md
│   ├── 05_train.md
│   └── 06_predict.md
├── data/
│   ├── raw/<科目>/bank.db     # 本地四科原始题库（使用讲师 CSV 时可省略）
│   ├── train.csv              # 建词表 + 梯度更新
│   ├── val.csv                # 逐轮评估 + 选择最佳权重
│   └── test.csv               # 最终单次评估
├── src/                       # 核心参考实现
│   ├── __init__.py            # 空文件，声明 src 包
│   ├── vocab.py               # 字符 <-> ID、词表保存与读取
│   ├── prepare_data.py        # 数据清洗、去重与划分入口，生成三份 CSV
│   ├── dataset.py             # 读取校验 CSV、定长编码、DataLoader 自测
│   ├── model.py               # Embedding、Mean / Flatten、四分类头
│   ├── train.py               # 训练五步曲、验证选优、测试与画图
│   └── predict.py             # 加载权重、终端交互预测与语序对比演示
└── checkpoints/
    ├── best_model.pth         # Flatten 最佳权重与模型配置
    ├── vocab.json             # 训练时的字符 ID 映射
    ├── learning_curve.png     # Loss / Accuracy 双曲线
    ├── metrics.json           # 逐轮指标与测试成绩
    ├── bad_cases.json         # 本地测试误判明细
    └── mean/                  # Mean 基线的同名产物
```

---

## 实际开发顺序（Day 8–9，共 10 小时）

所有命令均在项目根目录 `proj0-408-classifier/` 下激活虚拟环境后运行。

| 顺序 | 文件 | 写之前先确认它负责什么 | 写完怎么检查 |
| --- | --- | --- | --- |
| Step 0 · Day 8 上午 | `requirements.txt`、`.gitignore`、`src/__init__.py` | 安装依赖、声明包、配置题库和权重的 Git 忽略规则。 | 导入 `torch`、`pandas`、`matplotlib`；运行 `git check-ignore data/train.csv checkpoints/best_model.pth`。 |
| Step 1 · Day 8 上午 | [src/vocab.py](src/vocab.py) | 按训练文本字符频次分配 ID，提供 `encode`/`decode` 和 JSON 读写。 | `python -m src.vocab`：已知字保留，未知字「和UDX」均映射为 `1`，解码得四个 `<UNK>`。 |
| 数据制备 · Step 2 前 | [src/prepare_data.py](src/prepare_data.py) | 清洗 SQLite 题库、去重、按科划分并扩增训练集。课堂可直接发三份 CSV。 | `python -m src.prepare_data --output-dir data_check` 核对列名与四科分布。 |
| Step 2 · Day 8 上午 | [src/dataset.py](src/dataset.py) | 读取校验 CSV，单条题干截断或补零到 `64`，返回 `(x, y)`。 | `python -m src.dataset`：首批文本 `(32, 64)`、标签 `(32,)`，均为 `torch.int64`。 |
| Step 3 · Day 8 下午 | [src/model.py](src/model.py)（Mean 分支） | 查表得 `(B, T, D)`，沿字符维求平均，线性层输出 `(B, 4)`。 | `python -m src.model`：确认输出 `(32, 4)`，换序后 Mean 得分相同。 |
| Step 4 · Day 8 下午 | [src/train.py](src/train.py)（Mean 基线） | 跑通训练五步曲，逐轮评估验证集，保存最佳权重和学习曲线。 | `python -m src.train --mode mean`：确认损失下降且 `checkpoints/mean/` 产物齐全。 |
| Step 3–4 · Day 9 上午 | [src/model.py](src/model.py)（Flatten 分支）+ 过拟合对照 | 按位展平接两层 MLP；先跑无正则化制造明显过拟合，再开 Dropout + weight decay 抑制。 | 参考版依次跑 `--dropout 0 --weight-decay 0 --output-dir checkpoints/flatten_no_reg` 与默认 `python -m src.train`，对比曲线。 |
| Step 5 · Day 9 下午 | [src/predict.py](src/predict.py) | 恢复模型与词表，复用编码规则，输出四科概率并对比语序差异。 | `python -m src.predict` 输入四科概念测试；再跑 `python -m src.predict --demo-order`。 |
| 结项 · Day 9 下午 | [README.md](README.md) & Git 提交 | 记录实验表格、曲线、3 条误判分析，核对 `.gitignore` 后提交代码。 | 用 `metrics.json` 与 `bad_cases.json` 核对数据，用 `git status` 检查提交范围。 |

> **Git 教学节奏**：本仓库历史提交已按「词表与数据集 -> Mean 基线 -> Flatten 实验 -> 交互预测与 README」划分为 4 个里程碑，课堂可带学生按同样节奏提交。

---

## 核心接口与实验口径约定

* **`Vocab`**：`build_vocab(texts, min_freq)` 仅从训练文本统计；`<PAD>=0`、`<UNK>=1`；先构建好词表再传入 `TextDataset`。
* **`TextDataset`**：单条样本返回 `(x, y)`，其中 `x` 形状 `(T,)`、`y` 为标量，均用 `torch.long`；标签 `0/1/2/3` 对应数据结构/组成原理/操作系统/计算机网络。
* **`TextClassifier`**：输入 `(B, T)` -> Embedding `(B, T, D)` -> Mean 得 `(B, D)` 或 Flatten 得 `(B, T*D)` -> 输出 `(B, 4)` 原始 logits（训练直接喂 `CrossEntropyLoss`，预测再用 `softmax`）。
* **训练与评估**：`train_one_epoch` 开启 `model.train()` 执行训练五步曲；`evaluate` 开启 `model.eval()` 与 `@torch.no_grad()`；按验证准确率保存最佳权重，训练全部结束后才在测试集评估一次。
* **对照实验口径**：共 4,000 条样本（训练 3,502 / 验证 249 / 测试 249），种子 `42`、`batch_size=32`、`max_len=64`、`lr=0.001`、`epochs=20`。

---

## 课堂自测与复盘问题

1. **手算张量形状**：设「进」=`2`、「程」=`3`、「龘」不在词表，把「进程龘」补齐到 `T=5`，写出 `x` 和标签 `y`（操作系统），再写出 2 条样本拼成的批次形状。
2. **对比语序敏感度**：对「路由表按最长前缀匹配」与「按最长前缀匹配路由表」分别预测，解释为什么 Mean 最大概率差为 `0.0000` 个百分点而 Flatten 为 `32.26` 个百分点。
3. **解读“越复杂反而越低”**：参考实验中 Mean 测试准确率 `93.17%`，Flatten 为 `82.33%`。结合参数量、关键词特性和位置平移不变性解释原因（见 [README.md](README.md#三个必讲的课堂观察点)）。
4. **衔接 Proj 1 与 Proj 2**：Proj 0 对整句做一次 4 分类；Proj 1 改为每一步预测下一个字符并自回归采样；Proj 2 用 Self-Attention + 位置编码同时解决“丢语序”与“参数爆炸”两大痛点。
