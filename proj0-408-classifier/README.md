# Proj 0 · 408 中文题干四分类

输入一道 408 题干或一句概念描述，模型输出**数据结构、计算机组成原理、操作系统、计算机网络**四科的概率。项目在本地 CPU 上即可完成字符编码、分批、训练、测试和终端交互预测。

> **开源仓库说明**：本目录提供项目的**完整参考源码（`src/`）**、**实验指标与曲线（`checkpoints/`）**以及**逐文件精读开发讲义（`docs/`）**。建议配合 [DEVELOPMENT.md](DEVELOPMENT.md) 按单向顺序逐文件阅读与独立手写复现。

---

## 本地交互演示

先按下文准备 408 数据，运行 `python -m src.train` 或 `python -m src.train --mode mean`。页面读取 `checkpoints/` 或 `checkpoints/mean/` 中同一轮训练的 `best_model.pth` 与 `vocab.json`。

在本项目目录激活虚拟环境，运行 `python demo.py`，浏览器会自动打开本机页面。选一道示例题或输入自己的题干，点「开始分类」查看四科概率。切换模型，比较它们对同一道题的判断。

![项目交互演示截图](demo.png)

页面共用仓库根目录的 [demo_ui](../demo_ui/)，请保留该目录。运行时保持终端开启，按 Ctrl+C 停止。若新增权重，重启演示即可。端口占用时可用 `python demo.py --port 0` 自动选择空闲端口。

## 环境准备与运行（统一使用本地 `.venv`）

从 `proj0-408-classifier/` 根目录打开 VS Code 终端（Windows PowerShell / macOS / Linux 均可），在项目目录下创建并激活专属 `.venv` 虚拟环境（支持 Python 3.9–3.12）：

**Windows PowerShell：**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux：**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

> **Windows PowerShell 常见排雷**：
> - 如果执行 `.\.venv\Scripts\Activate.ps1` 提示“无法加载脚本 / 禁止运行脚本”，以管理员身份打开 PowerShell 运行一次 `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` 后重开终端即可；也可以不激活环境，直接用 `.\.venv\Scripts\python.exe` 替代下文命令中的 `python`。
> - 若本机同时装有 Anaconda，建议不要在 `(base)` 状态下使用；先执行 `conda deactivate` 退出 base，再激活本项目 `.venv`，避免 `OMP: Error #15` 等 MKL 冲突。

在项目根目录使用 `python -m src.模块名` 依次运行各步骤：

```powershell
# 1. 逐模块冒烟自测
python -m src.vocab
python -m src.dataset
python -m src.model

# 2. 训练对比实验（Mean 基线 vs Flatten 两层 MLP）
python -m src.train --mode mean
python -m src.train

# 3. 课堂进阶对照：关闭正则化，观察明显的过拟合“剪刀差”
python -m src.train --dropout 0 --weight-decay 0 --output-dir checkpoints/flatten_no_reg

# 4. 终端交互预测与语序对比实验
python -m src.predict
python -m src.predict --mode mean
python -m src.predict --text "页表淘汰算法LRU"
python -m src.predict --demo-order
```

预测交互模式中输入一句话后按回车，输入 `q`、`quit` 或 `exit` 退出。两种默认模式各跑 20 轮，产物分别保存在 `checkpoints/mean/` 和 `checkpoints/`（含词表、最佳权重、学习曲线、逐轮指标和本地误判记录）；用 `--output-dir` 可保存额外对照实验，再用 `--checkpoint-dir` 加载。

---

## 准备数据

课堂教学推荐直接由讲师下发清洗好的 `data/train.csv`、`data/val.csv`、`data/test.csv`。每份文件为 UTF-8 编码，列名为 `text,label`，标签 `0`、`1`、`2`、`3` 分别对应数据结构、计算机组成原理、操作系统、计算机网络。

如需从原始题库重新构建，本项目参考 [`6wa1t/408-ai-tutor`](https://github.com/6wa1t/408-ai-tutor/tree/8c2b52415b0b4440e3ec11f02c9e8059050844e9/question_banks) 固定提交中的四科 SQLite 题库（题库原始文件、CSV、权重与误判明细均由 `.gitignore` 排除，避免上传第三方版权题库）：

```powershell
$proj0Commit = '8c2b52415b0b4440e3ec11f02c9e8059050844e9'
foreach ($proj0Subject in @('数据结构', '计算机组成原理', '操作系统', '计算机网络')) {
    $proj0Dir = New-Item -ItemType Directory -Force "data/raw/$proj0Subject"
    $proj0Encoded = [uri]::EscapeDataString($proj0Subject)
    $proj0Url = "https://raw.githubusercontent.com/6wa1t/408-ai-tutor/$proj0Commit/question_banks/$proj0Encoded/bank.db"
    Invoke-WebRequest $proj0Url -OutFile (Join-Path $proj0Dir.FullName 'bank.db')
}
python -m src.prepare_data
```

`prepare_data.py` 过滤含图片/图表或有效字符不足 10 个的题干，清理题号、来源标记与常见 LaTeX 符号，按模型可见的前 64 字归一化去重（同科相似度 ≥ 0.90 也去重）。先按科分层划分 2,500 条原题，再仅对训练集扩增 1,500 条改写与章节概念样本，并拦截与验证/测试集近似的样本。

| 数据集 | 条数 | 数据结构 | 组成原理 | 操作系统 | 计算机网络 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 3,502 | 979 | 854 | 884 | 785 |
| 验证 | 249 | 69 | 60 | 65 | 55 |
| 测试 | 249 | 69 | 60 | 65 | 55 |

---

## 学习路径与配套文档

* **开工前必读**：[PREREQUISITES.md](PREREQUISITES.md)（NLP 工作流直觉、张量形状与训练五步曲）
* **开发路线图**：[DEVELOPMENT.md](DEVELOPMENT.md)（项目地图、Day 8–9 节奏、接口约定与课堂自测题）

| 阶段 | 参考代码 | 逐文件精读讲义 | 观察重点 |
| --- | --- | --- | --- |
| Step 0 | `.gitignore`、`src/__init__.py` | [DEVELOPMENT.md](DEVELOPMENT.md) | 题库和权重留在本机，`src` 作为包运行。 |
| Step 1 | [src/vocab.py](src/vocab.py) | [docs/01_vocab.md](docs/01_vocab.md) | 字符转 ID，`<PAD>=0`、`<UNK>=1`，JSON 存取。 |
| 备课脚本 | [src/prepare_data.py](src/prepare_data.py) | [docs/02_prepare_data.md](docs/02_prepare_data.md) | 清洗、去重、分层划分与防泄漏扩增。 |
| Step 2 | [src/dataset.py](src/dataset.py) | [docs/03_dataset.md](docs/03_dataset.md) | 截断/补齐到 64 字，批次 `(32, 64)` 与 `(32,)` 均为 `torch.int64`。 |
| Step 3 | [src/model.py](src/model.py) | [docs/04_model.md](docs/04_model.md) | Embedding `(B, T, D)` -> Mean / Flatten -> 分类头 `(B, 4)` logits。 |
| Step 4 | [src/train.py](src/train.py) | [docs/05_train.md](docs/05_train.md) | 清梯度、前向、算损失、反向、更新；验证选权重，测试集只评一次。 |
| Step 5 | [src/predict.py](src/predict.py) | [docs/06_predict.md](docs/06_predict.md) | 单句 `unsqueeze(0)` 补批次维，Softmax 输出四科概率与语序对比。 |

---

## 实验结果与教学解读

CPU 实测环境：Python 3.9.25、PyTorch 2.8.0、pandas 2.3.3、Matplotlib 3.9.4。两组共用种子 `42`、批次 `32`、长度 `64`、学习率 `0.001`、20 轮；验证准确率并列时保留最早轮次。

| 模型 | 参数文件体积 | Dropout | Weight decay | 最优轮次 | 验证准确率 | 测试准确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean + Linear | ~293 KB | 0 | 0 | 18 | **95.98%** | **93.17%** |
| Flatten + 两层 MLP | ~2.39 MB | 0.5 | 0.0001 | 18 | 83.94% | 82.33% |

![Flatten 训练与验证双曲线](checkpoints/learning_curve.png)

![Mean 训练与验证双曲线](checkpoints/mean/learning_curve.png)

### 三个必讲的课堂观察点

1. **为什么更复杂的 Flatten MLP（82.33%）反而比极简的 Mean Linear（93.17%）低了 10 个百分点？**
   * **任务特性**：408 科目分类是典型的**关键词强驱动**任务，出现“页表”“TCP”“二叉树”等字眼本身就携带极强信号，词袋式求平均已经非常够用。
   * **参数量暴涨与过拟合**：Flatten 把 64 个位置的 64 维向量拼成 `4096` 维输入，仅第一层 `Linear(4096, 128)` 就有约 52 万参数（是 Mean 模型的近 10 倍），在 3,502 条训练样本上更容易死记训练题。
   * **缺乏位置平移不变性**：Flatten 给每个绝对位置分配独立权重。“页表”出现在第 2 字和第 15 字时，对应的是完全不同的权重列，换个句式泛化就掉点。
   * **引出后续项目（核心桥梁）**：Mean 丢失语序，Flatten 死记绝对位置又参数爆炸——怎么做到**既懂语序、又让不同位置共享参数、还能动态关注关键词**？这正是 **Proj 1（定长上下文语言模型）** 和 **Proj 2（Transformer 自注意力 + 位置编码）** 要解决的问题。

2. **读过拟合“剪刀差”**
   * 默认开启 `Dropout=0.5` 和 `weight_decay=1e-4` 时，Flatten 在第 18 轮训练准确率达到 `94.72%`，比验证准确率（`83.94%`）高 `10.79` 个百分点，但验证损失整体仍呈下降趋势。
   * **课堂实验建议**：先运行 `python -m src.train --dropout 0 --weight-decay 0 --output-dir checkpoints/flatten_no_reg` 观察无正则化时更剧烈的过拟合，再切回默认参数体会正则化的抑制效果。

3. **观察语序敏感度（`--demo-order`）**
   * 比较「路由表按最长前缀匹配」和「按最长前缀匹配路由表」：两句字符与频次完全相同，Mean 的四科概率最大差为 `0.0000` 个百分点（完全无视语序），Flatten 约为 `32.26` 个百分点。

---

## 终端验收与误判分析

| 手写输入 | Flatten 预测 | 该科概率 |
| --- | --- | ---: |
| 页表淘汰算法LRU | 操作系统 | 60.13% |
| 二叉树的先序遍历与非递归实现 | 数据结构 | 100.00% |
| 滑动窗口协议与拥塞控制 | 计算机网络 | 99.94% |
| Cache与主存的地址映射方式 | 计算机组成原理 | 97.74% |

以下为 Flatten 在 `test.csv` 上的真实误判（原题干与四科概率见本地 `checkpoints/bad_cases.json`）：

| CSV 行 | 题意 | 实际科目 | 模型预测 | 观察 |
| ---: | --- | --- | --- | --- |
| 3 | 判断虚拟机管理程序的说法 | 操作系统 | 计算机组成原理（70.18%） | 虚拟化横跨硬件与系统软件，前段含两科交叉术语。 |
| 26 | 区分中继器与集线器 | 计算机网络 | 计算机组成原理（96.57%） | 短题干只给设备名，缺少物理层/信号传输上下文。 |
| 62 | 用银行窗口与座位描述等待和服务 | 操作系统 | 计算机网络（96.11%） | 场景前段集中在取号与排队，核心考点落在 64 字截断之后。 |

---

## 常见排错

* 出现 `No module named src`：确认终端当前目录在 `proj0-408-classifier/` 根目录，再用 `python -m src.train` 运行。
* 找不到 `best_model.pth`：先运行对应模式的训练脚本，再执行 `src.predict`。
* 提交前确认题库与权重未入库：运行 `git check-ignore data/train.csv checkpoints/best_model.pth`，并用 `git status` 复核。
