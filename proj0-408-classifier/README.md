# Proj 0 · 408 中文题干四分类

这个项目在 CPU 上就能跑。给模型一道 408 题干，它会分别算出这道题属于数据结构、计算机组成原理、操作系统和计算机网络的概率。

跟着 [DEVELOPMENT.md](DEVELOPMENT.md) 从字符编码写到训练和测试，最后在终端里试一道自己的题。讲义在 `docs/`，参考代码在 `src/`，实验指标和曲线在 `checkpoints/`。

## 从题干到四科概率

把「页表淘汰算法LRU」交给分类器。两个模型都用 Embedding 把每个字符转成向量，区别在于怎么合并这些向量。Mean 取平均，再交给线性层。Flatten 按原顺序把向量拼起来，再交给多层感知机（MLP）。图里只画了题干末尾的三个字母。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/01-model-0.svg#still">
  <img width="100%" src="../assets/progression/01-model-0.svg" alt="题干中的 LRU 经过分类器，四个出口中亮起的是操作系统。">
</picture>

Flatten 给**操作系统**的概率最高，达到 **60.13%**。看完整个测试集，249 道题里，Flatten 答对了 205 道，Mean 答对了 232 道。

<picture>
  <source media="(max-width: 720px)" srcset="../assets/progression/02-result-0-mobile.svg">
  <img width="100%" src="../assets/progression/02-result-0.svg" alt="页表淘汰算法LRU 的分类概率。操作系统 60.13%，数据结构 22.87%，计算机组成原理 14.88%，计算机网络 2.12%。">
</picture>

把“路由表按最长前缀匹配”换成“按最长前缀匹配路由表”，两句话用的字完全相同。Mean 得到的平均向量也相同。Flatten 保留了字的位置，预测就可能跟着变。

<a id="calculation"></a>

### 交换字符，哪些信息会留下

把题干缩成 `LRU`，用 1、2、6 代表三个字符在同一维度上的值。交换 L 和 U，Mean 得到的还是 3，Flatten 的首尾两项却换了位置。这里用三个位置演示，实际模型对补齐后的 64 个位置做运算。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../assets/progression/11-order.svg#still">
  <img width="100%" src="../assets/progression/11-order.svg" alt="交换 L 和 U。Mean 的平均值仍为 3，Flatten 从 [1, 2, 6] 变为 [6, 2, 1]。">
</picture>

[对照本节讲义](docs/04_model.md) · [下一段 · 用次数预测下一个字符](../proj1-char-lm/README.md#calculation)

## 本地交互演示

按下文准备 408 数据，运行 `python -m src.train` 或 `python -m src.train --mode mean`。页面读取 `checkpoints/` 或 `checkpoints/mean/` 中同一轮训练的 `best_model.pth` 与 `vocab.json`。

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

# 3. 关闭正则化，对比训练和验证准确率的差距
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

1. **Mean 在测试集上领先 10.84 个百分点**
   * 「页表」「TCP」「二叉树」本身就是判断科目的线索。Mean 丢掉了语序，仍然分对了 232 道题。
   * Flatten 把 64 个位置的 64 维向量拼成 4,096 维输入。仅第一层 `Linear(4096, 128)` 就有 `4,096 × 128 + 128 = 524,416` 个参数。
   * 两个模型的分类层和正则化设置也不同。只看这组分数，无法把准确率差距归因于语序。

2. **对照训练和验证曲线**
   * 默认设置下，Flatten 在第 18 轮的训练准确率为 `94.72%`，验证准确率为 `83.94%`，相差 `10.78` 个百分点。
   * 运行 `python -m src.train --dropout 0 --weight-decay 0 --output-dir checkpoints/flatten_no_reg` 关闭正则化。对照两次训练的曲线，看看差距从哪一轮开始拉大，验证损失又在哪一轮最低。

3. **观察语序敏感度（`--demo-order`）**
   * 把「路由表按最长前缀匹配」换成「按最长前缀匹配路由表」。Mean 的四科概率不变。Flatten 给不同位置分配了不同的权重，单科概率的最大变化约为 `32.26` 个百分点。
   * 到了 Proj 1，模型要按顺序读最近的字符。到了 Proj 2，各个位置共享同一组投影权重，再用注意力机制从前文选取线索。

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
