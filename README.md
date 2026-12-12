# 2027 计算机 408 考研复试 · 大模型从零实战开源项目（FushiProj2027）

> **临岸学社（Lin'an Academy）开源教研仓库** —— 专为刚完成全国硕士研究生初试（408 计算机学科专业基础 / 相关工科专业）、**只会 C 语言与 408 理论、零工程与项目经验**的同学打造。
>
> **开源承诺**：本仓库完整公开核心项目的: 
>
> **参考源码（`src/`）**
>
> **单向开发路线图（`DEVELOPMENT.md`）**
>
> **前置数学与张量导读（`PREREQUISITES.md`）**
>
> **逐文件精读开发文档（`docs/`）**
>
> **单元测试与实验基准（`tests/` & `checkpoints/`）**
>
> 有一定工程基础的同学，仅凭本仓库文档与代码即可 100% 独立复现全部实验。

<p align="center">
  <a href="assets/408-poster.png">
    <picture>
      <source media="(max-width: 480px)" srcset="assets/408-poster.png" width="85%">
      <source media="(max-height: 800px)" srcset="assets/408-poster.png" width="300">
      <img src="assets/408-poster.png" width="360" alt="临岸学社 2027 考研 408 复试课程海报：从 Python 和 PyTorch 入门到大模型微调与 Agent 开发">
    </picture>
  </a>
</p>

---

## 一、 为什么要做这套项目？（告别复试“商城增删改查”重灾区）

许多初试高分同学面临三大复试困境：
1. **简历空白或模板撞车**：临时找一套烂大街的图书管理/电商 CRUD 项目，面试官听两句就知道是网课模板；

2. **只会调包经不起面试拷打**：跑过现成脚本，但被问到如下问题时当场卡壳： 
    - *“ Attention为什么要除以 √dk ”*、
    - *“KV Cache省了什么计算、占了多少显存？”*


3. **项目与 408 专业课割裂**：未能把项目细节与导师最熟悉的**计算机组成原理、操作系统、计算机网络、数据结构**建立联系。

初试结束后距离复试通常仅有90天。真正可用于学习的时间约70天。这70天中需要准备机试，笔试，英语口语；部分同学可能还需要提前写邮件联系导师。时间非常紧迫！ 

因此，本课程的宗旨就是：**效率至上+极度务实**

---

### “ 效率至上 ”
我们不会讲一堆终端命令，git指令；更不会大篇幅讲解Python语法和PyTorch工具。

对于工具（终端，Python语法，PyTorch工具）的学习，为给你留足准备其他复试内容的时间与精力，我们花费大量精力重构代码去**删除替换炫技语法和冷门接口**，在保证你能看得懂代码且跟得上课程进度前提下，尽量减少你的学习负担。

对于项目的选择，我们目前完全是选择教授语言模型，而不浪费精力在传统的CNN等视觉模型上。

对于课程的讲解，我们会聚焦于当前学术界主流研究方向的同时，排除掉对复试学生短期无用的内容。保留大部分高校对于研一研二学生预期应具备的知识。

---

### “ 极度务实 ”

为了保证你的学习曲线平滑，并保证你能在学习过程中得到正向反馈并保持动力；临岸学社的研发团队在文档和代码的开发过程中制定了严格的规则：

1. 项目文件必配”地图“：每个项目都有详细的 PREREQUISZTES.md 和 DEVELOPMENT.md 文档，这两个文档就像你的“开发地图”：
    - PREREQUISITES文档：在写第一行代码前，先看清整个项目的目录结构--整体的架构是怎样的，每个文件在当中的功能是什么
    - DEVELOPMENT文档：告诉读者整个项目的开发顺序与过程--先开发哪个文件，后开发哪个文件，一目了然

2. 代码文件必配说明：每个需要你敲代码的文件都有对应的同名markdown文档来解释：
    - 文档会说明，你写完了上一个文件后，实现了什么功能，还缺少什么功能，为什么还需要写这个文件。
    - 文档还会描述该文件各部件（定义的函数或类）分别起什么作用
    - 热身项目的部分文档还会专门介绍本文件中涉及的陌生 Python 或 PyTorch 语法

3. 推崇可视化：对于较抽象的维度变换内容，我们尽全力开发可视化的图像/视频来辅助理解。

4. 单向逐文件开发：绝大多数情况，我们写完一个文件后就绝不回头，以免学生在看文档和课程的时候因为开发顺序的反复横跳而出现困惑进而丧失动力。

基于这四条严格规则，我们得到了这份学习曲线平滑且搭配精巧的的项目组合： 
  
  - 热身项目proj0的语料就是我们刚刚考过的408初试的内容，我们将教你如何拿到一批408的题干然后用模型对它们所属的科目进行分类
  
  - 热身项目proj1的核心工程技巧是我们在计算机网络里学过的“滑动窗口机制”
  
  - 简历项目proj2的主体内容是搭建一个迷你的 gpt 模型；而在搭建过程中我们会学到 Transformer 架构的大部分知识（这是现在 AI 领域的基石架构）
  
  - 简历项目proj3中，我们教你如何在大模型社区上像一个AI老手一样选取模型，进行微调、训练与评估。让自己不再局限于玩具项目而是一窥前沿AI界的真容
  
  - 毕业项目proj4，亲手搭建一个Agent。这是一个开放性的项目，我们会教你搭建一个Code Agent，授你以渔。你可以根据自己的研究方向去搭建特定的Agent，该项目能在简历中充分体现你的工程能力与AI知识储备。它很有可能会成为你复试的胜负手。

---

课程共 **40 天、150 小时**，平均每天 **3 小时 45 分钟**。你将从 Python 和 PyTorch 入门，先用 **2 个热身项目** 练习建模和训练，再完成 **3 个核心项目**，最后整理作品集并练习复试答辩。

---

## 二、40 天（150 小时）五大递进项目路线图

下表按训练营的学习进度安排。各项目开发文档中的 Day 编号保留原有顺序，跟学时请按项目名称和任务顺序对照。

| 阶段 / 目录 | 周期与学时 | 核心技术实现 | 简历定位 & 408 核心考点衔接 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **零基础破冰** | Day 1–5（18 小时） | 命令行快速破冰、VS Code 开发流、面向 C 语言考生的 Python 面向对象迁移、张量形状与反向传播原理 | 打通机试与深度学习编程底座 | 公开课连载中 |
| **[proj0-408-classifier](proj0-408-classifier/)** | Day 6–7（8 小时） | 基于 408 中文题干的四科分类器（字符词表 + `Embedding` + `Mean Pooling` vs `Flatten MLP` 过拟合与语序盲区对照） | 新手村通关（跑通 PyTorch 标准训练五步曲，不写入简历） | ✅ **已完整开源** |
| **[proj1-char-lm](proj1-char-lm/)** | Day 8–10（12 小时） | 从统计计数 `Bigram` $\rightarrow$ 单层神经网络等价验证 $\rightarrow$ `Bengio MLP` 字符级自回归语言模型（含 NLL/困惑度数学推导与 9 项手算单测） | 语言模型启蒙（完成从“判别分类”到“逐字采样生成”跃迁） | ✅ **已完整开源** |
| **[proj2-minigpt](proj2-minigpt/)** | Day 11–19（34 小时） | 从零手写 **17.6M 参数 miniGPT**：`tiktoken` BPE、`np.memmap` 零拷贝数据流、手撕 `CausalSelfAttention`（含前后向因果零泄漏单测）、**Base GPT vs Modern GPT (`RoPE` + `RMSNorm`)** 消融对照、`AMP` 混合精度与 **KV Cache** 推理加速实测，再完成 **全参数 SFT**、阅读问答和遗忘评测 | ⭐ **简历 1 号核心项目**<br>衔接 **408 组成原理**（IEEE 754 浮点精度 BF16/FP16、存储层次局部性与访存带宽瓶颈） | ✅ **已完整开源** |
| **proj3-408-lora-sft** | Day 20–28（34 小时） | 基于魔搭社区与开源基座构造 **SFT** 指令数据集（混入通用数据防灾难性遗忘），用代码（`peft` / `ms-swift`）完成 **LoRA** 垂直微调、显存精算、微调前后量化对比评测、权重合并与 **FastAPI / Gradio** 部署 | ⭐ **简历 2 号核心项目**<br>衔接 **408 计算机网络**（HTTP 报文、REST API 接口设计与序列化通信） | 🚧 按排期开源更新 |
| **proj4-code-agent** | Day 29–37（34 小时） | 拒绝黑盒框架，纯 Python 手写 **ReAct** 状态机搭建具备 **Self-Debug** 能力的 **Code Agent**；基于 `subprocess` + 临时隔离目录 + 超时控制构建本地安全沙盒，实现 `Traceback` 自动修复、15 题基准 **Pass Rate** 评测与 **Streamlit** 可视化 | ⭐ **简历 3 号核心项目**<br>衔接 **408 操作系统**（父子进程控制、匿名管道 Pipe、标准流重定向与超时中断） | 🚧 按排期开源更新 |
| **复试冲刺** | Day 38–40（10 小时） | GitHub 个人作品集规范化、STAR 法则重构高分简历、408 四科 × 三大项目双向应答话术与全真高压模拟面试 | 将工程代码直接转化为复试考场高分表现 | 🚧 按排期更新 |

---

## 三、 已开源核心项目实测效果预览

在对应项目目录运行 `python demo.py`，浏览器就会打开本地演示。Proj 1 附带参考权重，Proj 0 和 Proj 2 加载你训练好的模型。

[408 题干分类](proj0-408-classifier/README.md#本地交互演示) · [剧本续写](proj1-char-lm/README.md#本地交互演示) · [miniGPT 续写与阅读问答](proj2-minigpt/README.md#本地交互演示)

### Proj 2 · 从续写故事到回答问题

**谁去了公园？** John 去了学校，Rose 去了公园。把同一段英文和问题交给两个模型，预训练的 miniGPT 接着编起了对白，全参数微调后只写了一个词 **Rose**。

![在微调前后对比页面，两个模型分别生成对白和人名 Rose](proj2-minigpt/sft-demo.png)

**换个问法，模型还会吗？** 试试页面里的「地点」和「地点改写」。同一篇故事，问 `Where did John go?` 得到 `school`，换成 `Which place did John visit?`，它却答成了 `Rose`。

用 **1,500 步 Modern GPT** 做起点，开放全部 **17,587,712** 个参数，训练 **3,200 步**。在 100 篇未见过的双人合成故事上，原问法的短答完全匹配从 **0/400 提升到 400/400**。同一批题改写后只答对 **234/400（58.5%）**，其中地点题仅答对 **15/100**。原故事测试集困惑度从 **14.05 升至 30.71**，说明续写能力也有损失。

![原问法与改写题得分、问答损失、四类问题表现及原故事测试困惑度](proj2-minigpt/checkpoints/sft/performance.png)

[跟着跑全参数 SFT](proj2-minigpt/README.md#全参数-sft-阅读问答实验) · [训练曲线数据](proj2-minigpt/checkpoints/sft/metrics.json) · [评测指标](proj2-minigpt/checkpoints/sft/evaluation.json) · [逐题核对](proj2-minigpt/checkpoints/sft/predictions.json) · [看懂标签掩码](proj2-minigpt/docs/09_sft_dataset.md)

#### 回到预训练，看看它怎样续写故事

输入 `Once upon a time, a little girl named Lily`，模型把 Lily 带到了公园。截图使用本机训练 **1,500 步**的 Modern GPT，选择 Top-K 采样，生成了 75 个 token。

![miniGPT 实际运行界面。左侧调整提示词、采样策略和 KV Cache，右侧展示续写的故事、生成长度和耗时。](proj2-minigpt/demo.png)

**换架构，预测有多大改善？** 在 TinyStories 的 **3,000 步对照实验**中，Modern GPT 的测试集困惑度（PPL）从 Base GPT 的 9.78 降至 9.16，降低 **6.3%**。在同一数据集和分词方式下，PPL 越低，预测表现越好。

**开缓存，能快多少？** 生成相同的 220 个 token，CPU 用时从 11.45 秒缩短至 3.09 秒，提速 **3.71 倍**。同长度下，RTX 5060 单条推理提速 **1.13 倍**。

<picture>
  <source media="(max-width: 720px)" srcset="assets/minigpt-performance-mobile.png">
  <img src="assets/minigpt-performance.png" alt="miniGPT 验证集 PPL 随训练步数下降，最终 Base 为 9.45、Modern 为 8.88。生成 64、128、220 个 token 时，CPU 加速比分别为 2.82、3.25、3.71 倍，GPU 为 1.01、1.12、1.13 倍。">
</picture>

<details>
<summary>看续写动图 · 同一个开头，Lily 为什么去了两个地方？</summary>

用训练 3,000 步的模型，每次都选概率最高的 token，Lily 去了**公园**。从概率最高的 40 个候选中抽样，她走进了**商店**，还赶上了一场派对。

![miniGPT 续写同一个故事开头。Greedy 写出公园里的花，Top-K 写出商店里的气球派对。](assets/minigpt-story.gif)

继续读，两个故事都露出了破绽。公园里又出现了一个 Lily。

> When the ball got close, Lily saw a little girl named Lily.

商店里，Lily 想把球洗干净，模型让她把球塞进了烤箱。

> Then, she put the ball in the oven to clean it.

两段续写都使用随机种子 42。贪心解码取 `T=0`，Top-K 采样取 `K=40`、`T=0.7`。[查看四种解码策略的完整输出](proj2-minigpt/checkpoints/modern/samples.json)

</details>

<details>
<summary>看测速动图与训练记录 · 为什么 CPU 和 GPU 的加速比差这么多？</summary>

生成下一个 token 时，KV Cache 可以复用前文算出的键和值。本次 CPU 测试中，开启缓存后省下了 **8.36 秒**，两次贪心解码的输出逐个 token 一致。在 RTX 5060 上，这个小模型每次只生成一条序列，逐步启动 GPU 计算任务的开销仍然存在，耗时从 4.49 秒降到 3.99 秒。

![CPU 上关闭和开启 KV Cache 的耗时对比](assets/kv-cache.gif)

架构实验采用相同的数据划分和随机种子。Base GPT 使用绝对位置编码和 LayerNorm，Modern GPT 使用 RoPE 和 RMSNorm。

[Base GPT 指标](proj2-minigpt/checkpoints/gpt2/metrics.json) · [Modern GPT 指标](proj2-minigpt/checkpoints/modern/metrics.json) · [完整训练曲线](proj2-minigpt/checkpoints/comparison_curve.png) · [CPU 测速记录](proj2-minigpt/checkpoints/modern/kv_benchmark.json) · [两种设备的实测数据](proj2-minigpt/README.md) · [增量解码讲义](proj2-minigpt/docs/07_generate.md)

</details>

### Proj 0 · 看题干，猜 408 科目

选一道例题，或者输入自己的题干。输入「页表淘汰算法LRU」时，Flatten 给**操作系统**的概率最高，达到 **60.13%**，其次是数据结构（22.87%）。

![408 四分类器运行截图。输入页表淘汰算法LRU，界面列出预测科目和四科概率。](proj0-408-classifier/demo.png)

**换成更简单的模型，哪些题分得更准？** 在相同的 249 道测试题上，Mean + Linear 比 Flatten + MLP 多分对 **27 道**，准确率从 82.33% 提升到 **93.17%**。

<picture>
  <source media="(max-width: 720px)" srcset="assets/408-confusion-mobile.png">
  <img src="assets/408-confusion.png" alt="两个分类器的测试集混淆矩阵。按数据结构、计组、操作系统、计网的顺序，Flatten 分对 67、46、46、46 道，Mean 分对 66、55、59、52 道。">
</picture>

沿着「操作系统」这一行看，65 道题里，Mean 分对了 **59 道**，比 Flatten 多 13 道。两者在数据结构上则只差一道，Flatten 略高。

<details>
<summary>看四科预测动图 · 区分中继器与集线器，模型会选对吗？</summary>

![Flatten 分别预测页表淘汰、二叉树遍历、滑动窗口协议和 Cache 地址映射所属的科目。](assets/408-classification.gif)

「区分中继器与集线器」属于**计算机网络**。Flatten 却以 **96.57%** 的概率选了计算机组成原理。短题干只给出设备名称，缺少「物理层」「信号传输」等提示。

[查看这道题和另外两次误判](proj0-408-classifier/README.md#终端验收与误判分析)

</details>

<details>
<summary>看评测方法与训练曲线 · 换一下语序，哪个模型会改变判断？</summary>

把「路由表按最长前缀匹配」换成「按最长前缀匹配路由表」。Mean 取平均后得到相同的向量，四科概率都没变。Flatten 保留了位置信息，单科概率的最大变化约为 **32.26 个百分点**。

混淆矩阵由两套本地模型在同一份 `test.csv` 上逐题推理得到。每题取概率最高的科目，按真实科目和预测科目累计题数。两张矩阵的对角线之和分别为 205 和 232，与保存的测试准确率一致。

[Flatten 指标](proj0-408-classifier/checkpoints/metrics.json) · [Mean 指标](proj0-408-classifier/checkpoints/mean/metrics.json) · [Flatten 训练曲线](proj0-408-classifier/checkpoints/learning_curve.png) · [Mean 训练曲线](proj0-408-classifier/checkpoints/mean/learning_curve.png) · [复现分类和语序实验](proj0-408-classifier/README.md)

</details>

### Proj 1 · 模型何时学会了剧本格式？

把开头留空，采样温度设为 `0.8`，随机种子设为 `2027`。参考 MLP 自己写出了 **`ARTMIS:`**，换行后又接了两行对白。拼写还不稳定，剧本的格式已经可以辨认。

![字符模型前端实测截图。输入为空，MLP 自主生成了角色名、冒号、换行与两行对白，并自然结束。](proj1-char-lm/demo.png)

**多看几个字符，预测会更准吗？** 在 TinyShakespeare 验证集上，Bigram 只看前一个字符，PPL 为 11.65。回看 16 个字符的参考 MLP 将它降至 **6.83**，降低约 **41.4%**。同样开启批归一化，把窗口扩大到 32 个字符，PPL 反而升至 7.34。

<picture>
  <source media="(max-width: 720px)" srcset="assets/char-performance-mobile.png">
  <img src="assets/char-performance.png" alt="参考 MLP 的验证损失在第 3600 步降至 1.921，低于 Bigram 的 2.455。三组 MLP 中，16 字符窗口配合批归一化的验证集 PPL 最低。">
</picture>

<details>
<summary>看逐字生成动图 · 对比 Bigram 和 MLP 的第 10 条样本</summary>

下面截取两个模型各自第 10 条样本的前 45 个字符。留意 MLP 第一行生成的 `ROMEO:` 和紧接着的换行。

![Bigram 生成连续的字母片段，MLP 写出了 ROMEO、冒号和换行。](assets/char-lm.gif)

[Bigram 的 20 条样本](proj1-char-lm/reference/bigram_count/samples.txt) · [MLP 的 20 条样本](proj1-char-lm/reference/mlp/samples.txt)

</details>

<details>
<summary>看窗口对照实验 · 窗口扩大一倍，要多学多少参数？</summary>

同样开启 BatchNorm、训练 3,600 步，窗口从 16 扩大到 32 后，参数量从 76,707 增到 142,243。因为每个新位置都需要一组独立权重，仅第一层就多了 **65,536 个参数**。

[Bigram 指标](proj1-char-lm/reference/bigram_count/metrics.json) · [MLP 指标](proj1-char-lm/reference/mlp/metrics.json) · [字符转移热力图](proj1-char-lm/reference/bigram_count/heatmap.png) · [完整窗口对照表](proj1-char-lm/README.md#参考实验)

</details>

> 截图来自本地前端实际运行。动图按仓库保存的样本和测速记录回放，文字出现的速度仅用于演示。

---

## 四、 推荐自学与复现方法（严格遵守“单向逐文件开发”原则）

为了降低零基础同学的复现阻力，本仓库每个子项目均采用高度一致的工程与文档组织规范：

1. **第一步：先读 `PREREQUISITES.md`（或 `BIGRAM_MATH.md`）与 `DEVELOPMENT.md`**
   * 在写第一行代码前，先看清整个项目的目录结构、单向文件开发顺序（**每次只聚焦开发并跑通一个 `.py` 文件，验收通过后再进入下一个文件，不来回翻改旧代码**）以及模块间的张量形状（Tensor Shape）契约。
2. **第二步：对照 `docs/01_*.md ~ 07_*.md` 逐文件精读与手写**
   * `docs/` 目录下的每篇文档均与 `src/` 下的代码文件一一对应，详细拆解了：**① 本文件承上启下的职责；② 内部每个函数/类的数学与工程细节；③ 常见维度报错与复试高频追问**。
   * **强烈建议**：切勿直接复制粘贴 `src/` 代码（尤其是 `proj2-minigpt/src/attention.py`），请自己新建空白文件配合讲义手敲一遍，并用每个模块内置的自测命令与 `tests/` 单元测试核对。
3. **第三步：快速环境启动**
   * 推荐使用 Python 3.10–3.12，在各子项目根目录下创建独立 `.venv` 虚拟环境：
     ```powershell
     cd proj0-408-classifier   # 或 proj1-char-lm / proj2-minigpt
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     python -m pip install -r requirements.txt
     ```
   * 具体的数据准备、冒烟自测、训练与对照实验命令详见各子项目目录下的 `README.md`。

---

## 五、 仓库目录结构

```text
FushiProj2027/
├── README.md                       # 课程总览、40 天路线图与自学复现指南
├── LICENSE                         # 代码 MIT 开源协议 & 教学讲义 CC BY-NC-SA 4.0 声明
├── assets/
│   └── tensor_dim_overview.png     # 文本到张量维度流转全景图
├── proj0-408-classifier/           # [Day 6–7]  408 中文题干四分类（Mean vs Flatten 对照）
│   ├── README.md / PREREQUISITES.md / DEVELOPMENT.md
│   ├── docs/                       # 01_vocab.md ~ 06_predict.md 逐文件精读讲义
│   ├── src/                        # vocab / prepare_data / dataset / model / train / predict
│   └── checkpoints/                # 实验学习曲线与评估指标参考
├── proj1-char-lm/                  # [Day 8–10] 统计 Bigram -> 神经 Bigram -> Bengio MLP 语言模型
│   ├── README.md / BIGRAM_MATH.md / DEVELOPMENT.md
│   ├── data/                       # TinyShakespeare 纯 ASCII 剧本语料与授权文件
│   ├── docs/                       # 01_lm_data.md ~ 06_tests.md 逐文件精读讲义
│   ├── src/                        # lm_data / bigram_count / bigram_nn / mlp_lm / app
│   ├── tests/                      # 9 项纯 ASCII 手算对齐单元测试
│   └── reference/                  # 预跑热力图、Loss 曲线、生成样张与轻量参考权重
└── proj2-minigpt/                  # [Day 11–19] 简历 1 号项目：从零手搓 17.6M miniGPT
    ├── README.md / PREREQUISITES.md / DEVELOPMENT.md
    ├── docs/                       # 01_config.md ~ 11_evaluate_sft.md 逐文件精读讲义
    ├── src/                        # 从 BPE、Attention、预训练、生成到全参数 SFT 和评测
    ├── tests/                      # 因果性、RoPE、KV Cache、监督标签、参数更新与生成评分
    └── checkpoints/                # 架构消融、KV Cache 测速、问答逐题记录与遗忘评测
```

---

## 六、 关于临岸学社（Lin'an Academy）

我们是一支由 **985 / 211 高校电子信息与计算机方向在读研究生**组成的教研与开发团队，致力于用真代码、真评测与严谨的 408 理论映射，帮助缺乏工程背景的考研同学跨过从“初试做题”到“复试科研与工程实践”的鸿沟。

* **公开课与更新动态**：配套零基础入门扫盲视频（命令行破冰、Python 速通、深度学习基础）及各项目专题解析课将于 B 站同步更新；
* **说明**：本公开仓库面向所有同学永久免费开放参考源码与完整开发文档。针对希望获得 `TODO` 挖空实操脚手架、防同校复试撞车多领域数据集、985 助教全程答疑、简历精修与模拟面试督学服务的同学，可通过公开课置顶指引联系学社教研顾问了解陪跑营详情。

如果本项目对你的复试备考或大模型入门有帮助，欢迎点亮右上角 **Star ⭐** 支持开源教研！
