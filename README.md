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

本课程以 **40 天 × 每天 5 小时** 为基准，通过 **2 个前导破冰项目 + 3 个简历核心项目**，带你从第一行 Python 与张量形状开始，亲手搭出经得起复试导师逐行追问的大模型全栈作品集

---

## 二、 60 天（300 小时）五大递进项目全景路线图

| 阶段 / 目录 | 周期与学时 | 核心技术实现 | 简历定位 & 408 核心考点衔接 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **Week 1 · 零基础破冰** | Day 1–7 (35h) | 命令行快速破冰、VS Code 开发流、面向 C 语言考生的 Python 面向对象迁移、张量形状与反向传播原理 | 打通机试与深度学习编程底座 | 公开课连载中 |
| **[proj0-408-classifier](proj0-408-classifier/)** | Week 2<br>Day 8–9 (10h) | 基于 408 中文题干的四科分类器（字符词表 + `Embedding` + `Mean Pooling` vs `Flatten MLP` 过拟合与语序盲区对照） | 新手村通关（跑通 PyTorch 标准训练五步曲，不写入简历） | ✅ **已完整开源** |
| **[proj1-char-lm](proj1-char-lm/)** | Week 2<br>Day 10–14 (25h) | 从统计计数 `Bigram` $\rightarrow$ 单层神经网络等价验证 $\rightarrow$ `Bengio MLP` 字符级自回归语言模型（含 NLL/困惑度数学推导与 9 项手算单测） | 语言模型启蒙（完成从“判别分类”到“逐字采样生成”跃迁） | ✅ **已完整开源** |
| **[proj2-minigpt](proj2-minigpt/)** | Week 3–4<br>Day 15–28 (70h) | 从零手写 **17.6M 参数 miniGPT**：`tiktoken` BPE、`np.memmap` 零拷贝数据流、手撕 `CausalSelfAttention`（含前后向因果零泄漏单测）、**Base GPT vs Modern GPT (`RoPE` + `RMSNorm`)** 消融对照、`AMP` 混合精度与 **KV Cache** 推理加速实测 | ⭐ **简历 1 号核心项目**<br>衔接 **408 组成原理**（IEEE 754 浮点精度 BF16/FP16、存储层次局部性与访存带宽瓶颈） | ✅ **已完整开源** |
| **proj3-408-lora-sft** | Week 5–6<br>Day 29–42 (70h) | 基于魔搭社区与开源基座构造 **SFT** 指令数据集（混入通用数据防灾难性遗忘），用代码（`peft` / `ms-swift`）完成 **LoRA** 垂直微调、显存精算、微调前后量化对比评测、权重合并与 **FastAPI / Gradio** 部署 | ⭐ **简历 2 号核心项目**<br>衔接 **408 计算机网络**（HTTP 报文、REST API 接口设计与序列化通信） | 🚧 按排期开源更新 |
| **proj4-code-agent** | Week 7–8<br>Day 43–56 (70h) | 拒绝黑盒框架，纯 Python 手写 **ReAct** 状态机搭建具备 **Self-Debug** 能力的 **Code Agent**；基于 `subprocess` + 临时隔离目录 + 超时控制构建本地安全沙盒，实现 `Traceback` 自动修复、15 题基准 **Pass Rate** 评测与 **Streamlit** 可视化 | ⭐ **简历 3 号核心项目**<br>衔接 **408 操作系统**（父子进程控制、匿名管道 Pipe、标准流重定向与超时中断） | 🚧 按排期开源更新 |
| **Week 9 · 复试冲刺** | Day 57–60 (20h) | GitHub 个人作品集规范化、STAR 法则重构高分简历、408 四科 × 三大项目双向应答话术与全真高压模拟面试 | 将工程代码直接转化为复试考场高分表现 | 🚧 按排期更新 |

---

## 三、 已开源核心项目实测效果预览

在各项目目录里运行 `python demo.py`，就能在浏览器里操作自己的模型。Proj 1 附带参考权重，Proj 0 和 Proj 2 用你训练好的权重。

[408 题干分类](proj0-408-classifier/README.md#本地交互演示) · [剧本续写](proj1-char-lm/README.md#本地交互演示) · [miniGPT 故事生成](proj2-minigpt/README.md#本地交互演示)

### Proj 2 · 让 miniGPT 续写故事

给这个从零训练的 1,760 万参数模型同一个故事开头。每次都选概率最高的词，Lily 去了**公园**。从前 40 个候选词中抽样，她走进了**商店**，还赶上一场派对。

![miniGPT 续写同一个故事开头。Greedy 写出公园里的花，Top-K 写出商店里的气球派对。](assets/minigpt-story.gif)

<details>
<summary>继续读下去，看看模型在哪儿露了馅</summary>

公园里，Lily 等着球落下来，却又遇见了一个 Lily。

> When the ball got close, Lily saw a little girl named Lily.

商店里，Lily 想把球洗干净，模型让她把球塞进了烤箱。

> Then, she put the ball in the oven to clean it.

模型已经学会了英文故事的句式，维持人物关系和运用生活常识仍有困难。两段续写都来自 Modern GPT，随机种子为 42。贪心解码取 `T=0`，Top-K 采样取 `K=40`、`T=0.7`。

[读完四种策略生成的故事](proj2-minigpt/checkpoints/modern/samples.json) · [自己运行 miniGPT](proj2-minigpt/README.md)

</details>

**同样生成 220 个 token，开启 KV Cache 能省多少时间？** 这次 CPU 测试中，两次贪心解码输出逐个 token 一致，开启缓存后少等了 **8.36 秒**。

![CPU 生成 220 个 token 的实测耗时。关闭 KV Cache 用时 11.45 秒，开启后用时 3.09 秒，速度达到原来的 3.71 倍。](assets/kv-cache.gif)

<details>
<summary>复试追问：为什么 CPU 上加速 3.71 倍，换到 RTX 5060 上只有 1.13 倍？</summary>

生成下一个 token 时，KV Cache 复用前文已经算出的键和值。在这次 CPU 测试中，重复计算占了很大一部分时间。在 RTX 5060 上，模型小、每次只生成一条序列，逐步启动 GPU 计算任务的开销仍然存在，耗时从 4.49 秒降到 3.99 秒。

![不同生成长度下的 KV Cache 耗时与加速比](proj2-minigpt/checkpoints/kv_cache_speedup.png)

[查看 CPU 测速记录](proj2-minigpt/checkpoints/modern/kv_benchmark.json) · [对照两种设备的实测数据](proj2-minigpt/README.md) · [读懂增量解码](proj2-minigpt/docs/07_generate.md)

</details>

<details>
<summary>训练对照：把绝对位置编码和 LayerNorm 换成 RoPE 和 RMSNorm，效果如何？</summary>

两种架构使用相同的 TinyStories 数据划分和随机种子，各训练 3,000 步。在同一份数据和分词方式下，困惑度（PPL）越低，模型对下一个 token 的预测表现越好。

| 架构 | 验证集 PPL | 测试集 PPL |
| :--- | ---: | ---: |
| [Base GPT](proj2-minigpt/checkpoints/gpt2/metrics.json) | 9.45 | 9.78 |
| [Modern GPT](proj2-minigpt/checkpoints/modern/metrics.json) | **8.88** | **9.16** |

![Base GPT 与 Modern GPT 的收敛曲线](proj2-minigpt/checkpoints/comparison_curve.png)

</details>

### Proj 0 · 看题干，猜 408 科目

输入四条熟悉的考点，看看 Flatten 分类器把它们分到哪一科。右侧的百分比是模型给这次预测的概率。

![Flatten 模型把页表淘汰、二叉树遍历、滑动窗口协议、Cache 地址映射依次分到操作系统、数据结构、计算机网络、计算机组成原理。](assets/408-classification.gif)

**轮到你了。** 一道题让你区分「中继器与集线器」，你会把它分到哪一科？

<details>
<summary>点开揭晓答案，看看模型猜对了吗？</summary>

正确答案是**计算机网络**。Flatten 却以 **96.57%** 的概率选了计算机组成原理。这道题只给出了设备名称，缺少「物理层」「信号传输」等提示。即使模型给出了很高的概率，也可能答错。

[查看这道题和另外两次误判](proj0-408-classifier/README.md#终端验收与误判分析)

</details>

把模型换成更简单的 Mean + Linear，在相同的 249 道测试题上，反而**多分对了 27 道**。

| 分类模型 | 分对题数 | 准确率 |
| :--- | ---: | ---: |
| [Flatten + MLP](proj0-408-classifier/checkpoints/metrics.json) | 205 | 82.33% |
| [Mean + Linear](proj0-408-classifier/checkpoints/mean/metrics.json) | **232** | **93.17%** |

<details>
<summary>复试追问：换一下语序，哪个模型会改变判断？</summary>

把「路由表按最长前缀匹配」换成「按最长前缀匹配路由表」。两句话用了相同的字，每个字出现的次数也相同。Mean 取平均后得到相同的向量，四科概率都没变。Flatten 保留了位置信息，单科概率的最大变化约为 **32.26 个百分点**。

![Flatten 训练与验证曲线](proj0-408-classifier/checkpoints/learning_curve.png)

![Mean 训练与验证曲线](proj0-408-classifier/checkpoints/mean/learning_curve.png)

[运行分类器和语序实验](proj0-408-classifier/README.md)

</details>

### Proj 1 · 模型何时学会了剧本格式？

只学会猜下一个字符，能写出剧本吗？两个模型都读过同一份莎士比亚剧本。下面是它们各自第 10 个生成样本的前 45 个字符。留意第二段的第一行。

![Bigram 生成连续的字母片段。回看 16 个字符的 MLP 写出了 ROMEO、冒号和换行，验证集困惑度从 11.65 降至 6.83。](assets/char-lm.gif)

**`ROMEO:` 后面紧跟着换行。** 台词里还有不少拼写错误，角色名和对白的格式已经出现了。把上下文从 1 个字符扩展到 16 个字符，换用 MLP 后，验证集困惑度从 **11.65 降至 6.83**。

<details>
<summary>复试追问：把窗口再扩大到 32 个字符，预测会更准吗？</summary>

同样开启 BatchNorm、训练 3,600 步，窗口从 16 扩大到 32 后，参数量从 76,707 增到 142,243，验证集困惑度却从 6.83 升至 **7.34**。在这个拼接模型里，窗口每多一个位置，第一层就要多学一组权重。

![Bigram 字符转移热力图](proj1-char-lm/reference/bigram_count/heatmap.png)

[查看 Bigram 的 20 条样本](proj1-char-lm/reference/bigram_count/samples.txt) · [查看 MLP 的 20 条样本](proj1-char-lm/reference/mlp/samples.txt) · [复现窗口对照实验](proj1-char-lm/README.md)

</details>

> 以上动图根据仓库保存的生成样本、分类结果和测速记录制作。文字按演示节奏回放，耗时条按实测比例缩放。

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
├── README.md                       # 课程总览、60 天路线图与自学复现指南
├── LICENSE                         # 代码 MIT 开源协议 & 教学讲义 CC BY-NC-SA 4.0 声明
├── assets/
│   └── tensor_dim_overview.png     # 文本到张量维度流转全景图
├── proj0-408-classifier/           # [Day 8–9]  408 中文题干四分类（Mean vs Flatten 对照）
│   ├── README.md / PREREQUISITES.md / DEVELOPMENT.md
│   ├── docs/                       # 01_vocab.md ~ 06_predict.md 逐文件精读讲义
│   ├── src/                        # vocab / prepare_data / dataset / model / train / predict
│   └── checkpoints/                # 实验学习曲线与评估指标参考
├── proj1-char-lm/                  # [Day 10–14] 统计 Bigram -> 神经 Bigram -> Bengio MLP 语言模型
│   ├── README.md / BIGRAM_MATH.md / DEVELOPMENT.md
│   ├── data/                       # TinyShakespeare 纯 ASCII 剧本语料与授权文件
│   ├── docs/                       # 01_lm_data.md ~ 06_tests.md 逐文件精读讲义
│   ├── src/                        # lm_data / bigram_count / bigram_nn / mlp_lm / app
│   ├── tests/                      # 9 项纯 ASCII 手算对齐单元测试
│   └── reference/                  # 预跑热力图、Loss 曲线、生成样张与轻量参考权重
└── proj2-minigpt/                  # [Day 15–28] 简历 1 号项目：从零手搓 17.6M miniGPT
    ├── README.md / PREREQUISITES.md / DEVELOPMENT.md
    ├── docs/                       # 01_config.md ~ 07_generate.md 逐文件精读讲义
    ├── src/                        # config / prepare_data / dataset / attention / model / train / generate
    ├── tests/                      # 前后向因果零泄漏、RoPE 相对位置不变性与 KV Cache 等价单测
    └── checkpoints/                # Base GPT vs Modern GPT 消融曲线与 KV Cache 测速基准
```

---

## 六、 关于临岸学社（Lin'an Academy）

我们是一支由 **985 / 211 高校电子信息与计算机方向在读研究生**组成的教研与开发团队，致力于用真代码、真评测与严谨的 408 理论映射，帮助缺乏工程背景的考研同学跨过从“初试做题”到“复试科研与工程实践”的鸿沟。

* **公开课与更新动态**：配套零基础入门扫盲视频（命令行破冰、Python 速通、深度学习基础）及各项目专题解析课将于 B 站同步更新；
* **说明**：本公开仓库面向所有同学永久免费开放参考源码与完整开发文档。针对希望获得 `TODO` 挖空实操脚手架、防同校复试撞车多领域数据集、985 助教全程答疑、简历精修与模拟面试督学服务的同学，可通过公开课置顶指引联系学社教研顾问了解陪跑营详情。

如果本项目对你的复试备考或大模型入门有帮助，欢迎点亮右上角 **Star ⭐** 支持开源教研！
