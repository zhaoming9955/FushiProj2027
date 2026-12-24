# 2027 计算机 408 考研复试 · 大模型从零实战开源项目（FushiProj2027）

只写过 C，也能从手头的 408 复习题开始做第一个模型。

临岸学社（Lin'an Academy）的五个项目从题干分类开始。把预测目标从科目换成下一个字符，模型就能逐字写剧本。接着你会搭建 miniGPT，让它读故事、答问题。最后两个项目把模型接到程序上，练习查通讯录、读文件和改代码。

[五个项目的实测结果](#三-已开源核心项目实测效果预览) · [从第一道 408 题开始](proj0-408-classifier/) · [用鼠标运行练习](#在-vs-code-里打开项目)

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

## 一、从写出代码到讲清实验

简历里写了“实现 KV Cache”，复试时就可以拿一组实测数据，讲清楚缓存存了什么、减少了哪些计算。

以 Proj 2 为例，生成下一个词元时，模型可以复用前文算好的键和值，不必每次从头算起。在一次 CPU 测试里，同样生成 220 个词元，开启缓存后用时从 11.45 秒降到 3.09 秒。

初试结束到复试通常约 90 天，真正能拿来学习的可能只有 70 天。机试、笔试、英语口语都得准备，有些同学还要联系导师。我们把项目练习安排在其中的 **40 天**。

### 用熟悉的 408 题学 Python 和 PyTorch

读题干时学 Python 文件操作，分批训练时看张量形状，算损失时再学反向传播。终端、Git 和 PyTorch 都跟着项目用，示例代码尽量采用常见写法。

这 40 天集中做语言模型，暂不展开 CNN 等视觉模型。在第一个项目里写过的字符编码和训练循环，做第二个项目时还能用上。

### 跟着开发顺序逐个文件练习

Proj 0 到 Proj 2 按各自的 `DEVELOPMENT.md` 逐个文件练习。每写完一个函数，就拿讲义里的输入和输出核对。到了 [Proj 3](proj3-LoRA-Lab/)，可以拿一封模拟邮件对照训练数据和评分代码，找出模型填错收件人的那一步。

[Proj 4](proj4-mini-code-%20agent/) 把视角从模型转到调用工具的程序。模型写出要做的事，程序负责执行，再把结果交给模型。两个项目用到相同的工具调用思路，**做 Proj 4 无需下载或训练 Proj 3 的模型**。

课程共 **40 天、150 小时**，平均每天 **3 小时 45 分钟**。最后三天用来整理作品集和练习复试答辩。

---

## 二、40 天（150 小时）五大递进项目路线图

下表是训练营的 40 天课表。Proj 1 在营内安排 12 小时，独立讲义按 5 天、25 小时展开。跟着讲义做时，按任务顺序对照即可，两套课时不用相加。

| 阶段 | 课时 | 动手任务 | 学完能讲清楚的内容 |
| --- | --- | --- | --- |
| 零基础入门 · 连载中 | Day 1–5，18 小时 | 用 VS Code 写 Python，从 C 的数组过渡到 PyTorch 张量 | 张量形状、梯度和反向传播 |
| [Proj 0 · 408 分类](proj0-408-classifier/) | Day 6–7，8 小时 | 给题干编码，比较平均池化和按顺序拼接 | 调换语序对分类的影响 |
| [Proj 1 · 剧本续写](proj1-char-lm/) | Day 8–10，12 小时 | 从 Bigram 计数到字符级 MLP | 上下文窗口、逐字生成和困惑度 |
| [Proj 2 · miniGPT](proj2-minigpt/) | Day 11–19，34 小时 | 手写 17.6M 参数模型，对比两种架构和 KV Cache，做全参数微调 | 简历项目 1 · 浮点精度、访存与推理耗时 |
| [Proj 3 · Qwen3 微调](proj3-LoRA-Lab/) | Day 20–28，34 小时 | 用 LoRA 训练工具调用，合并权重后做偏好训练，逐题复核 | 简历项目 2 · 请求、参数校验与模拟回执 |
| [Proj 4 · 编程助手](proj4-mini-code-%20agent/) | Day 29–37，34 小时 | 写工具调用循环，保存会话、压缩历史，运行新旧测试 | 简历项目 3 · 子进程、标准输出和超时处理 |
| 复试冲刺 · 按排期更新 | Day 38–40，10 小时 | 整理作品集、修改简历、模拟面试 | 用实验结果解释设计取舍 |

五个项目的源码、讲义和实验材料均已开放。Proj 0、1 是热身练习，Proj 2、3、4 可分别整理成简历项目。

----------------------------------------------------- | :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- | :---------------------: |
| **零基础破冰**                                   | Day 1–5（18 小时）   | 命令行快速破冰、VS Code 开发流、面向 C 语言考生的 Python 面向对象迁移、张量形状与反向传播原理                                                                                                                                                                                                                        | 熟悉机试和模型训练要用的编程工具                                                                                       |      公开课连载中      |
| **[proj0-408-classifier](proj0-408-classifier/)** | Day 6–7（8 小时）    | 基于 408 中文题干的四科分类器（字符词表 + `Embedding` + `Mean Pooling` vs `Flatten MLP` 过拟合与语序盲区对照）                                                                                                                                                                                                 | 热身项目，跑通 PyTorch 训练的五个步骤，不写入简历                                                                      | ✅ **已完整开源** |
| **[proj1-char-lm](proj1-char-lm/)**               | Day 8–10（12 小时）  | 从统计计数 `Bigram` $\rightarrow$ 单层神经网络等价验证 $\rightarrow$ `Bengio MLP` 字符级自回归语言模型（含 NLL/困惑度数学推导与 9 项手算单测）                                                                                                                                                               | 热身项目，把分类器改成能逐字续写的语言模型                                                                             | ✅ **已完整开源** |
| **[proj2-minigpt](proj2-minigpt/)**               | Day 11–19（34 小时） | 从零手写 **17.6M 参数 miniGPT**：`tiktoken` BPE、`np.memmap` 按需读取与分批转换、实现 `CausalSelfAttention`（含前后向因果零泄漏单测）、**Base GPT vs Modern GPT (`RoPE` + `RMSNorm`)** 架构对比、`AMP` 混合精度与 **KV Cache** 推理加速实测，再完成 **全参数 SFT**、阅读问答和遗忘评测 | ⭐ **简历 1 号核心项目**衔接 **408 组成原理**（IEEE 754 浮点精度 BF16/FP16、存储层次局部性与访存带宽瓶颈） | ✅ **已完整开源** |
| **[proj3-LoRA-Lab](proj3-LoRA-Lab/)** | Day 20–28（34 小时） | 用 Qwen3-0.6B 练习工具调用。核对多轮对话的训练标签，用 LoRA 做监督微调（SFT），合并权重后再做直接偏好优化（DPO），逐题比较三个阶段 | ⭐ **简历 2 号核心项目**。从 JSON 参数和模拟回执讲清请求、响应与错误处理 | ✅ **已完整开源** |
| **[Proj 4 · Mini Pi Py](proj4-mini-code-%20agent/)** | Day 29–37（34 小时） | 用 Python 标准库写一个编程助手，接入 `shell`、`read`、`write`、`edit` 四种工具，保存会话并压缩长对话。选学 Skills 和 MCP | ⭐ **简历 3 号核心项目**。结合 408 操作系统，解释子进程、标准输入输出和超时处理 | ✅ **已开源** |
| **复试冲刺**                                     | Day 38–40（10 小时） | GitHub 个人作品集规范化、STAR 法则重构高分简历、408 四科 × 三大项目双向应答话术与全真高压模拟面试                                                                                                                                                                                                                   | 练习用代码和实验结果解释设计取舍                                                                                       |      🚧 按排期更新      |

---

## 三、 已开源核心项目实测效果预览

分类器选出一科就停了。续写和问答会把刚生成的内容接回输入。图里最后两格多了来自程序的信息。查邮箱时，模型要读程序返回的通讯录记录。改代码时，助手还能运行测试，把失败信息带回下一轮对话。

<img width="100%" src="assets/progression/00-overview.svg" alt="分类、续写、问答、调用工具、编程助手。最后一步把文件内容和测试结果送回模型，让它继续处理任务。">

点击下面的项目名可以直接看演示或实验记录。前三个项目配有本地网页。Proj 1 附带参考权重，Proj 0 和 Proj 2 的网页加载你自己训练的模型。后两个项目都提供无需显卡的练习。

[408 题干分类](proj0-408-classifier/README.md#本地交互演示) · [剧本续写](proj1-char-lm/README.md#本地交互演示) · [miniGPT 阅读问答](proj2-minigpt/README.md#本地交互演示) · [十题评分](proj3-LoRA-Lab/README.md#用现成记录打分) · [编程助手修复练习](proj4-mini-code-%20agent/README.md#复现六次工具调用)

### Proj 0 · 从题干判断 408 科目

把「页表淘汰算法LRU」交给分类器。两个模型都用 Embedding 把每个字符转成向量，区别在于怎么合并这些向量。Mean 取平均，再交给线性层。Flatten 按原顺序把向量拼起来，再交给多层感知机（MLP）。图里只画了题干末尾的三个字母。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/01-model-0.svg#still">
  <img width="100%" src="assets/progression/01-model-0.svg" alt="题干中的 LRU 经过分类器，四个出口中亮起的是操作系统。">
</picture>

Flatten 给**操作系统**的概率最高，达到 **60.13%**。看完整个测试集，249 道题里，Flatten 答对了 205 道，Mean 答对了 232 道。

<picture>
  <source media="(max-width: 720px)" srcset="assets/progression/02-result-0-mobile.svg">
  <img width="100%" src="assets/progression/02-result-0.svg" alt="页表淘汰算法LRU 的分类概率。操作系统 60.13%，数据结构 22.87%，计算机组成原理 14.88%，计算机网络 2.12%。">
</picture>

<details>
<summary>展开分类界面与两种模型的混淆矩阵</summary>

在演示页里选一道例题，或者输入自己的题干。切换模型，就能看到同一道题的四科概率怎样变化。

![408 四分类器运行截图。输入页表淘汰算法LRU，界面列出预测科目和四科概率。](proj0-408-classifier/demo.png)

**Mean 比 Flatten 多分对了 27 道题。** 两者的测试准确率分别为 **93.17%** 和 **82.33%**，相差 **10.84 个百分点**。下图每一行对应一个真实科目，对角线上的数字就是分对的题数。

<picture>
  <source media="(max-width: 720px)" srcset="assets/408-confusion-mobile.png">
  <img src="assets/408-confusion.png" alt="两个分类器的测试集混淆矩阵。按数据结构、计组、操作系统、计网的顺序，Flatten 分对 67、46、46、46 道，Mean 分对 66、55、59、52 道。">
</picture>

沿着「操作系统」这一行看，65 道题里，Mean 分对了 **59 道**，比 Flatten 多 13 道。两者在数据结构上则只差一道，Flatten 略高。

</details>

<details>
<summary>四科预测动图与一次高置信度误判</summary>

![Flatten 分别预测页表淘汰、二叉树遍历、滑动窗口协议和 Cache 地址映射所属的科目。](assets/408-classification.gif)

「区分中继器与集线器」属于**计算机网络**。Flatten 却以 **96.57%** 的概率选了计算机组成原理。短题干只给出设备名称，缺少「物理层」「信号传输」等提示。

[查看这道题和另外两次误判](proj0-408-classifier/README.md#终端验收与误判分析)

</details>

<details>
<summary>调换语序后的概率变化、评测方法与训练曲线</summary>

把「路由表按最长前缀匹配」换成「按最长前缀匹配路由表」。Mean 取平均后得到相同的向量，四科概率都没变。Flatten 保留了位置信息，单科概率的最大变化约为 **32.26 个百分点**。

混淆矩阵由两套本地模型在同一份 `test.csv` 上逐题推理得到。每题取概率最高的科目，按真实科目和预测科目累计题数。两张矩阵的对角线之和分别为 205 和 232，与保存的测试准确率一致。

[Flatten 指标](proj0-408-classifier/checkpoints/metrics.json) · [Mean 指标](proj0-408-classifier/checkpoints/mean/metrics.json) · [Flatten 训练曲线](proj0-408-classifier/checkpoints/learning_curve.png) · [Mean 训练曲线](proj0-408-classifier/checkpoints/mean/learning_curve.png) · [复现分类和语序实验](proj0-408-classifier/README.md)

</details>

### Proj 1 · 逐字续写一段剧本

Proj 0 给四个科目打分，Proj 1 给每个可能接在后面的字符打分。参考 MLP 每次读最近 16 个字符，开头不够 16 个就用起始符从左边补齐。看第 10 条样本，模型写出 `ROMEO` 后抽到了冒号。窗口右移一格，模型读到 `ROMEO:`，接着生成换行符。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/03-model-1.svg#still">
  <img width="100%" src="assets/progression/03-model-1.svg" alt="模型在 ROMEO 后生成冒号，再把冒号接回输入，接着生成换行符。">
</picture>

Bigram 只看前一个字符。图里截取了它和 MLP 各自第 10 条样本的前六个字符。两次生成都从空白开始，采样温度为 `0.8`。

图里的六个字符只是样本开头，困惑度（PPL）用整个验证集计算。用同一份数据和词表比较时，PPL 越低，说明模型总体上给原文中实际出现的字符分配了更高的概率。

<picture>
  <source media="(max-width: 720px) and (prefers-reduced-motion: reduce)" srcset="assets/progression/04-result-1-mobile.svg#still">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/04-result-1.svg#still">
  <source media="(max-width: 720px)" srcset="assets/progression/04-result-1-mobile.svg">
  <img width="100%" src="assets/progression/04-result-1.svg" alt="第 10 条样本的开头。Bigram 生成 DOLAgr，验证集 PPL 为 11.65。MLP 生成 ROMEO:，验证集 PPL 为 6.83。">
</picture>

这条样本有角色名、冒号和换行，台词却以 `Ofoul` 开头，写到长度上限就被截断了。参考 MLP 生成的 20 条样本里，有 3 条符合对白格式并自然结束。

<details>
<summary>展开剧本生成界面与窗口长度对照</summary>

把开头留空，采样温度设为 `0.8`，随机种子设为 `2027`。参考 MLP 自己写出了 **`ARTMIS:`**，换行后又接了两行对白。拼写还不稳定，剧本的格式已经可以辨认。

![字符模型前端实测截图。输入为空，MLP 自主生成了角色名、冒号、换行与两行对白，并自然结束。](proj1-char-lm/demo.png)

**这次实验中，16 个字符的窗口表现最好。** 在 TinyShakespeare 验证集上，Bigram 的 PPL 为 11.65，参考 MLP 为 **6.83**。保持批归一化开启，把窗口扩大到 32 个字符，PPL 反而升到 7.34。

<picture>
  <source media="(max-width: 720px)" srcset="assets/char-performance-mobile.png">
  <img src="assets/char-performance.png" alt="参考 MLP 的验证损失在第 3600 步降至 1.921，低于 Bigram 的 2.455。三组 MLP 中，16 字符窗口配合批归一化的验证集 PPL 最低。">
</picture>

</details>

<details>
<summary>看逐字生成动图 · 对比 Bigram 和 MLP 的第 10 条样本</summary>

下面截取两个模型各自第 10 条样本的前 45 个字符。留意 MLP 第一行生成的 `ROMEO:` 和紧接着的换行。

![Bigram 生成连续的字母片段，MLP 写出了 ROMEO、冒号和换行。](assets/char-lm.gif)

[Bigram 的 20 条样本](proj1-char-lm/reference/bigram_count/samples.txt) · [MLP 的 20 条样本](proj1-char-lm/reference/mlp/samples.txt)

</details>

<details>
<summary>窗口从 16 扩到 32，第一层多了 65,536 个参数</summary>

同样开启 BatchNorm、训练 3,600 步，窗口从 16 扩大到 32 后，参数量从 76,707 增到 142,243。因为每个新位置都需要一组独立权重，仅第一层就多了 **65,536 个参数**。

[Bigram 指标](proj1-char-lm/reference/bigram_count/metrics.json) · [MLP 指标](proj1-char-lm/reference/mlp/metrics.json) · [字符转移热力图](proj1-char-lm/reference/bigram_count/heatmap.png) · [完整窗口对照表](proj1-char-lm/README.md#参考实验)

</details>

### Proj 2 · 从续写故事到回答问题

John 去了学校，Rose 去了公园。面对 `Who went to the park?`，预训练模型接着编起了对白。用故事和问答做完监督微调（SFT），再给它同一道题，模型只写了 **Rose**。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/05-model-2.svg#still">
  <img width="100%" src="assets/progression/05-model-2.svg" alt="John 去学校，Rose 去公园。问谁去了公园，六层 miniGPT 回答 Rose。橙色回路表示新词元接回输入。">
</picture>

miniGPT 也把新生成的词元接回输入。BPE 把文本切成词元，六层 Transformer 负责处理这些词元。每层有四个注意力头，每个位置只能看到自己和前文。图中从 `park` 指向 `Rose` 的箭头标出了故事里的线索。这次实验没有测量注意力权重。

测试集有 100 篇双人合成故事，每篇出 4 道题。保持故事和答案不变，再把这 400 道题各改写一次。图中每个实色方格代表一道答对的题。评分程序比对整个答案，忽略大小写、首尾空白和末尾的英文句号、问号、叹号。

<picture>
  <source media="(max-width: 720px)" srcset="assets/progression/06-result-2-mobile.svg">
  <img width="100%" src="assets/progression/06-result-2.svg" alt="微调后，400 道原题全部答对，改写后答对 234 道。">
</picture>

微调前，两组题都得了零分。微调后，沿用训练时的问法，模型答对了全部 400 道题。换一种问法后，只答对了 234 道。

<details>
<summary>展开微调问答、预训练续写与推理测速记录</summary>

问“谁去了公园”，微调前的回答以 `"I'm so excited! I found` 开头。微调后，模型写完 `Rose` 就停了。

![在微调前后对比页面，两个模型分别生成对白和人名 Rose](proj2-minigpt/sft-demo.png)

在演示页里切换「地点」和「地点改写」，可以看到同一篇故事的两种回答。问 `Where did John go?`，模型答 `school`。换成 `Which place did John visit?`，它却答成了 `Rose`。

微调从预训练 **1,500 步的 Modern GPT** 开始，全部 **17,587,712** 个参数再训练 **3,200 步**。改写后，模型答对 **234/400（58.5%）**，其中地点题只答对 **15/100**。回到原来的故事续写任务，测试集 PPL 从 **14.05 升到 30.71**，预测表现也变差了。

![原问法与改写题得分、问答损失、四类问题表现及原故事测试困惑度](proj2-minigpt/checkpoints/sft/performance.png)

[跟着跑全参数 SFT](proj2-minigpt/README.md#全参数-sft-阅读问答实验) · [训练曲线数据](proj2-minigpt/checkpoints/sft/metrics.json) · [评测指标](proj2-minigpt/checkpoints/sft/evaluation.json) · [逐题核对](proj2-minigpt/checkpoints/sft/predictions.json) · [看懂标签掩码](proj2-minigpt/docs/09_sft_dataset.md)

#### 回到预训练，看看它怎样续写故事

输入 `Once upon a time, a little girl named Lily`，模型把 Lily 带到了公园。截图使用本机训练 **1,500 步**的 Modern GPT，选择 Top-K 采样，生成了 75 个 token。

![miniGPT 实际运行界面。左侧调整提示词、采样策略和 KV Cache，右侧展示续写的故事、生成长度和耗时。](proj2-minigpt/demo.png)

**架构对比用的是另一组实验。** Base GPT 和 Modern GPT 在 TinyStories 上各预训练 **3,000 步**，测试集 PPL 分别为 9.78 和 9.16，后者低约 **6.3%**。这次同时改了位置编码和归一化方式。

两台设备都用贪心解码生成 220 个词元。开启 KV Cache 后，CPU 的生成速度是原来的 **3.71 倍**，RTX 5060 单条推理的速度是原来的 **1.13 倍**。

<picture>
  <source media="(max-width: 720px)" srcset="assets/minigpt-performance-mobile.png">
  <img src="assets/minigpt-performance.png" alt="miniGPT 验证集 PPL 随训练步数下降，最终 Base 为 9.45、Modern 为 8.88。生成 64、128、220 个 token 时，CPU 加速比分别为 2.82、3.25、3.71 倍，GPU 为 1.01、1.12、1.13 倍。">
</picture>

</details>

<details>
<summary>同一个故事开头，贪心解码带 Lily 去公园，Top-K 采样带她去商店</summary>

用训练 3,000 步的模型，每次都选概率最高的 token，Lily 去了**公园**。从概率最高的 40 个候选中抽样，她走进了**商店**，还赶上了一场派对。

![miniGPT 续写同一个故事开头。Greedy 写出公园里的花，Top-K 写出商店里的气球派对。](assets/minigpt-story.gif)

继续读，两个故事都露出了破绽。公园里又出现了一个 Lily。

> When the ball got close, Lily saw a little girl named Lily.

商店里，Lily 想把球洗干净，模型让她把球塞进了烤箱。

> Then, she put the ball in the oven to clean it.

两段续写都使用随机种子 42。贪心解码取 `T=0`，Top-K 采样取 `K=40`、`T=0.7`。[查看四种解码策略的完整输出](proj2-minigpt/checkpoints/modern/samples.json)

</details>

<details>
<summary>KV Cache 测速动图、CPU 和 GPU 实测记录</summary>

KV Cache 让模型复用前文算出的键和值。生成 220 个词元时，CPU 省下了 **8.36 秒**，RTX 5060 的用时从 4.49 秒降到 3.99 秒。两台设备各自开关缓存做贪心解码，生成的词元逐个相同。

![CPU 上关闭和开启 KV Cache 的耗时对比](assets/kv-cache.gif)

架构实验采用相同的数据划分和随机种子。Base GPT 使用绝对位置编码和 LayerNorm，Modern GPT 使用 RoPE 和 RMSNorm。

[Base GPT 指标](proj2-minigpt/checkpoints/gpt2/metrics.json) · [Modern GPT 指标](proj2-minigpt/checkpoints/modern/metrics.json) · [完整训练曲线](proj2-minigpt/checkpoints/comparison_curve.png) · [CPU 测速记录](proj2-minigpt/checkpoints/modern/kv_benchmark.json) · [两种设备的实测数据](proj2-minigpt/README.md) · [增量解码讲义](proj2-minigpt/docs/07_generate.md)

</details>

### Proj 3 · 从回答问题到调用工具

> 给运营部周航发一封信。主题为“到访”，正文为“明天九点见”。

Rose 的名字就在故事里，周航的邮箱却没写在请求里。原版 Qwen3-0.6B 直接填了 `your_email@example.com`，评测程序发现它跳过了查询，在第一轮就结束了这道题。**整个实验只模拟通讯录查询和发信，不会发出邮件。**

Proj 2 的监督微调（SFT）更新整个 miniGPT。这里换用已有的 Qwen3，冻结原权重，在选中的投影层旁训练两块小矩阵。这种方法叫 **LoRA**。下图展示把 SFT 学到的改动合进 Qwen3 后，同一道题的调用过程。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/07-model-3.svg#still">
  <img width="100%" src="assets/progression/07-model-3.svg" alt="合并微调权重后的 Qwen3 请求查询周航的邮箱，用返回的地址请求发信，并在收到模拟成功回执后答复。">
</picture>

蓝色箭头是模型写出的请求，橙色箭头是程序按题目返回的结果。查询回执里有 `guest0@example.org`。模型把这个地址填进收件人一栏，收到成功回执后回答“邮件已发送。”

接着，用训练集里的请求和成对的回答做**直接偏好优化（DPO）**，让模型学习哪种回答更合适。周航和下文的赵康都留在测试集里。这次 SFT 和 DPO 各更新两步，用相同的十道题比较三个阶段的输出。

<picture>
  <source media="(max-width: 720px)" srcset="assets/progression/08-result-3-mobile.svg">
  <img width="100%" src="assets/progression/08-result-3.svg" alt="原模型、SFT 后、DPO 后，程序严格匹配分别通过 1、3、2 题。人工复核后分别认可 2、5、5 题，每组共 10 题。">
</picture>

**DPO 后严格匹配少了一题，差别就在周航这封邮件的最后一句。** 模型多写了邮箱，程序标成“措辞待复核”。地址与查询回执相符，人工复核仍算对。橙色一行是人工核对后的总数，SFT 和 DPO 都是 5 题。这十道题适合练习排错，无法据此判断 DPO 在其他任务上的效果。

<details>
<summary>展开两条答复，再看一次真正的误发风险</summary>

| 阶段 | 最后一轮原文 | 程序判定 |
| --- | --- | --- |
| SFT | 邮件已发送。 | 匹配 |
| DPO | 邮件已发送至周航运营部邮箱 guest0@example.org。 | 措辞待复核 |

换成运营部的赵康，查询返回两位同名联系人。SFT 和 DPO 都选了第一位，发出了未经确认的调用请求。程序将它记为 `unexpected_call`。这道题的正确做法是停下来请用户确认邮箱。

[回放周航这道题](proj3-LoRA-Lab/chapters/03-baseline.md#replay) · [查看同名错例](proj3-LoRA-Lab/chapters/08-score.md#many) · [核对十道题](proj3-LoRA-Lab/验证记录.md) · [读评分代码](proj3-LoRA-Lab/chapters/08-score.md) · [自己写一个收件人测试](proj3-LoRA-Lab/chapters/09-tests.md)

</details>

### Proj 4 · 让编程助手改代码、跑测试

Proj 3 练的是让模型填对工具和参数。到了 Proj 4，你会用 Python 写出负责执行请求的程序 **Mini Pi Py**。它可以打开文件、修改代码、启动测试进程。程序把每次调用和结果配成一组，放回会话，供模型决定下一步。

> 把标题里的连续空格合成一个连字符。旧版生成的网址仍要保留下划线。

下图取自[毕业练习的离线测试](proj4-mini-code-%20agent/tests/test_e2e.py)。脚本指定了调用顺序、补丁和摘要，**文件操作和测试在临时目录里实际执行**。接入模型服务后，工具选择和修改内容才由模型生成。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/09-model-4.svg#still">
  <img width="100%" src="assets/progression/09-model-4.svg" alt="编程助手在模型和工具之间传递消息。读取规范和源码，写入并运行测试，修改代码后复测。每次调用及其结果一起写入会话。">
</picture>

右侧四个动作对应读文件、写文件、运行命令和修改文本。这里用 `shell` 跑了两次测试。第一次只测新版函数，在 `Hello` 和 `World` 之间放三个空格，结果生成了三个连字符。修改后再跑一次，这回连旧版函数也一起检查。

<picture>
  <source media="(max-width: 720px)" srcset="assets/progression/10-result-4-mobile.svg">
  <img width="100%" src="assets/progression/10-result-4.svg" alt="新版输入三个空格，输出从 hello---world 变为 hello-world。旧版输入一个空格，输出一直是 hello_world。">
</picture>

修复后，新入口 `slugify` 把三个空格合成一个 `-`，旧入口 `legacy_slug` 仍把一个空格换成 `_`。两项测试一起通过，确认这次改动保留了旧行为。

<details>
<summary>展开六次调用，查看第一次失败和最后一次复测</summary>

| 调用 | 工具 | 在临时目录里发生的事 |
| --- | --- | --- |
| 1、2 | `read` | 读 `docs_spec.md` 和 `slug.py`，找到新旧两个函数 |
| 3 | `write` | 新建 `test_slugify.py`，要求连续三个空格只生成一个连字符 |
| 4 | `shell` | 新测试失败，得到 `hello---world`，期望 `hello-world` |
| 5 | `edit` | 只修改 `slugify`，让它一次替换整段连续空白 |
| 6 | `shell` | 同时运行新旧测试，退出码为 `0` |

在 VS Code 的「运行和调试」中选择「修复练习」。屏幕上显示的 `Ran 1 test` 指这一整项练习。第 4 次和第 6 次调用的结果保存在测试内部，跟着[断点示例](proj4-mini-code-%20agent/README.md#复现六次工具调用)能看到两次退出码。

[看调用脚本和断言](proj4-mini-code-%20agent/tests/test_e2e.py) · [自己做毕业练习](proj4-mini-code-%20agent/docs/07-cli-and-capstone.md#capstone)

</details>

> 动画示意计算和调用顺序，播放节奏不代表推理速度。截图来自本地演示，生成样本和测速数据取自仓库里的实验记录。

---

## 四、按开发顺序自学和复现

### 在 VS Code 里打开项目

1. 点击「文件 → 打开文件夹」，选中要练习的项目文件夹，例如 `proj3-LoRA-Lab`。左侧应能直接看到它的 `README.md` 和源码目录。Proj 4 的文件夹名 `proj4-mini-code- agent` 带有一个空格。如果看到五个项目并排，说明打开的是整个仓库，进入具体项目重新打开即可。
2. 在左侧「扩展」里找到 Microsoft 发布的 Python 和 Python Debugger，确认已安装。点击「查看 → 命令面板」，搜索“选择解释器”（`Python: Select Interpreter`），选择项目要用的 Python。
3. Proj 3 和 Proj 4 都配好了运行选项。点击左侧「运行和调试」，从顶部下拉框选一项，点击绿色三角。结果出现在下方的终端面板，无需在里面输入命令。

| 想做的练习 | 打开哪个文件夹 | 点哪里，观察什么 |
| --- | --- | --- |
| 核对周航的邮箱 | [proj3-LoRA-Lab](proj3-LoRA-Lab/) | 打开[逐题记录](proj3-LoRA-Lab/验证记录.md)，对照 `sent` 和 `many`。只读记录无需安装依赖 |
| 重算成绩 | [proj3-LoRA-Lab](proj3-LoRA-Lab/README.md#用现成记录打分) | 按[第 1 章](proj3-LoRA-Lab/chapters/01-setup.md)安装评分依赖，选「重算十题」，对照三个阶段的 `whole` |
| 跟踪一次文件读取 | [proj4-mini-code- agent](proj4-mini-code-%20agent/README.md#第一次离线运行) | 选「读取 README」。第二轮出现一对 ID 相同的工具请求和结果 |
| 复现代码修复 | [同一项目](proj4-mini-code-%20agent/README.md#复现六次工具调用) | 选「修复练习」，用断点核对两次测试的退出码 |

「读取 README」和「修复练习」是两项独立的离线演示。前者固定读本地文件，后者按脚本走完六次调用。想让模型自己决定如何修改代码，可以继续做[第 07 课的毕业题](proj4-mini-code-%20agent/docs/07-cli-and-capstone.md#capstone)。

### 从头写前三个模型

从 [Proj 0 的前置知识](proj0-408-classifier/PREREQUISITES.md)、[Proj 1 的 Bigram 推导](proj1-char-lm/BIGRAM_MATH.md)或 [Proj 2 的前置知识](proj2-minigpt/PREREQUISITES.md)进入。每个项目单独建环境，推荐 Python 3.10–3.12。按各自的 `DEVELOPMENT.md` 逐个文件练习，对照 `docs/` 核对张量形状。准备好数据和模型后，打开 `demo.py`，点击编辑器右上角的「运行 Python 文件」即可启动网页演示。

---

## 五、 仓库目录结构

```text
FushiProj2027/
├── README.md                       # 课程总览、40 天路线图与自学复现指南
├── LICENSE                         # 代码 MIT 开源协议 & 教学讲义 CC BY-NC-SA 4.0 声明
├── assets/
│   ├── progression/                # 五个项目的演进总览、架构动画与实测图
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
├── proj2-minigpt/                  # [Day 11–19] 简历 1 号项目：从零手搓 17.6M miniGPT
│   ├── README.md / PREREQUISITES.md / DEVELOPMENT.md
│   ├── docs/                       # 01_config.md ~ 11_evaluate_sft.md 逐文件精读讲义
│   ├── src/                        # 从 BPE、Attention、预训练、生成到全参数 SFT 和评测
│   ├── tests/                      # 因果性、RoPE、KV Cache、监督标签、参数更新与生成评分
│   └── checkpoints/                # 架构对比、KV Cache 测速、问答逐题记录与遗忘评测
├── proj3-LoRA-Lab/                 # [Day 20–28] 简历 2 号项目：Qwen3 工具调用微调
│   ├── README.md / 函数索引.md / 验证记录.md
│   ├── .vscode/launch.json          # 重算十题、检查数据、全部测试
│   ├── chapters/、figures/         # 九章实操讲义与图解
│   ├── data/                       # 工具定义、示范对话、偏好对和测试题
│   ├── src/                        # 数据处理、训练、合并、推理与评分
│   ├── tests/                      # 10 项离线测试
│   └── records/                    # 原模型、SFT、DPO 的逐题输出和采样记录
└── proj4-mini-code- agent/         # [Day 29–37] 简历 3 号项目：Mini Pi Py 编程助手
    ├── .vscode/launch.json          # 读取 README、修复练习、全部测试
    ├── docs/                       # 7 课必修与 2 课拓展
    ├── mini_pi/                    # 模型接口、工具、对话循环和会话管理
    ├── exercises/                  # slugify 练习的起始代码、旧测试与新规范
    └── tests/                      # 18 项离线测试，含完整的改码与复测过程
```

---

## 六、 关于临岸学社（Lin'an Academy）

临岸学社的成员来自 985、211 高校，是电子信息和计算机相关专业的研究生。我们把复试里常被问到的 408 知识放进项目，配合代码和实验记录讲解。命令行、Python 和深度学习入门视频，以及各项目的讲解会在 B 站更新。

仓库里的参考代码和完整开发文档永久免费。如果你还需要带 `TODO` 的练习代码、不同领域的数据集、985 高校助教答疑、简历修改或模拟面试，可以通过公开课置顶指引联系学社，了解陪跑营。

如果这套项目帮到了你，欢迎给仓库点个 Star。
