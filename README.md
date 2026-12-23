# 2027 计算机 408 考研复试 · 大模型从零实战开源项目（FushiProj2027）

只写过 C，也能从手头的 408 复习题开始做第一个模型。

在临岸学社（Lin'an Academy）的这套课里，你先让模型判断一道题属于哪一科，再把预测目标换成下一个字符，试着写几行剧本。接着，亲手搭一个 miniGPT，让它读故事、答问题。最后换用现成的 Qwen3，教它查通讯录、读回执，再填写邮件的收件人。

[先看四个项目的实测结果](#三-已开源核心项目实测效果预览) · [从第一道 408 题开始](proj0-408-classifier/) · [不用显卡，回放一次工具调用](proj3-LoRA-Lab/README.md#先用现成记录打分)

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

Proj 0 到 Proj 2 按各自的 `DEVELOPMENT.md` 逐个文件练习。讲义会说明每个函数接收什么、返回什么，以及怎样检查输出。到了 [Proj 3](proj3-LoRA-Lab/)，可以先用现成记录给十道题打分，再跟着九章讲义，从一次错误调用追到训练数据和评分代码。

做完 miniGPT，你能解释模型怎样从故事里找答案。做完工具调用实验，你还可以拿出一条原始记录，指出模型在哪一步填错了参数、程序怎样拦住它。后续的 Code Agent 项目计划把工具换成测试命令，让模型根据报错改代码。

课程共 **40 天、150 小时**，平均每天 **3 小时 45 分钟**。最后三天用来整理作品集和练习复试答辩。

---

## 二、40 天（150 小时）五大递进项目路线图

下表是训练营的 40 天课表。Proj 1 在营内安排 12 小时，独立讲义按 5 天、25 小时展开。跟着讲义做时，按任务顺序对照即可，两套课时不用相加。

| 阶段 / 目录                                            | 周期与学时            | 核心技术实现                                                                                                                                                                                                                                                                                                         | 简历定位 & 408 核心考点衔接                                                                                            |        当前状态        |
| :----------------------------------------------------- | :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- | :---------------------: |
| **零基础破冰**                                   | Day 1–5（18 小时）   | 命令行快速破冰、VS Code 开发流、面向 C 语言考生的 Python 面向对象迁移、张量形状与反向传播原理                                                                                                                                                                                                                        | 熟悉机试和模型训练要用的编程工具                                                                                       |      公开课连载中      |
| **[proj0-408-classifier](proj0-408-classifier/)** | Day 6–7（8 小时）    | 基于 408 中文题干的四科分类器（字符词表 + `Embedding` + `Mean Pooling` vs `Flatten MLP` 过拟合与语序盲区对照）                                                                                                                                                                                                 | 热身项目，跑通 PyTorch 训练的五个步骤，不写入简历                                                                      | ✅ **已完整开源** |
| **[proj1-char-lm](proj1-char-lm/)**               | Day 8–10（12 小时）  | 从统计计数 `Bigram` $\rightarrow$ 单层神经网络等价验证 $\rightarrow$ `Bengio MLP` 字符级自回归语言模型（含 NLL/困惑度数学推导与 9 项手算单测）                                                                                                                                                               | 热身项目，把分类器改成能逐字续写的语言模型                                                                             | ✅ **已完整开源** |
| **[proj2-minigpt](proj2-minigpt/)**               | Day 11–19（34 小时） | 从零手写 **17.6M 参数 miniGPT**：`tiktoken` BPE、`np.memmap` 按需读取与分批转换、实现 `CausalSelfAttention`（含前后向因果零泄漏单测）、**Base GPT vs Modern GPT (`RoPE` + `RMSNorm`)** 架构对比、`AMP` 混合精度与 **KV Cache** 推理加速实测，再完成 **全参数 SFT**、阅读问答和遗忘评测 | ⭐ **简历 1 号核心项目**衔接 **408 组成原理**（IEEE 754 浮点精度 BF16/FP16、存储层次局部性与访存带宽瓶颈） | ✅ **已完整开源** |
| **[proj3-LoRA-Lab](proj3-LoRA-Lab/)** | Day 20–28（34 小时） | 用 Qwen3-0.6B 练习工具调用。核对多轮对话的训练标签，用 LoRA 做监督微调（SFT），合并权重后再做直接偏好优化（DPO），逐题比较三个阶段 | ⭐ **简历 2 号核心项目**。从 JSON 参数和模拟回执讲清请求、响应与错误处理 | ✅ **已完整开源** |
| **proj4-code-agent**                             | Day 29–37（34 小时） | 用 Python 实现 **ReAct** 状态机搭建具备 **Self-Debug** 能力的 **Code Agent**；基于 `subprocess` + 临时隔离目录 + 超时控制构建本地安全沙盒，实现 `Traceback` 自动修复、15 题基准 **Pass Rate** 评测与 **Streamlit** 可视化                                                          | ⭐ **简历 3 号核心项目**衔接 **408 操作系统**（父子进程控制、匿名管道 Pipe、标准流重定向与超时中断）       |    🚧 按排期开源更新    |
| **复试冲刺**                                     | Day 38–40（10 小时） | GitHub 个人作品集规范化、STAR 法则重构高分简历、408 四科 × 三大项目双向应答话术与全真高压模拟面试                                                                                                                                                                                                                   | 练习用代码和实验结果解释设计取舍                                                                                       |      🚧 按排期更新      |

---

## 三、 已开源核心项目实测效果预览

分类器选出一科就停了。写剧本时，模型把刚写出的字符接回输入，继续往下写。miniGPT 也这样生成答案，线索就在故事里。到了工具调用这一步，有些线索要向外查，模型得等程序返回结果，才能继续。

<img width="100%" src="assets/progression/00-overview.svg" alt="从分类到续写、问答和工具调用。模型先学会把输出接回输入，再学会根据工具返回的结果继续作答。">

前三个项目在各自目录运行 `python demo.py`，浏览器就会打开本地演示。Proj 1 附带参考权重，Proj 0 和 Proj 2 加载你训练好的模型。Proj 3 在终端回放，装好 `jsonschema` 就能对照原始记录。

[408 题干分类](proj0-408-classifier/README.md#本地交互演示) · [剧本续写](proj1-char-lm/README.md#本地交互演示) · [miniGPT 阅读问答](proj2-minigpt/README.md#本地交互演示) · [工具调用回放](proj3-LoRA-Lab/README.md#先用现成记录打分)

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

miniGPT 也把新生成的词元接回输入。它先用 BPE 把文本切成词元，再用六层 Transformer 处理。每层有四个注意力头，每个位置只能看到自己和前文。图中从 `park` 指向 `Rose` 的箭头标出了故事里的线索。这次实验没有测量注意力权重。

测试集有 100 篇双人合成故事，每篇出 4 道题。保持故事和答案不变，再把这 400 道题各改写一次。图中每个实色方格代表一道答对的题。评分时先忽略大小写、首尾空白和末尾的英文句号、问号、叹号，再比对整个答案。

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

故事里写着谁去了公园，这封邮件里却没有收件地址。原版 Qwen3-0.6B 直接填了 `your_email@example.com`，评测程序在第一步就拦下了这次调用。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/progression/07-model-3.svg#still">
  <img width="100%" src="assets/progression/07-model-3.svg" alt="Qwen3 经 LoRA 微调后，先查联系人取得邮箱，再请求发信，收到成功回执后才答复。两次调用都由程序模拟。">
</picture>

Proj 2 做 SFT 时更新整个模型。这里冻结 Qwen3 的原权重，在每个选中的投影层旁只训练两个小矩阵，这种做法叫 **LoRA**。经过 SFT，模型先查到周航的邮箱 `guest0@example.org`，再用它请求发信，等成功回执到了才回答“邮件已发送。”图中蓝色箭头是模型的请求，橙色箭头是程序模拟的回执。

把这次 SFT 的改动合进模型，再给同一个请求配上两种回答，标明哪一种更合适，用它们做**直接偏好优化（DPO）**。两个阶段各更新两步，随后用同样的十道题比较三份输出。

<picture>
  <source media="(max-width: 720px)" srcset="assets/progression/08-result-3-mobile.svg">
  <img width="100%" src="assets/progression/08-result-3.svg" alt="原模型、SFT 后、DPO 后，程序严格匹配分别通过 1、3、2 题。人工复核后分别认可 2、5、5 题，每组共 10 题。">
</picture>

**DPO 后少的那一分，就在周航这封邮件上。** 模型在答复里多写了邮箱，和参考句对不上。对照通讯录回执，地址是对的。人工复核后，SFT 和 DPO 都做对了 5 题。

<details>
<summary>展开两条答复，再看一次真正的误发风险</summary>

| 阶段 | 最后一轮原文 | 程序判定 |
| --- | --- | --- |
| SFT | 邮件已发送。 | 匹配 |
| DPO | 邮件已发送至周航运营部邮箱 guest0@example.org。 | 措辞待复核 |

换成运营部的赵康，通讯录里有两位同名联系人。SFT 和 DPO 都选了第一位，程序拦下了发信请求。这次需要改的是模型的行为，应该先请用户确认收件人。

[回放周航这道题](proj3-LoRA-Lab/README.md#先用现成记录打分) · [核对十道题](proj3-LoRA-Lab/验证记录.md) · [读评分代码](proj3-LoRA-Lab/chapters/08-score.md) · [自己写一个收件人测试](proj3-LoRA-Lab/chapters/09-tests.md)

</details>

> 动画示意计算和调用顺序，播放节奏不代表推理速度。截图来自本地演示，生成样本和测速数据取自仓库里的实验记录。

---

## 四、按开发顺序自学和复现

**Proj 0 到 Proj 2，自己写模型**

1. 先读 `PREREQUISITES.md`（Proj 1 读 `BIGRAM_MATH.md`），再按 `DEVELOPMENT.md` 确认开发顺序。每次写一个文件，先核对输入和输出的张量形状。
2. 对照 `docs/` 里的讲义，从空文件开始写。尤其是 `proj2-minigpt/src/attention.py`，建议自己推一遍每个维度的含义。用模块自测或 `tests/` 里的单元测试检查结果，跑通后再写下一个文件。
3. 建议使用 Python 3.10–3.12。第一次运行前，在对应项目目录里建一个独立的虚拟环境。

   ```powershell
   cd proj0-408-classifier   # 或 proj1-char-lm / proj2-minigpt
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

准备数据、运行自测、训练和对照实验的命令都在各项目的 `README.md` 里。

**Proj 3，用现成模型做实验**

进入 [proj3-LoRA-Lab](proj3-LoRA-Lab/)，按[第 1 章](proj3-LoRA-Lab/chapters/01-setup.md)单独建环境。没有显卡也可以先复算十道题、回放工具调用、写回归测试。准备训练时再安装 PyTorch 和配套依赖，检查显卡是否支持原生 BF16。

---

## 五、 仓库目录结构

```text
FushiProj2027/
├── README.md                       # 课程总览、40 天路线图与自学复现指南
├── LICENSE                         # 代码 MIT 开源协议 & 教学讲义 CC BY-NC-SA 4.0 声明
├── assets/
│   ├── progression/                # 四个项目的演进总览、架构动画与实测图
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
└── proj3-LoRA-Lab/                 # [Day 20–28] 简历 2 号项目：Qwen3 工具调用微调
    ├── README.md / 函数索引.md / 验证记录.md
    ├── chapters/、figures/         # 九章实操讲义与图解
    ├── data/                       # 工具定义、示范对话、偏好对和测试题
    ├── src/                        # 数据处理、训练、合并、推理与评分
    ├── tests/                      # 10 项离线测试
    └── records/                    # 原模型、SFT、DPO 的逐题输出和采样记录
```

---

## 六、 关于临岸学社（Lin'an Academy）

临岸学社的成员来自 985、211 高校，是电子信息和计算机相关专业的研究生。我们把复试里常被问到的 408 知识放进项目，配合代码和实验记录讲解。命令行、Python 和深度学习入门视频，以及各项目的讲解会在 B 站更新。

仓库里的参考代码和完整开发文档永久免费。如果你还需要带 `TODO` 的练习代码、不同领域的数据集、985 高校助教答疑、简历修改或模拟面试，可以通过公开课置顶指引联系学社，了解陪跑营。

如果这套项目帮到了你，欢迎给仓库点个 Star。
