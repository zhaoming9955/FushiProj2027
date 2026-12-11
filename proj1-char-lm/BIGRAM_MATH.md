# Day 11 白板讲义：从计数表到交叉熵

### 1. 把整段对白拆成多个下一字符预测

令 $x_0=\mathrm{BOS}$，$x_{T+1}=\mathrm{EOS}$，正文与换行占中间位置。链式法则给出

$$
P(x_1,\ldots,x_{T+1}\mid x_0)=\prod_{t=1}^{T+1}P(x_t\mid x_0,\ldots,x_{t-1}).
$$

Bigram 用最近一个字符近似整个历史，即 $P(x_t\mid x_{t-1})$。设 $N_{ij}$ 是“当前字符 $i$ 后面紧跟字符 $j$”的训练次数，$V$ 是词表大小。加法平滑给每格加 $\alpha>0$，因此

$$
q_{ij}=\frac{N_{ij}+\alpha}{\sum_k(N_{ik}+\alpha)}.
$$

比如一个三列小表中，某行的计数是 $[3,1,0]$。取 $\alpha=1$ 后概率变成 $[4/7,2/7,1/7]$。这一行的真实答案若是第 2 列，这次预测的负对数似然为 $-\ln(2/7)\approx1.253$。

### 2. 无偏置线性层可以表示同一张表

用行向量 $e_i$ 表示字符 $i$ 的 One-hot 编码，只有第 $i$ 个位置是 1。它乘上按「输入、输出」排列的权重 $W\in\mathbb R^{V\times V}$ 后得到 logits，再做 softmax。

$$
z=e_iW=W_{i,:},\qquad
p_{ij}=\frac{\exp(z_j)}{\sum_k\exp(z_k)}.
$$

令 $W_{ij}=\ln(N_{ij}+\alpha)$，代入就有 $p_{ij}=q_{ij}$。对该行任意加一个常数，softmax 的结果也相同。PyTorch 的 `Linear` 按「输出、输入」存权重，因此把 $W^\top$ 放进去。`nn.Embedding(V, V)` 直接取出 $W$ 的第 $i$ 行，结果和乘 One-hot 相同。小样本用 One-hot 演示，全词表用查表节省内存。

### 3. 为什么用交叉熵训练也能逼近计数解

单个目标 $j$ 的损失是 $-\ln p_{ij}$。把所有转移相加再除以数量，就是平均 NLL。最大化序列似然等价于最小化这项损失，因为对数单调递增，取负号会翻转优化方向。把目标格按平滑后的计数加权，则对于同一个当前字符，平均损失是

$$
\underbrace{-\sum_j q_{ij}\ln p_{ij}}_{H(q_i,p_i)}
= \underbrace{-\sum_j q_{ij}\ln q_{ij}}_{H(q_i)}
+ \underbrace{\sum_j q_{ij}\ln(q_{ij}/p_{ij})}_{D_{\mathrm{KL}}(q_i\parallel p_i)\,\ge\,0}.
$$

每行在 $p_i=q_i$ 时达到条件熵下界。整张表的最小加权损失是各行条件熵按行频率加权后的平均。若 $\alpha=0$，且某行同时有正计数和零计数，零频目标的最优概率是 0，有限 softmax logits 只能逼近 0。完全没观测到的行在未平滑目标中不受约束。

`src/bigram_nn.py` 有两项实验。小表从零权重开始，用 SGD 最小化平滑后的交叉熵。全语料用 $W=\ln(N+\alpha)$ 构造权重，在真实标签上分别计算查表 NLL 和 `CrossEntropyLoss`，验证两者数值相同。全语料报告里的验证 Loss 由未参与拟合的标签得到。

### 4. 如何解释困惑度

$$
\mathrm{PPL}=\exp(\text{平均 NLL}).
$$

它可理解为模型平均面对多少个等可能选项的量级。均匀预测时，平均 NLL 为 $\ln V$，PPL 为 $V$。比较两个模型时要让词表、切分及预测目标一致。本课的平均损失也包含换行和 EOS。

课堂口算题可以分别计算 $[3,1,0]$ 用 $\alpha=1$ 平滑后第三列的 NLL，以及三个类别均匀预测时的 PPL。答案分别为 $\ln 7\approx1.946$ 和 3。

[PyTorch CrossEntropyLoss 官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
