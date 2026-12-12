# 07 · `generate.py` 精读：解码采样策略与 KV Cache 推理加速实测

对应代码：[src/generate.py](../src/generate.py)

## 一、文件功能概述
跑完 `train.py` 后，我们得到了验证与测试集表现最优的权重 `checkpoints/modern/best_model.pth`（Test PPL `9.16`）。但训练阶段每次拿到的是整段 `(B, T)` 文本并行计算损失；到了真正**上线推理**时，模型每次只能看到用户输入的提示词（Prompt），需要把预测出的新 token 拼回末尾、逐个自回归生成完整故事。

这一步立刻引出两个核心问题：
1. **怎么从 50,257 个候选得分里挑下一个词？** 永远挑最高分（Greedy）会陷入复读机死循环，完全随机又会胡言乱语；
2. **怎么避免越写越慢？** 不缓存历史时，每多写 1 个词就要把前面已经算过的几百个词全部重算一遍。

`generate.py` 实现完整的 **Greedy / Temperature / Top-K / Top-P（Nucleus）** 解码流水线，并通过两阶段 **Prefill + Decode KV Cache** 实测验证数值等价性与加速效果。

用一条极简推理过程看“无 Cache”与“有 Cache”的计算量差距（设 Prompt 长 10，生成第 100 个新 token）：

```text
无 KV Cache（全量重算）：
  送入全部 110 个 token -> (1, 110, 256) -> 6 层重算全部 110 个 Q/K/V 与 110×110 注意力 -> 只取最后 1 列预测

有 KV Cache（两阶段增量解码）：
  阶段 1 Prefill：只执行 1 次，把 10 个 Prompt token 算出历史 (K, V) 存入缓存
  阶段 2 Decode ：每步只送入最新 1 个 token -> (1, 1, 256) -> 算 1 个 q/k/v -> 拼到历史缓存 -> 1×110 注意力
```

上下游分工：
1. `train.py`：产出训练好的 `best_model.pth`；
2. `attention.py` / `model.py`：提供支持 `kv_caches` 与 `start_pos` 的前向接口；
3. `generate.py`：封装采样算法、KV Cache 生成循环、性能测速与终端交互续写。

---

## 二、各部件及其功能

### 1. `sample_next_token()`：四大解码旋钮的数学分工
输入为模型最后一步的原始打分 `logits`，形状 `(B, V)`：

| 策略 | 核心公式 / 规则 | 过高 / 过低的现象 |
| --- | --- | --- |
| **Greedy（`T <= 0`）** | `argmax(logits)` | 确定性强、局部语法稳，但极易陷入机械复读（如反复出现同一句型） |
| **Temperature（`T`）** | `logits / T` 后做 Softmax | `T < 1` 让高分更尖锐（更保守）；`T > 1` 拉平概率分布（更有创意，过高如 `1.25` 会拉入长尾噪声词导致语无伦次） |
| **Top-K** | 只保留得分前 `K` 个词，其余填 `-inf` | 硬截断长尾噪声；缺点是遇到确定语境（实际只需 2 个词）或发散语境（合理词有 100 个）时 `K` 不够灵活 |
| **Top-P（Nucleus）** | 按概率降序累加，保留覆盖累积概率 `p` 的最小集合 | **自适应候选集大小**：确定语境自动收窄到 2–3 个词，开放语境自动放宽 |

> **Top-P 防崩溃细节**：判断截断条件写的是 `(cum_probs - sorted_probs) > top_p` 而非 `cum_probs > top_p`，并且显式设 `remove_mask[:, 0] = False`。
> * 原因：假设第 1 名的概率本身高达 `0.95` 而 `top_p = 0.90`，若直接写 `cum_probs > top_p`，连第 1 名都会被误删导致整行全变成 `-inf`，Softmax 直接输出 `NaN`！右移一位判断并锁定第 0 位，保证至少保留首个跨过阈值的候选集合。

### 2. `generate_tokens()`：Prefill + Decode 与滑窗兜底
* 开头显式调用 **`model.eval()` 关闭 Dropout**，并加 **`@torch.no_grad()` 关闭梯度图**，省下推理显存。
* 当 `use_kv_cache=True` 时：
  1. **Prefill**：整段 Prompt 经 `model(idx, kv_caches=None, start_pos=0)` 一次建立所有 6 层的 `(K, V)` 缓存；
  2. **Decode**：每步仅喂入刚生成的单个 token `next_id`（形状 `(1, 1)`），并传入 `start_pos = cur_len` 让 `wpe` 或 `RoPE` 对齐当前绝对位置；
  3. **超长兜底**：若总长度达到 `block_size = 256` 仍未结束，自动回退为截取最右侧 `256` 个 token 重新预填充，避免越界报错。

### 3. `benchmark_kv_cache()`：真实实测与 408 计组深度解读
对 `Modern GPT`（17.59M，同一 Prompt，重复 3 次取均值，且所有长度下先通过**贪心输出逐 token 100% 一致断言**）分别在 CPU 与 GPU 上实测：

| 运行设备 | 生成长度 | 无 Cache 耗时 | 有 Cache 耗时 | 无 Cache 吞吐 | 有 Cache 吞吐 | 加速比 | 数值等价 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **CPU（算力受限）** | 64 tokens | 2,539.19 ms | 899.80 ms | 25.2 tok/s | 71.1 tok/s | **2.82x** | 100% 一致 |
| **CPU（算力受限）** | 128 tokens | 5,767.81 ms | 1,772.28 ms | 22.2 tok/s | 72.2 tok/s | **3.25x** | 100% 一致 |
| **CPU（算力受限）** | 220 tokens | 11,449.46 ms | 3,086.11 ms | 19.2 tok/s | **71.3 tok/s** | **3.71x** | 100% 一致 |
| **RTX 5060 GPU（B=1）** | 64 tokens | 1,139.49 ms | 1,125.15 ms | 56.2 tok/s | 56.9 tok/s | 1.01x | 100% 一致 |
| **RTX 5060 GPU（B=1）** | 128 tokens | 2,331.53 ms | 2,084.94 ms | 54.9 tok/s | 61.4 tok/s | 1.12x | 100% 一致 |
| **RTX 5060 GPU（B=1）** | 220 tokens | 4,491.90 ms | 3,990.32 ms | 49.0 tok/s | 55.1 tok/s | 1.13x | 100% 一致 |

---

## 三、设计思考与延伸（考研复试绝佳加分项）
**为什么同一份 KV Cache 代码，在 CPU 上飙出了 `3.71x` 加速，在 RTX 5060 GPU 上只测出 `1.13x`，甚至 CPU 吞吐（`71.3 tok/s`）反超了单条 GPU（`55.1 tok/s`）？**

用 **408 计组与存储体系** 就能给出直击本质的解释：
1. **CPU 是典型的算力受限（Compute-Bound）**：无 Cache 时随着序列增长，每步都要重算线性投影与 $O(T^2)$ 注意力，吞吐从 `25.2` 跌到 `19.2 tok/s`；开启 KV Cache 后每步只算 1 个 token，吞吐稳如直线地锁死在 `71–72 tok/s`，序列越长加速比越惊人（`2.82x -> 3.25x -> 3.71x`）。
2. **小模型单条 GPU 是调度开销受限（Kernel-Launch Bound）**：17.6M 模型只有 6 层 `256` 维矩阵，RTX 5060 算完一次 `220×256` 矩阵乘只需几十微秒，但 Python 在 Windows WDDM 驱动下每步顺序发射几十个微型 CUDA Kernel 的主机端调度延迟就要吃掉约 `18 ms`（即瓶颈在 CPU 发指令给 GPU 的过路费，而非 GPU 算力！）。
3. **工业界怎么彻底释放 GPU KV Cache 威力？** 正因为看透了这个瓶颈，vLLM、TensorRT-LLM 等生产引擎才会把 **KV Cache + Continuous Batching（增大并发 Batch）+ CUDA Graph（整图打包消除逐算子发射延迟）** 组合使用——当你在 **Proj 3** 把模型放大到 `Qwen2.5-7B`、上下文拉长到数千 token 时，GPU 会迅速跨过调度瓶颈进入访存/算力主导区，KV Cache 将带来数倍到数十倍的真实提速。

---

**接下来试一道阅读题**　给模型一个问题和一篇故事，要求它只回答一个人名。观察续写模型会写出什么，再进入 [08 · 从续写故事到读题作答](08_prepare_sft.md)，亲手构造监督微调数据。
