# Proj 2 文件结构与逐文件开发顺序

项目目标：从零用纯 Python + PyTorch 手写一个 **17.6M 参数的 miniGPT** 解码器，在单卡 GPU 上完成 TinyStories 英文短故事预训练，并通过 **Base GPT（绝对位置编码 + LayerNorm）vs Modern GPT（RoPE + RMSNorm）** 架构消融以及 **KV Cache 推理加速对比**，再完成全参数 SFT、四类阅读题与原任务回测，产出一份经得起考研复试深度拷问的**简历 1 号硬核项目**。

开发原则：**每次只开发一个文件**，写之前先在草稿纸上标明张量形状，写完立刻运行该模块自带的自测；其中 `src/attention.py` 核心前向计算**严禁整段让 AI 代写**，必须手写并通过单元测试。

---

## 项目结构

```text
proj2-minigpt/
├── README.md                  # 总览：定位、.venv 环境、真实双架构与 KV Cache 实验结果、深度观察点、排错
├── PREREQUISITES.md           # 开工前必读：Attention 与 √d_k 方差推导、张量形状表、新解锁语法、云端运维
├── DEVELOPMENT.md             # 本文档：文件地图、Day 11–19 排期、接口契约与复盘自测题
├── requirements.txt           # 依赖清单（放宽次版本区间，减少学生装包失败）
├── .gitignore                 # 忽略原始语料、.bin/.json 数据、模型权重及训练断点
├── docs/                      # 逐文件精读讲义（按开发顺序与 src/ 一一对应）
│   ├── 01_config.md
│   ├── 02_prepare_data.md
│   ├── 03_dataset.md
│   ├── 04_attention.md
│   ├── 05_model.md
│   ├── 06_train.md
│   ├── 07_generate.md
│   ├── 08_prepare_sft.md
│   ├── 09_sft_dataset.md
│   ├── 10_sft_train.md
│   └── 11_evaluate_sft.md
├── data/                      # (.gitignore 忽略) 原始文本与 BPE uint16 二进制数据
│   ├── sft/                  # 训练、验证、测试与配对改写 JSONL
│   ├── raw/tinystories_subset.txt
│   ├── train.bin              # 训练集 token 流（仅用于梯度更新）
│   ├── val.bin                # 验证集 token 流（选优与调参）
│   ├── test.bin               # 测试集 token 流（最终仅评估一次）
│   └── meta.json              # 清洗统计、词表与切分元数据
├── src/                       # 核心参考实现（纯 .py，无 .md）
│   ├── __init__.py            # 声明 src 包
│   ├── config.py              # GPTConfig dataclass、预设档位与理论参数估算
│   ├── prepare_data.py        # 镜像流式下载、清洗去重、三分划分与 tiktoken 落盘
│   ├── dataset.py             # np.memmap 零拷贝与 (x, y) 错位 1 步批次构造
│   ├── attention.py           # ★ 核心手撕：RoPE + CausalSelfAttention（含可选 KV Cache）
│   ├── model.py               # RMSNorm、MLP、Pre-LN Block、MiniGPT 与 AdamW 分组
│   ├── train.py               # Cosine Warmup、AMP 混合精度、梯度裁剪、断点续训与双曲线绘图
│   ├── generate.py            # Greedy/Temp/Top-K/Top-P 采样、KV Cache 测速与交互续写
│   ├── prepare_sft.py         # 按故事事实出题与切分
│   ├── sft_dataset.py         # 答案监督与动态补齐
│   ├── sft_train.py           # 全参数微调与原故事复习
│   └── evaluate_sft.py        # 贪心作答、改写评测与原故事回测
├── demo.py                    # 续写、阅读问答、微调前后对比
├── tests/
│   ├── test_sft.py            # 拆分、标签、优化器、评分等 6 项测试
│   └── test_attention.py      # 5 项单元测试：前后向因果零泄漏、RoPE 相对位置性、KV Cache 等价、RMSNorm
└── checkpoints/               # 实验产物（权重由 .gitignore 排除，曲线与指标留存展示）
    ├── comparison_curve.png   # Base GPT vs Modern GPT 验证 Loss / PPL 叠加对比图
    ├── kv_cache_speedup.png   # 无 Cache vs 有 Cache 延迟与加速比柱状图
    ├── gpt2/                  # Base GPT 指标、曲线与本地权重
    ├── sft/                   # 权重、训练记录、评分、逐题结果、四联图
    └── modern/                # Modern GPT 指标、曲线、样张、KV 基准与本地权重
```

---

## 实际开发顺序（Day 11–19，共 34 小时）

所有命令均在项目根目录 `proj2-minigpt/` 下激活本地 `.venv` 环境后执行。

建议前 6 天用 24 小时完成预训练与推理，最后 3 天用 10 小时完成微调和回测。下面是参考版命令。

| 阶段 | 文件 | 写之前先确认它负责什么 | 写完怎么验收 |
| --- | --- | --- | --- |
| Step 0 · Day 11 上午 | `requirements.txt`、`.gitignore`、`src/__init__.py` | 装齐依赖、确认 `nvidia-smi` 与 `tiktoken`、配置大文件与权重忽略规则。 | `git check-ignore data/train.bin checkpoints/gpt2/best_model.pth`。 |
| Step 1 · Day 11 下午 | [src/config.py](src/config.py) | `@dataclass` 封装超参，拦截 `n_embd % n_head != 0`，核对 $12 L d^2 + V d$ 参数量。 | `python -m src.config`：输出 `gpt2` 17.65M / `modern` 17.59M，非法配置报错。 |
| Step 2 · Day 12 上午 | [src/prepare_data.py](src/prepare_data.py) | 清洗残句、文档级去重、按 90/5/5 划分并用 `tiktoken("gpt2")` 存为 `uint16` `.bin`。 | `python -m src.prepare_data`：过滤残句并通过离线自测，生成三份 `.bin`。 |
| Step 3 · Day 12 下午 | [src/dataset.py](src/dataset.py) | 用 `np.memmap` 零拷贝映射 `.bin`，切出错位 1 步的 `(x, y)` 训练批与确定性评估批。 | `python -m src.dataset`：验证 `(B, T)` 为 `int64` 且 `x[:, 1:] == y[:, :-1]`。 |
| Step 4 · Day 13 | [src/attention.py](src/attention.py)（**禁 AI 代写**） | 手撕 `q/k/v/o_proj` 多头拆分、$\frac{1}{\sqrt{d_k}}$ 缩放、下三角因果掩码与 `.contiguous().view`。 | `python -m src.attention`：改动未来位，历史位输出零变化。 |
| Step 5 · Day 14 | [src/model.py](src/model.py) + [tests/test_attention.py](tests/test_attention.py) | 组装 Pre-LN Block、权重共享、残差缩放初始化与 AdamW 2D/1D 分组；先打通 `gpt2` 基线。 | `python -m src.model` 且 `python -m unittest tests/test_attention.py -v` 全绿。 |
| Step 6a · Day 15 | [src/train.py](src/train.py)（Base GPT 预训练） | 编写 Cosine LR Warmup、AMP 混合精度、梯度裁剪与断点续训，上单卡 GPU 跑通 3,000 步。 | 先跑 `python -m src.train --smoke-test`，再跑 `python -m src.train --arch gpt2`。 |
| Step 6b · Day 16 上午 | **架构魔改**（RoPE + RMSNorm）+ 对比训练 | 补全 `apply_rotary_emb` 与 `RMSNorm`，切换 `--arch modern` 跑同口径 3,000 步。 | `python -m src.train --arch modern` 自动刷新 `checkpoints/comparison_curve.png`。 |
| Step 7 · Day 16 下午 | [src/generate.py](src/generate.py)（解码 + KV Cache） | 实现 Greedy/Temp/Top-K/Top-P 采样与两阶段 KV Cache，验证数值等价并实测加速比。 | 依次跑 `--smoke-test`、`--benchmark-kv`、`--demo-sampling` 与交互续写。 |
| Step 8 · Day 17 | [构造问答](docs/08_prepare_sft.md) | 检查四元组互斥，确保每题唯一解。 | `python -m src.prepare_sft`，核对四份 JSONL。 |
| Step 9 · Day 17 | [监督标签](docs/09_sft_dataset.md) | 先手算首个答案所在位置。 | `python -m src.sft_dataset`，对照短样本的 padding。 |
| Step 10 · Day 18 | [全参数训练](docs/10_sft_train.md) | 恢复基座，复习原故事，按验证损失选优。 | `python -m src.sft_train`，检查 `checkpoints/sft/metrics.json`。 |
| Step 11 · Day 19 | [对照评测](docs/11_evaluate_sft.md) | 固定解码方式，测原问题、改写和 TinyStories。 | `python -m src.evaluate_sft` 与 `python demo.py`，现场演示一道错题。 |
| 结项 · Day 19 | [README.md](README.md) & Git 提交 | 填入真实实测指标、曲线、生成样张与 408 显存/架构解读，核对忽略规则后提交。 | `python -m unittest discover -s tests -v` 通过，核对逐题结果与 `git status`。 |

---

## 核心接口与实验口径约定

* **`GPTConfig`**：默认 17.6M 档位（`vocab_size=50257`, `block_size=256`, `n_layer=6`, `n_head=4`, `n_embd=256`, `head_dim=64`, `dropout=0.1`, `bias=False`）；支持 `arch_mode="gpt2"` 与 `"modern"`。
* **`MemmapTokenDataset`**：读取 `np.uint16` `.bin` 文件，返回 `(x, y)` 形状均为 `(B, T)`、`dtype=torch.int64`；训练用 `sample_batch` 随机采窗，验证/测试用 `iter_eval_batches` 确定性无重叠全量扫描。
* **`CausalSelfAttention`**：显式定义 `q_proj`、`k_proj`、`v_proj`、`o_proj`；输入 `(B, T, C)` 输出 `((B, T, C), (k, v))`；掩码和 Softmax 在 `float32` 中完成，既防 FP16 溢出又保证未来位置权重严格为 `0`。
* **`MiniGPT`**：`wte` 与 `lm_head` 权重共享；残差出口层（`o_proj` / `fc_down`）按 `0.02 / sqrt(2 * n_layer)` 初始化；`configure_optimizers` 严格把 2D 参数（`weight_decay=0.1`）与 1D 参数（`weight_decay=0.0`）分离。
* **对照实验口径**：两套架构共用完全相同的 TinyStories 子集（Train 1,423,435 / Val 78,886 / Test 77,592 tokens）、随机种子 `42`、`batch_size=32`、`max_steps=3000`、`max_lr=6e-4`、`min_lr=6e-5`、`warmup_steps=150`、`grad_clip=1.0`。

---

## 微调阶段的复盘

- 为什么只监督答案也能更新词嵌入？画出一道题的因果注意力路径。
- 固定模板满分时，改写地点题为什么只答对 15 题？用前端重现，再给出一种验证猜想的方法。
- 只改变是否混入原语料时，应该同时记录哪些指标？写出原问法、改写题和原任务 PPL 三列再开始实验。

## 课堂自测与复盘问题（考研复试高频追问）

1. **手算方差与维度**：设 `B=4, T=16, C=256, n_head=4`，写出 `q_proj(x)` 拆分多头到 `o_proj` 输出每一步的张量形状，并用 408 概率论证明为何点积必须除以 $\sqrt{d_k} = 8$。
2. **因果零泄漏检验**：为什么“训练 Loss 降得飞快”有时反而是灾难信号？说出两种不靠肉眼看代码就能自动化抓出未来信息泄漏的测试方法。
3. **架构取舍**：解释 Pre-LN 与 Post-LN 的梯度流差异，以及 `Modern GPT` 用 RoPE + RMSNorm 替代绝对位置编码 + LayerNorm 后带来了哪些收益。
4. **KV Cache 账本**：假设把 `batch_size=1, block_size=256, n_layer=6, n_head=4, head_dim=64` 的 `bf16` KV Cache 完整存满，手算它占用了多少 KB 显存？如果换成 7B 模型、上下文长度 32K，显存会涨到多少？
5. **衔接 Proj 3（LoRA 微调与显存精算）**：本项目里你已经手写了 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`fc_up`、`fc_down` 并看到 17.6M 模型在单卡上的实测显存。进入 **Proj 3** 微调 `Qwen2.5-7B`（参数量扩大约 400 倍）时，全参训练的权重 + 梯度 + AdamW 状态显存为什么会直接撑爆单张 24G 显卡？LoRA 又是怎样只往这些投影矩阵旁挂接低秩适配器 $W_0 + \frac{\alpha}{r}BA$ 来省下绝大部分显存的？
