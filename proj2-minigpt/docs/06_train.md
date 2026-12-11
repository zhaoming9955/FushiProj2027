# 06 · `train.py` 精读：Cosine Warmup、AMP 混合精度、梯度裁剪与断点续训

对应代码：[src/train.py](../src/train.py)

## 一、文件功能概述
写完 `model.py` 后，我们拥有了能输出 `(B, T, V)` 打分并计算交叉熵的完整 `MiniGPT`，也通过了全部单元测试。但真正在 GPU 上把 17.6M 参数从初始随机猜测（Loss ≈ `10.89`）训练到能写出通顺英文故事（Loss ≈ `2.18`，PPL < `9`），只靠 Proj 0 里的“固定学习率 + 普通 FP32 五步曲”远远不够：
1. 训练初期梯度方差很大，一上来就用满载学习率 `6e-4` 容易把随机初始化的权重直接冲飞；
2. 词表 `50257` 导致单步 logits 张量 `(32, 256, 50257)` 体积巨大，纯 FP32 既占显存又慢；
3. 云端租卡训练一旦断网或实例抢占，没有断点续训就会前功尽弃。

`train.py` 补齐现代大模型预训练的四大工业组件：**Linear Warmup + Cosine Decay 学习率调度**、**AMP 自动混合精度（BF16 / FP16 + GradScaler）**、**全局梯度裁剪**与**完整断点续训**，并严格执行“验证集确定性选优，测试集结束后仅评一次”的科研规范。

用单步训练循环追踪一次参数更新：

```text
step = 150 (warmup 结束点, lr = 6.00e-4)
  ├── 从 train.bin 采样 x, y: (32, 256) int64  -> 本步共 8,192 tokens
  ├── torch.amp.autocast(cuda, bfloat16) 前向计算 loss
  ├── loss.backward() 反向传播累加梯度
  ├── clip_grad_norm_(params, max_norm=1.0) 限制全局梯度范数（本实验全程稳在 0.62–0.96）
  └── optimizer.step() 按 2D/1D 分组更新权重（2D 衰减 0.1，1D 不衰减）
```

上下游分工：
1. `dataset.py`：提供随机训练批次与确定性验证/测试遍历器；
2. `model.py`：提供 `MiniGPT` 与分组 AdamW 优化器；
3. `train.py`：驱动 3,000 步预训练，产出 `best_model.pth`、`latest_checkpoint.pth`、`metrics.json` 与学习曲线；
4. `generate.py`：加载 `best_model.pth` 完成故事续写与 KV Cache 测速。

---

## 二、各部件及其功能

### 1. `get_lr()`：Linear Warmup + Cosine Decay
```python
if warmup_steps > 0 and step < warmup_steps:
    return max_lr * float(step + 1) / float(warmup_steps)
```
* **前 150 步（线性预热）**：学习率从接近 `0` 匀速爬升到 `6e-4`。原因：AdamW 的二阶矩估计 $v_t$ 在最初几十步样本极少、估计噪声极大，小学习率能给优化器“热身”收集稳定的梯度统计量。
* **第 150–3,000 步（余弦退火）**：按 $\frac{1}{2}(1 + \cos(\pi \cdot \text{progress}))$ 平滑衰减到 `min_lr = 6e-5`。相比阶梯式突降，余弦曲线前期大步跨越山谷、后期细步落入平坦极小值，泛化更好。

### 2. `resolve_amp_dtype()` 与 `GradScaler`：BF16 vs FP16 怎么选？
这是云端 GPU 实战最容易踩坑的地方：

| GPU 架构代表 | `auto` 选择精度 | 是否需要 `GradScaler` | 原因（联动 408 计组浮点数） |
| --- | --- | --- | --- |
| RTX 30/40/50 系、A10/A100 | `torch.bfloat16` | **不需要**（`enabled=False`） | BF16 保留与 FP32 相同的 8 位阶码（动态范围一致），不会下溢成 0 |
| 魔搭免费 T4 / V100 | `torch.float16` | **必须开启**（`enabled=True`） | FP16 阶码仅 5 位，微小梯度极易下溢归零，需先放大 Loss 再 `unscale_` 还原 |
| 本地纯 CPU 冒烟 | `fp32`（关闭 AMP） | 不需要 | 保证无显卡时自测与调试同样畅通 |

> **关键顺序提醒**：使用 `GradScaler` 时，**必须先执行 `scaler.unscale_(optimizer)` 把放大后的梯度还原回真实量级，再执行 `clip_grad_norm_`**；顺序写反会导致裁剪阈值被错误放大数千倍！

### 3. `clip_grad_norm_` 与梯度累积（`grad_accum_steps`）
* **梯度裁剪**：计算所有参数梯度拼接后的全局 L2 范数，若超过 `1.0` 则等比例缩小，保持更新方向不变但步长受控。
* **梯度累积（显存不足时的杀手锏）**：若你的显卡只有 4GB–6GB 显存，把 `--batch-size 32` 改成 `--batch-size 16 --grad-accum-steps 2`（每次 `scaled_loss = loss / grad_accum_steps` 累加两次梯度再 `step()`），就能在**维持完全相同的有效批大小 `8,192 tokens/步`** 的前提下，把峰值显存砍半！

### 4. `evaluate_dataset()`、断点续训与双架构真实训练表现
* **评估防错核对**：`evaluate_dataset()` 开头调用 **`model.eval()` 关闭 Dropout** 并配合 **`@torch.no_grad()` 关闭梯度图**；回到训练循环顶部立刻切回 **`model.train()` 让 Dropout 生效**。
* **断点续训（`--resume`）**：`latest_checkpoint.pth` 同时保存 `model_state_dict`、`optimizer_state_dict`、`scaler_state_dict`、`step` 和 `history`（约 212 MB，是纯权重 `best_model.pth` 71 MB 的 3 倍——因为 AdamW 给每个参数多存了 `m` 和 `v` 两份 FP32 动量！）。
* **本地 RTX 5060（BF16, `B=32, T=256`, 3,000 步）真实对照结果**：

| 架构模式 | 参数量 | Step 0 Val Loss | Step 300 Val PPL | Step 1500 Val PPL | 最终 Best Val Loss (PPL) | 单次 Test Loss (PPL) | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt2`（AbsPos + LayerNorm） | 17.65M | 10.8983 | 34.83 | 11.56 | 2.2461 (`9.45`) | 2.2801 (`9.78`) | 5,084.5 MB |
| **`modern`（RoPE + RMSNorm）** | **17.59M** | **10.8662** | **24.70** | **10.29** | **2.1836 (`8.88`)** | **2.2143 (`9.16`)** | 5,162.6 MB |

---

## 三、设计思考与延伸（联动 Proj 3 显存精算）
你可能好奇：模型总参数只有 `17.6M`（权重本身 FP32 仅 `71 MB`，加梯度和优化器状态合计不过 `~283 MB`），为什么训练时实测峰值显存高达 **~5.1 GB**？

这就是大词表 + 长序列下的**激活值（Activations）与 Logits 显存爆炸**！
在本实验 `B=32, T=256, V=50257` 下，仅最后一层输出 `logits` 就有 $32 \times 256 \times 50257 \approx 4.12 \times 10^8$ 个元素——光是它的 FP32 交叉熵前向/反向缓冲就要吃掉超过 **3 GB** 显存，远超 17.6M 权重本身。

把这份直觉带入 **Proj 3（微调 Qwen2.5-7B）**，你就能瞬间听懂为什么微调 7B 模型不仅要用 **LoRA** 省优化器显存，还要打开 **`gradient_checkpointing`（重算换激活显存）** 与减小 `per_device_train_batch_size` 配合梯度累积！
