# 06 · `tests/test_project.py` 精读：9 项手算单元测试如何钉住关键边界

对应代码：[tests/test_project.py](../tests/test_project.py)

## 一、文件功能概述
深度学习代码里最危险的 Bug 往往**不会报错崩溃**，而是安静跑完却给出虚假的 Loss——比如跨段拼接滑窗、先建词表再划分造成泄漏、重复字符对漏计、加载权重后忘了切 `model.eval()` 导致 BatchNorm 推理失真。

与 Proj 0 把冒烟自测写在各脚本末尾不同，Proj 1 将全项目最容易写错的 **9 项核心不变量**集中在 `tests/test_project.py` 中，全部使用**纸上 1 分钟能手算对的纯 ASCII 小样本**（`V = 2 ~ 8`、`T = 2 ~ 3`），CPU 上几秒即可跑完。课堂上可按开发节奏用 `-k` 逐项验证：

```powershell
python -m unittest discover -s tests -v              # 运行全部 9 项
python -m unittest discover -s tests -k test_mlp -v # 只跑指定测试
```

---

## 二、9 项单元测试全景速查

| 序号 | 测试方法名 | 覆盖文件 | 锁死的核心不变量 | 能抓出的典型 Bug |
| ---: | --- | --- | --- | --- |
| 1 | `test_windows_include_newline_and_eos_without_crossing_blocks` | `src/lm_data.py` | `["a\nb", "c"]` 在 `T=2` 下产出 6 组精确 `(X, Y)` 且为 `torch.long` | 原地改写窗口列表、漏 `\n` 或 `<EOS>`、两段之间未重置 `<BOS>` |
| 2 | `test_whole_blocks_split_before_building_vocab` | `src/lm_data.py` | 10 段单字符样本确定性 8:1:1 划分；仅训练集建词表，验证集独有字符映为 `<UNK>` | 先建词表再划分导致泄漏；打乱未固定种子 |
| 3 | `test_repeated_pairs_accumulate_and_smoothing_handles_empty_row` | `src/lm_data.py` + `src/bigram_count.py` | 重复对 `(0, 1)` 准确累加为 `2`；空行平滑得 `[0.5, 0.5]`；手算 NLL 精确匹配 | 误用 `counts[i, j] += 1` 丢重复计数；空行出 `NaN`；漏 `keepdim=True` |
| 4 | `test_bos_cannot_be_sampled` | `src/lm_data.py` | 即使 `logits[BOS]=100.0` 也绝不抽到 `0`，且原 `logits` 张量不被改写 | 生成时吐出 `<BOS>`；遮罩前漏写 `.clone()` 污染原张量 |
| 5 | `test_linear_model_converges_to_smoothed_count_solution` | `src/bigram_nn.py` | `2×2` 小表 500 步 SGD 收敛到解析概率（误差 `< 0.0002`），`analytic_logits` 一致 | 漏 `zero_grad()`、`Linear` 未设 `bias=False`、交叉熵错传概率 |
| 6 | `test_mlp_shape_and_nearly_uniform_initial_predictions` | `src/mlp_lm.py` | 输出形状 `(2, 8)`，初始交叉熵落在 `ln(8) ± 0.02` | `flatten` 维度错、忘记对输出层权重乘 `0.01` |
| 7 | `test_checkpoint_roundtrip_preserves_eval_logits` | `src/mlp_lm.py` | 更新过 BN 后存盘再加载：词表一致、`restored.training` 为 `False`、前向 logits 相等 | 漏存 `config`/`vocab` 或加载后漏调 `model.eval()` |
| 8 | `test_cli_accepts_prefix_with_unknown_character` | `src/app.py` + `src/mlp_lm.py` | 含 OOV 字符前缀 `"Za"` 不报错、原样保留 `"Za"` 并正确识别 `<EOS>` | 查表用 `ids[char]` 报 `KeyError`；展示前缀错替成 `"<UNK>a"` |
| 9 | `test_missing_checkpoint_message_names_the_training_output` | `src/app.py` | 传入不存在路径时，子进程退出码为 `2`，`stderr` 含 `--checkpoint runs/mlp/model.pt` | 未校验文件直接刷原始 Traceback，缺少修复引导 |

---

## 三、两个值得学生借鉴的测试技巧
1. **用极端偏置制造 100% 确定性（测试 8）**：随机采样原本难以断言结果，测试通过 `output.weight.zero_()`、`output.bias.fill_(-100)` 并令 `bias[EOS_ID] = 100`，强制模型第一步必抽 `<EOS>`，从而精准检验未知字符前缀 `"Za"` 的编码与回显逻辑。
2. **用子进程做黑盒 CLI 验收（测试 9）**：直接通过 `subprocess.run` 启动真实命令行进程，验证学生在终端输错权重路径时看到的退出码与中文提示完全符合预期。

> **衔接 Proj 2**：这种“先用极小张量写死数学不变量，再跑大语料训练”的习惯，会直接延伸到 **Proj 2 的 `tests/test_attention.py`**——用前后向扰动测试严格证明因果注意力掩码对未来位置零泄漏。
