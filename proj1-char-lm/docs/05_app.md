# 05 · `app.py` 精读：加载权重与终端交互续写

对应代码：[src/app.py](../src/app.py) ｜ 单元测试：[tests/test_project.py](../tests/test_project.py)

## 一、文件功能概述
训练完 `src/mlp_lm.py` 后，我们得到了包含模型超参、词表与最优权重的 `model.pt`。`src/app.py` 直接导入 `from src.mlp_lm import generate, load_checkpoint`，把训练成果包装成一个开箱即用的终端英文剧本续写工具——对应 Proj 0 的 `src/predict.py`。加载一次模型后，既可以用 `--prefix` 单次快速生成，也可以省略 `--prefix` 进入交互循环，持续输入英文开头并观察不同温度下的续写效果。

---

## 二、各部件及其功能

### 1. `generate_from_checkpoint()` 与 `show_result()`
* `generate_from_checkpoint(path, prefix, max_new_tokens, temperature, seed)`：封装“加载权重 -> 创建固定种子生成器 -> 续写一段”的单次流程，供单次 CLI 模式与单元测试直接调用。
* `show_result(text, ended)`：处理两类常见边界——空前缀第一步就抽到 `<EOS>` 时提示 `模型直接采样到了 EOS。`；耗尽 `max_new_tokens`（默认 `120`）仍未遇到 `<EOS>` 时在末尾打印 `（已到生成长度上限）`。

### 2. `main()`：参数校验与两种运行模式
解析以下命令行参数，并提前校验 `--max-new-tokens >= 1`、`--temperature` 为有限正数、且 `--checkpoint` 文件存在（缺失时通过 `parser.error()` 以退出码 `2` 清晰提示先跑 `python -m src.mlp_lm` 再传 `--checkpoint runs/mlp/model.pt`）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--checkpoint` | `reference/mlp/model.pt` | 模型权重路径；加载自己训练的模型时改为 `runs/mlp/model.pt` |
| `--prefix` | `None` | 省略进入交互模式；传入字符串（含 `""`）则单次生成后退出 |
| `--temperature` | `0.8` | 采样温度，越低越保守、越高越发散 |
| `--max-new-tokens` | `120` | 最多续写字符数（含换行） |
| `--seed` | `42` | 采样随机种子，保证课堂演示可复现 |

三个值得留意的工程细节：
* `torch.set_num_threads(2)`：每次推理只算 `B = 1` 的小张量，限制线程数减少调度开销；
* `if args.prefix is not None:` 而非 `if args.prefix:`：确保 `--prefix ""` 被识别为“无前缀单次生成”，而非误入交互循环；
* **交互循环外加载模型与生成器**：`load_checkpoint()` 与 `torch.Generator().manual_seed(args.seed)` 均建在 `while True:` 外，只读一次磁盘且连续回车每次都推进随机数流、生成新对白；捕获 `(EOFError, KeyboardInterrupt)` 优雅退出。输入含未登录字符的前缀（如 `"Za"`）时，模型内部映射为 `UNK_ID`，但展示结果仍原样保留用户输入的 `"Za"`。

### 3. 常用课堂演示命令
* `python -m src.app --prefix "ROMEO:" --temperature 0.8`：用参考模型单次续写（纯 ASCII 无需 `-X utf8`）；
* `python -m src.app --checkpoint runs/mlp/model.pt`：加载自己训练的模型进入交互模式，输入 `/exit` 退出；
* `python -m src.app --prefix "First Citizen:" --temperature 0.5` 与 `--temperature 1.2`：同前缀对比低温保守与高温发散（高温度会暴露全词表长尾采样易出拼写错误的问题，自然引出 **Proj 2** 的 Top-K / Top-P 截断与 KV Cache）。
