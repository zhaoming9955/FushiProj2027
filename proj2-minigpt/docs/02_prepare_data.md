# 02 · `prepare_data.py` 精读：语料清洗、去重与 BPE 二进制落盘

对应代码：[src/prepare_data.py](../src/prepare_data.py)（数据准备脚本；学生课堂可运行它一键生成 `.bin`，或直接使用讲师下发的三份 `.bin` 文件）

## 一、文件功能概述
写完 `config.py` 后，我们敲定了模型结构与 `vocab_size = 50257` 的 `gpt2` BPE 口径。但手头还没有能喂给 GPU 高速读取的 token 序列文件。如果像 Proj 0 那样每次训练都临时读纯文本再做分词，面对百万级 token 会白白浪费启动时间与内存。

`prepare_data.py` 负责一次性完成**获取原始语料 -> 拆分清洗 -> 文档级去重 -> 90%/5%/5% 三分划分 -> `tiktoken` BPE 编码 -> `np.uint16` 二进制落盘**。

用一个贯穿全篇的极简例子看数据形态演变：

```text
原始文本切片：
"u don't have to be scared...<|endoftext|>Once upon a time, Milo smiled.<|endoftext|>Once upon a time,   Milo smiled."
```

经过本文件处理后：
1. 首段半截残句 `"u don't..."`（小写开头）被 `_looks_like_clean_start()` 自动拦截丢弃；
2. 后两篇仅空格差异的重复故事被归一化去重，只保留 1 篇；
3. 干净故事经 `tiktoken`（`gpt2`）编码并在篇末追加 `<|endoftext|>`（编号 `50256`），变成整数数组 `[7454, 2402, 257, 640, ..., 50256]`；
4. 以每个 token 仅占 2 字节的 `np.uint16` 格式写入 `data/train.bin`、`data/val.bin`、`data/test.bin`。

上下游分工：
1. `prepare_data.py`：离线预处理一次，把纯文本压缩成紧密排布的 `uint16` 整数流与 `meta.json`；
2. `dataset.py`：通过 `np.memmap` 零拷贝映射这三个 `.bin` 文件，按需切出 `(B, T)` 批次。

---

## 二、各部件及其功能

### 1. `download_tinystories_slice()`：镜像流式截取
* 默认优先尝试国内可直连的 `hf-mirror.com`，失败自动回退到 `huggingface.co`，拉取开源英文短故事集 `TinyStoriesV2-GPT4-valid.txt` 的前 `6.5 MB` 到 `data/raw/tinystories_subset.txt`。
* **工程细节**：流式截取到 `6.5 MB` 时，文件末尾很可能停在某篇故事的半句话中间。代码通过 `raw_bytes.rfind(b"<|endoftext|>")` 向前对齐到最后一个完整分隔符，彻底杜绝末尾残篇。

### 2. `_looks_like_clean_start()` 与 `split_and_clean_docs()`：为什么不能下完就训？
实测查看 `TinyStoriesV2-GPT4-valid.txt` 的第 1 字节就会发现，上游文件开头正好是一段被截断的残句 `"u don't have to be scared..."`！如果不做清洗，模型第一眼看到的样本就是残缺语料。
* 拆分规则：优先按 `<|endoftext|>` 切篇；如果同学用 `--input` 传入不含该标记的自定义文本（如公版小说），则自动回退到按空行 `\n\n` 拆段。
* 过滤规则：剔除短于 `min_chars=80` 的片段和不是以大写字母/引号/汉字开头的残句。
* 防泄漏去重：将空白字符折叠并转小写作为 `dedup_key`，**必须在划分 Train / Val / Test 之前完成去重**，否则同一篇故事同时落入训练集和验证集就会虚报低 Loss。

真实运行 `python -m src.prepare_data` 的清洗与划分统计：

| 数据集 | 故事篇数 | BPE Token 数 | 平均篇长（tokens/篇） | `.bin` 体积 |
| --- | ---: | ---: | ---: | ---: |
| `train.bin` | 7,189 | 1,423,435 | 198.0 | 2.85 MB |
| `val.bin` | 399 | 78,886 | 197.7 | 0.16 MB |
| `test.bin` | 399 | 77,592 | 194.5 | 0.16 MB |
| **合计（过滤残句 1、过短 1）** | **7,987** | **1,579,913** | **197.8** | **3.16 MB** |

> 观察平均篇长 `198.0 tokens` 与我们设定的上下文窗口 `block_size = 256`：几乎每一个训练窗口都能完整看到一整篇故事的起因、经过、结果和结尾标记 `<|endoftext|>`，这是 17.6M 模型能学会完整叙事结构的关键数据条件。

### 3. `encode_docs_to_uint16()`：为何存 `uint16` 与 `encode_ordinary`？
* **为何选 `np.uint16`**：`uint16` 取值范围是 `0 ~ 65535`，刚好覆盖 `gpt2` 的 `50257` 个 token（最大编号 `50256`）。相比默认的 `int64`（8 字节/token），文件体积和磁盘 I/O 直接缩小 **4 倍**（158 万 tokens 仅占 3.16 MB）。
* **为何用 `encode_ordinary()`**：如果某篇自定义语料正文中恰好出现字面文本 `"<|endoftext|>"`，`enc.encode()` 默认会抛异常；`encode_ordinary()` 把正文当作纯文本编码，再由我们显式在篇末 `all_ids.append(enc.eot_token)`，保证文档边界严格可控。
* **篇末的 `<|endoftext|>`** 标出故事的边界。在 [Proj 3 的多轮对话](../../proj3-LoRA-Lab/chapters/04-mask.md)里，每轮助手回复也有结束标记。写完一次工具调用就要停下，等程序回填结果。

### 4. `run_self_test()`：离线内存自测
构造包含“小写开头残句 + 过短片段 + 空白差异重复句 + 5 篇正常故事”的合成语料，无需联网即可验证全部清洗、去重、无交集划分与 `uint16` 往返编解码断言。

---

## 三、设计思考与延伸
这里把 TinyStories 编成 `gpt2` 的词元编号，再用 `uint16` 写入文件。[Proj 3 的 Qwen3 评测记录](../../proj3-LoRA-Lab/records/base.jsonl)里，`eos_token_id` 是 `151645`，单是这个编号就超过了 `uint16` 的上限。下个项目用 JSONL 保存原始对话，运行时再交给分词器处理。
