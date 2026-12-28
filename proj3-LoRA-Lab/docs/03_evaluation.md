# 评测验证方法

评估一条 Bash 命令对不对，不能简单拿它和标准答案做字符串比对。同一件事往往有多种完全正确的写法，例如 `sort -u a.txt` 和 `sort a.txt | uniq`、`wc -l < a.txt` 和 `cat a.txt | wc -l` 都能得出相同结果，按字面比对会误杀正确回答。

评测程序检查工具调用格式，把合规的命令放进隔离沙箱执行，然后对照实际输出和预期输出。以 [read-005](../README.md#读懂一条调用) 为例，两份日志都要取对开头两行。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/progression/07-model-3.svg#still">
  <img width="100%" src="../../assets/progression/07-model-3.svg" alt="模型生成 head -n 2 weather_02.log。A、B 两份日志内容不同，取出的前两行分别与预期相符。">
</picture>

---

## 1. 两阶段判分

### 阶段一：协议校验（`bashlab/scoring.py`）

下面四项都通过，程序才会把命令交给沙箱。

1. **是否被截断（`truncated`）**：生成达到了 `max_new_tokens = 256` 仍没输出结束符 `<|im_end|>`，说明话没说完，直接判错。
2. **协议格式是否合法（`invalid_format` / `missed_call`）**：去掉首尾空白后，整段回复必须严格匹配单个 `<tool_call>...</tool_call>`，不能前后加解释文字，也不能一轮输出两个调用。内部 JSON 不能包含重复键（例如 `{"name":"a","name":"b"}`），顶层键必须恰好是 `{"name", "arguments"}`。如果没写任何标签且不像残缺 JSON，归类为 `missed_call`（模型当成普通聊天回答了）；否则归类为 `invalid_format`。
3. **工具名是否正确（`wrong_tool`）**：`name` 字段必须等于 `"bash"`。
4. **参数是否符合 Schema（`invalid_arguments`）**：用 `data/bash_smoke/tools.json` 定义的 JSON Schema 检查 `arguments`，确认它只含一个非空字符串字段 `command`、没有拼错键名或夹带多余字段。

### 阶段二：双环境执行（`bashlab/worker.py`）

通过全部协议检查后，才把 `command` 交给沙箱执行。每道题都配了 **2 组文件内容不同的独立测试目录**。同一条命令必须在这两组目录中各跑一次，且两组输出全部精确匹配，整题才算通过（`passed = True`）。

为什么要跑两组环境？假如某道题只有一份测试文件且行数固定是 `5`，模型不需要真写命令，随便猜一条 `echo 5` 也能蒙混过关。正式集 500 题中，除 4 道本身就是拆分固定路径字符串的题目（`work-037`~`work-040`）外，其余 496 题两组环境的期望输出都不同，靠背答案或硬编码 `echo` 无法通过。

---

## 2. 沙箱隔离边界

模型生成的文本属于不可信代码——小模型微调前后都可能误写出删文件、死循环、读写宿主目录的命令，绝不能直接在自己的电脑终端里裸跑。

沙箱（Sandbox）就是给每条命令单独搭一个一次性“小黑屋”，命令跑完立刻销毁。工作进程启动时会运行隔离自检探针 `probe()`，只要有一项隔离没生效就直接报错停止，绝不退回宿主机执行：

- **非特权身份**：Windows 下在 WSL 2 中使用 Linux 内置的最低权限账号 `nobody`（UID 65534）；原生 Linux 下使用普通非 root 账号，从权限根源禁止修改系统文件。
- **文件系统隔离（Bubblewrap 只读挂载）**：命令看到的根目录是临时拼出来的——只有系统命令库（`/usr/bin`、`/usr/lib`、`/usr/lib64`）和当前题目的目录以**只读**方式挂进去，尝试修改或删除题目文件会直接收到系统错误 `EROFS`（只读文件系统）。同时给一个独立的小内存盘 `/tmp` 供管道临时文件使用，宿主机上的 `/home`、`/mnt`（Windows 磁盘）、`/root`、`/proc`、`/run` 全部不可见。
- **网络阻断（seccomp）**：在 Linux 内核层挂入 seccomp 过滤规则，拦截 `socket`、`connect`、`io_uring_setup` 三个系统调用并直接返回权限拒绝（`EPERM`），叠加 `--unshare-all` 独立网络命名空间，彻底阻断联网和跨宿主通信。
- **资源上限（`prlimit` + 墙钟超时）**：防止 `yes` 或死循环卡死评测机。单次执行限制 CPU 时间 3 秒、虚拟内存 512 MiB、单文件最大 128 KiB、最多打开 128 个文件，Python 外层再加 6 秒墙钟超时，超时即强杀并判 `timeout`。
- **固定运行环境**：强制设置 `LC_ALL=C` 统一字节序排序规则，命令通过 `/bin/bash --noprofile --norc -o pipefail -c <command>` 执行。其中 `-o pipefail` 很关键：默认 Bash 管道只看最后一段命令的退出码（例如 `cat 不存在.txt | wc -l` 默认返回 0），开启 `pipefail` 后管道里任何一段出错都会暴露出来。

---

## 3. 输出比对规则

在 Linux 里，每条命令跑完会产生三样东西：**标准输出（`stdout`）**、**标准错误（`stderr`）**和**退出码（`exit_code`，0 代表正常，非 0 代表异常）**。单组环境的判分规则如下：

1. 换行规范化：只把 Windows 风格的 `\r\n` 统一转成 `\n`，其余前导空格、空行、行顺序和末尾换行全部逐字符严格比对。
2. 报错即判错：只要 `stderr` 有任何非空白内容，或退出码非 0，记为 `execution_error`。
3. `grep` 零匹配例外：在 Linux 约定中，`grep` 没搜到任何匹配行时会返回退出码 1（而 `stderr` 为空），这并不算语法报错。当命令里包含 `grep` 且退出码为 1 且无 `stderr` 时，不直接判执行错误，继续比对 `stdout`（例如期望就是空输出时就能正确判通过）。
4. 无报错且 `stdout == expected` 记为 `ok`，否则记为 `wrong_output`。

---

## 4. 评测指标

评测脚本会在报告 JSON 的 `summary` 字段自动汇总以下指标，用来诊断模型短板：

- **`task_accuracy`**：整题通过率 $\frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\text{passed}_i)$，是最终成绩。
- **`valid_calls`**：通过协议和 Schema 校验、真正进入沙箱执行的题数。如果 `valid_calls` 很低，说明模型连 `<tool_call>` 格式都还没学会；如果 `valid_calls` 接近满额但 `task_accuracy` 不高，说明格式已经过关，瓶颈在命令语义。
- **`reasons`**：每种结果的题目数分布（`ok`、`wrong_output`、`execution_error`、`invalid_format`、`truncated`、`timeout`、`missed_call`、`wrong_tool`、`invalid_arguments`）。
- **`by_category`**：26 个细分类别的逐项通过率，方便定位哪类命令最薄弱。

做微调前后对照实验时，必须保证下列外部条件完全固定，才能确认分数变化确实来自模型权重：
- `bashlab/model.py` 中的 `SYSTEM` 提示词；
- `data/bash_smoke/tools.json` 工具定义；
- 推理超参 `thinking = False`、`do_sample = False`（关闭随机采样）、`max_new_tokens = 256`、`batch_size = 24`。
