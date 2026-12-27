# 环境安装指南

支持两种运行方式：Windows 11 + WSL 2（训练、推理在 Windows，沙箱在 WSL 2）或原生 Linux（全程在本机非 root 普通用户下运行）。

---

## 1. 环境需求

- Python：3.10 ~ 3.12
- 显卡（仅验证沙箱无需 GPU）：NVIDIA GPU，显存 ≥ 8 GB
  - RTX 4060 Laptop（8 GB，BF16）：500 题评测约 5 分 35 秒；`train_lora.py` 默认开启梯度检查点，峰值显存约 5 GB
  - RTX 3090（24 GB，BF16）：基座 500 题评测 2 分 36 秒，2 Epochs 微调 12 分 17 秒，微调后 500 题评测 1 分 02 秒
- 磁盘空间：≥ 16 GB（Python 环境约 4 GB、基座权重 3.8 GB、合并后的微调模型 3.8 GB）

---

## 2. 安装依赖

### 2.1 Windows 11 + WSL 2

1. 确认或安装 WSL 2（PowerShell）：

```powershell
wsl --list --verbose
# 尚未安装时在管理员 PowerShell 运行：
# wsl --install -d Ubuntu-24.04
wsl --update
```

若发行版名称不是默认的 `Ubuntu`（例如 `Ubuntu-24.04`），运行脚本前设置环境变量（或在编辑器运行配置中填写）：

```powershell
$env:BASHLAB_DISTRO = "Ubuntu-24.04"
```

2. 在 Ubuntu 终端安装沙箱工具：

```bash
sudo apt update
sudo apt install -y bubblewrap libseccomp2 python3 util-linux git gawk coreutils grep sed findutils
bwrap --version
exit
```

回到 Windows PowerShell，确认 `nobody` 用户可读工作脚本（非默认发行版加 `-d $env:BASHLAB_DISTRO`）：

```powershell
wsl -u nobody --exec id -u
wsl -u nobody --exec /bin/sh -c 'test -r bashlab/worker.py && echo OK'
```

输出 `65534` 和 `OK` 即正常。

3. 配置 Windows Python 虚拟环境：

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"

# 安装匹配本机 CUDA 版本的 PyTorch（示例为 CUDA 12.8）
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
```

### 2.2 原生 Linux（Ubuntu 20.04+）

```bash
sudo apt update
sudo apt install -y bubblewrap libseccomp2 util-linux git coreutils grep sed findutils

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
```

### 2.3 放置基座模型

将 `Qwen3-1.7B` 完整文件放入 `models/Qwen3-1.7B/`，确认包含 `config.json`、`generation_config.json`、分词器文件以及全部 `.safetensors` 权重分片和索引文件。

---

## 3. 验收步骤

1. 运行单元测试（Python 3.11+ 下 10 项全过）：

```powershell
python -m unittest -v
```

2. 验收 500 题参考命令（无需 GPU，应输出 `通过 500/500 题`）：

```powershell
python verify_benchmark.py
```

3. 核查 SFT 数据无评测泄露：

```powershell
python check_overlap.py
```

4. 跑基座评测：编辑 `run_experiment.py` 顶部变量（`MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"`、`SUITE = "smoke"` 或 `"full"`、`OUT_FILE`）直接运行。
5. 跑 LoRA 微调：编辑 `train_lora.py` 顶部超参直接运行，完成后在 `outputs/lora_qwen3_1_7b_adapter/` 输出轻量权重和 `train_log.json`，在 `outputs/lora_qwen3_1_7b/` 导出合并后的完整模型。
6. 跑微调评测：将 `run_experiment.py` 的 `MODEL_DIR` 改为 `ROOT / "outputs" / "lora_qwen3_1_7b"`，换一个 `OUT_FILE` 文件名运行。单题排查可直接改顶部变量运行 `infer.py`。

---

## 4. 常见报错

- 找不到 WSL 发行版：在运行 Python 的同一窗口执行 `wsl -l -v`，确认版本为 2，且 `BASHLAB_DISTRO` 与名称一致。
- `Permission denied` 或找不到 `bashlab/worker.py`：确认在项目根目录启动，且 `nobody` 对目录有读权限，不要改用 `root`。
- `bwrap` 报命名空间权限错误：Windows 下运行 `wsl --update`；原生 Linux 使用非 root 普通用户，并确认系统未禁用非特权 user namespace。
- CUDA 显存不足：评测时在 `run_experiment.py` 调小 `BATCH_SIZE`；训练时保持 `GRADIENT_CHECKPOINTING = True`，在 `train_lora.py` 中改 `BATCH_SIZE = 1`、`GRAD_ACCUM_STEPS = 16`。
