"""Qwen3-1.7B 纯 PyTorch LoRA 微调脚本（教学版）。

直接修改顶部配置，在编辑器中运行本文件即可开始训练（无需命令行传参）。
只依赖 torch 与 transformers，训练结束后自动保存轻量 LoRA 权重并合并导出完整模型。
"""

import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from check_overlap import check_files

ROOT = Path(__file__).resolve().parent
IGNORE_INDEX = -100


# ===========================================================================
# 配置区：做对照实验时直接修改这里的变量即可
# ===========================================================================
MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
TRAIN_FILE = ROOT / "data" / "sft" / "train.jsonl"
VAL_FILE = ROOT / "data" / "sft" / "val.jsonl"
OUTPUT_DIR = ROOT / "outputs" / "lora_qwen3_1_7b"              # 合并后的完整模型目录（直接用于 run_experiment.py）
ADAPTER_DIR = ROOT / "outputs" / "lora_qwen3_1_7b_adapter"     # 轻量 LoRA 权重与训练日志

# LoRA 结构参数
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# 训练超参数（默认针对 8 GB 显存笔记本 GPU，等效批大小 = BATCH_SIZE * GRAD_ACCUM_STEPS = 16）
EPOCHS = 2
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
MAX_SEQ_LEN = 512
GRADIENT_CHECKPOINTING = True
SEED = 2026

# 日志、验证与保存
LOG_EVERY_STEPS = 10
EVAL_EVERY_STEPS = 50
CHECK_OVERLAP = True
SAVE_MERGED_MODEL = True


# ===========================================================================
# 1. LoRA 核心实现：y = Wx + (alpha / r) * B(A(dropout(x)))
# ===========================================================================
class LoRALinear(nn.Module):
    """冻结原线性层，在旁边并联低秩矩阵 A 和 B。"""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        # 低秩参数用 FP32 保存以保证微调梯度稳定；A 用 Kaiming 初始化，B 全零初始化（初始增量为 0）
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base(x)
        lora_in = self.dropout(x).to(self.lora_a.dtype)
        delta = (lora_in @ self.lora_a.t() @ self.lora_b.t()) * self.scaling
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def merge(self):
        """将低秩增量合并回原权重，返回普通 nn.Linear。"""
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
        return self.base


def inject_lora(model, target_modules=TARGET_MODULES, rank=LORA_RANK, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
    """冻结基座全部参数，并把目标线性层替换为 LoRALinear。"""
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_modules)
    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        parent_name, _, leaf_name = name.rpartition(".")
        if leaf_name not in targets:
            continue
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf_name, LoRALinear(module, rank, alpha, dropout))
        count += 1

    if count == 0:
        raise ValueError(f"模型中未找到目标线性层：{target_modules}")
    return count


def merge_lora(model):
    """将模型内所有 LoRALinear 合并回原始 nn.Linear。"""
    count = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent_name, _, leaf_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf_name, module.merge())
        count += 1
    return count


def get_lora_weights(model):
    """复制当前所有可训练 LoRA 权重到 CPU。"""
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def set_lora_weights(model, weights):
    """将保存的 LoRA 权重快照恢复到模型中。"""
    params = dict(model.named_parameters())
    for name, tensor in weights.items():
        params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))


# ===========================================================================
# 2. 数据加载与 Assistant-Only 损失掩码
# ===========================================================================
def encode_jsonl(path, tokenizer, max_seq_len=MAX_SEQ_LEN):
    """读取 JSONL 并编码为 (input_ids, labels) 列表，仅对 assistant 回复计算 loss。"""
    samples = []
    eos_id = tokenizer.eos_token_id

    with path.open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record["messages"]
            if [m["role"] for m in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"{path}:{line_no} 必须包含 system / user / assistant 三轮消息")

            # 前缀与推理（bashlab/model.py）保持同一聊天模板，并全部掩码为 -100 不算 loss
            prompt_ids = tokenizer.apply_chat_template(
                messages[:2],
                tools=record.get("tools"),
                enable_thinking=False,
                add_generation_prompt=True,
                tokenize=True,
            )
            answer_ids = tokenizer.encode(messages[2]["content"], add_special_tokens=False) + [eos_id]

            input_ids = (prompt_ids + answer_ids)[:max_seq_len]
            labels = ([IGNORE_INDEX] * len(prompt_ids) + answer_ids)[:max_seq_len]
            if any(x != IGNORE_INDEX for x in labels):
                samples.append((input_ids, labels))

    if not samples:
        raise ValueError(f"未从 {path} 编码出有效样本")
    return samples


def collate_batch(batch, pad_id):
    """按当前批次最长序列动态右填充。"""
    max_len = max(len(ids) for ids, _ in batch)
    input_ids, attention_mask, labels = [], [], []
    for ids, lbl in batch:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)
        labels.append(lbl + [IGNORE_INDEX] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# ===========================================================================
# 3. 验证与训练主流程
# ===========================================================================
@torch.inference_mode()
def evaluate_loss(model, loader, device):
    """按有效监督 token 数加权计算验证集平均 loss。"""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(**batch).loss.item()
        valid_tokens = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum().item())
        total_loss += loss * valid_tokens
        total_tokens += valid_tokens

    if was_training:
        model.train()
    return total_loss / max(total_tokens, 1)


def set_seed(seed):
    """固定 Python 与 PyTorch 随机种子，保证批序和初始化可复现。"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(tokenizer):
    """加载训练集与验证集 JSONL，返回动态填充的 DataLoader。"""
    train_data = encode_jsonl(TRAIN_FILE, tokenizer)
    val_data = encode_jsonl(VAL_FILE, tokenizer)
    collate = lambda batch: collate_batch(batch, tokenizer.pad_token_id)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate)
    return train_loader, val_loader


def build_lora_model(device, base_dtype):
    """加载基座模型、注入 LoRA 并按需开启梯度检查点，返回 (model, trainable_params)。"""
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=base_dtype, local_files_only=True).to(device)
    model.config.use_cache = False

    injected = inject_lora(model)
    if GRADIENT_CHECKPOINTING:
        # 基座参数冻结时必须开启输入梯度，否则 gradient checkpointing 会断链
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in trainable_params)
    print(
        f"已注入 {injected} 层 LoRA | 可训练参数: {trainable_num:,} / {total_params:,} "
        f"({trainable_num / total_params:.2%})",
        flush=True,
    )
    return model, trainable_params


def run_epoch(model, train_loader, val_loader, trainable_params, optimizer, scheduler, device, epoch, total_steps, state):
    """执行单个 epoch 的梯度累积更新、训练日志记录与周期性验证。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(train_loader)
    loss_sum = 0.0
    micro_count = 0

    bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for idx, batch in enumerate(bar, 1):
        remaining = num_batches - ((idx - 1) // GRAD_ACCUM_STEPS) * GRAD_ACCUM_STEPS
        accum_denom = min(GRAD_ACCUM_STEPS, remaining)

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        loss = model(**batch).loss
        (loss / accum_denom).backward()

        loss_sum += loss.item()
        micro_count += 1
        if idx % GRAD_ACCUM_STEPS != 0 and idx != num_batches:
            continue

        torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        state["step"] += 1
        step = state["step"]
        train_loss = loss_sum / micro_count
        loss_sum = 0.0
        micro_count = 0
        lr = scheduler.get_last_lr()[0]
        bar.set_postfix(step=step, loss=f"{train_loss:.4f}", lr=f"{lr:.2e}")

        if step % LOG_EVERY_STEPS == 0 or step == total_steps:
            state["logs"].append({"step": step, "epoch": epoch, "train_loss": round(train_loss, 4), "lr": round(lr, 8)})

        if step % EVAL_EVERY_STEPS == 0 or step == total_steps:
            val_loss = evaluate_loss(model, val_loader, device)
            state["logs"].append({"step": step, "epoch": epoch, "val_loss": round(val_loss, 4)})
            tag = ""
            if val_loss < state["best_val_loss"]:
                state["best_val_loss"] = val_loss
                state["best_weights"] = get_lora_weights(model)
                tag = " *best*"
            print(f"\n[step {step}/{total_steps}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f}{tag}", flush=True)


def save_results(model, tokenizer, best_weights, logs):
    """恢复验证集最优权重，保存适配器与训练日志，并按配置合并导出完整模型。"""
    set_lora_weights(model, best_weights)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, ADAPTER_DIR / "lora_adapter.pt")
    (ADAPTER_DIR / "train_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存轻量 LoRA 适配器 -> {ADAPTER_DIR}", flush=True)

    if SAVE_MERGED_MODEL:
        model.eval()
        merged = merge_lora(model)
        model.config.use_cache = True
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"已合并 {merged} 层并导出完整模型 -> {OUTPUT_DIR}", flush=True)


def train():
    set_seed(SEED)
    if CHECK_OVERLAP:
        check_files([TRAIN_FILE, VAL_FILE])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device == "cuda" else torch.float32
    )
    print(f"设备: {device} | 基座精度: {base_dtype}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_loader, val_loader = build_dataloaders(tokenizer)
    model, trainable_params = build_lora_model(device, base_dtype)

    total_steps = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS) * EPOCHS
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    init_val = evaluate_loss(model, val_loader, device)
    state = {
        "step": 0,
        "best_val_loss": init_val,
        "best_weights": get_lora_weights(model),
        "logs": [{"step": 0, "val_loss": round(init_val, 4)}],
    }
    print(f"[step 0] 初始验证集 loss = {init_val:.4f}", flush=True)

    start_time = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        run_epoch(model, train_loader, val_loader, trainable_params, optimizer, scheduler, device, epoch, total_steps, state)

    print(f"训练完成，耗时 {(perf_counter() - start_time) / 60:.2f} 分钟，最佳验证集 loss = {state['best_val_loss']:.4f}", flush=True)
    save_results(model, tokenizer, state["best_weights"], state["logs"])


if __name__ == "__main__":
    train()
