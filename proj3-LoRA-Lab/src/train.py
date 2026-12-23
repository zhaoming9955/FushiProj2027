"""单卡教学实验。保存 SFT 适配器、合并模型和第二阶段适配器。"""

import argparse
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)
from trl import DPOConfig, DPOTrainer

from common import LIMIT, check_data, preferences, read, render, supervised


def load(path, dtype):
    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)


def check_target(batch, index, row, prefix, tok):
    labels = batch["labels"][index]
    start, end = len(prefix), len(row["labels"])
    if row["input_ids"][:start] != prefix:
        raise ValueError("输入与独立渲染的对话前缀不符")
    masked = torch.all(labels[:start] == -100) and torch.all(labels[end:] == -100)
    target = labels[start:end]
    if not masked or not torch.equal(target, batch["input_ids"][index, start:end]):
        raise ValueError("掩码或目标错误")
    if len(target) == 0 or target[-1].item() != tok.eos_token_id:
        raise ValueError("结束符错误")
    print(
        "turn",
        index + 1,
        "masked",
        start,
        "target",
        end - start,
        "padding",
        len(labels) - end,
        tok.decode(target.tolist()),
    )


def inspect_labels(tok, rows, collate):
    first = read("sft_train")[0]["messages"]
    prefixes = [
        tok.encode(render(tok, first[:i], True), add_special_tokens=False)
        for i, m in enumerate(first)
        if m["role"] == "assistant"
    ]
    if len(prefixes) != 3:
        raise ValueError("首条课例应含三个助手回合")
    batch = collate(rows[:3])
    for i, prefix in enumerate(prefixes):
        check_target(batch, i, rows[i], prefix, tok)
    return prefixes[0]


@torch.no_grad()
def probe(model, ids):
    model.eval()
    x = torch.tensor([ids], device=model.device)
    return (
        model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
        .logits[0, -1]
        .float()
        .cpu()
    )


def compare(label, a, b, tok=None):
    top_a, top_b = a.argmax().item(), b.argmax().item()
    extra = (tok.decode([top_a]), tok.decode([top_b])) if tok is not None else ()
    print(label, "max_abs_delta", (a - b).abs().max().item(), "top1", top_a, top_b, *extra)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["inspect", "sft", "merge", "dpo"])
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--target", choices=["qv", "attn", "all"], default="all")
    p.add_argument("--steps", type=int, default=-1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=2)
    return p.parse_args()


def stage_paths(args):
    root = args.out
    base = root / "merged" if args.stage == "dpo" else args.model
    dest = root / ("merged" if args.stage == "merge" else args.stage)
    if args.stage == "dpo" and not (base / "config.json").is_file():
        raise SystemExit("先执行 merge，DPO 以本次合并的 SFT 为参考")
    if args.stage == "merge" and not (root / "sft" / "adapter_config.json").is_file():
        raise SystemExit("缺少 SFT 适配器")
    if args.stage != "inspect" and dest.exists():
        raise SystemExit(f"{dest} 已存在，请另选 --out，避免混用不同实验")
    return base, dest


def prepare_inputs(base):
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "right"
    rows = supervised(tok, "sft_train")
    collate = DataCollatorForSeq2Seq(tok, label_pad_token_id=-100)
    prefix = inspect_labels(tok, rows, collate)
    print("SFT targets", len(rows), "max length", max(len(r["input_ids"]) for r in rows))
    return tok, rows, collate, prefix


def merge_adapter(base, adapter, dest, tok, ids):
    tuned = PeftModel.from_pretrained(load(base, torch.bfloat16), adapter)
    before = probe(tuned, ids)
    model = tuned.merge_and_unload(safe_merge=True)
    after = probe(model, ids)
    compare("adapter vs merged", before, after, tok)
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    del model, tuned
    reload_logits = probe(load(dest, torch.bfloat16), ids)
    compare("merged vs reload", after, reload_logits, tok)
    torch.testing.assert_close(after, reload_logits, rtol=0, atol=0)


def lora_config(args):
    modules = {
        "qv": ["q_proj", "v_proj"],
        "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all": "all-linear",
    }[args.target]
    return LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=modules,
    )


def training_options(args, dest):
    return {
        "output_dir": str(dest),
        "bf16": True,
        "learning_rate": 1.5e-4 if args.stage == "sft" else 1e-5,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.accum,
        "max_steps": args.steps,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "num_train_epochs": args.epochs,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "tensorboard",
        "logging_dir": str(args.out / "logs" / args.stage),
        "seed": 42,
    }


def build_sft(model, cfg, opts, tok, rows, collate, ids):
    model.to("cuda")
    initial = probe(model, ids)
    model = get_peft_model(model, cfg)
    first = probe(model, ids)
    compare("base vs fresh", initial, first, tok)
    torch.testing.assert_close(initial, first, rtol=0, atol=0)
    return Trainer(
        model=model,
        args=TrainingArguments(**opts),
        data_collator=collate,
        processing_class=tok,
        train_dataset=rows,
        eval_dataset=supervised(tok, "sft_val"),
    )


def check_pair_ids(row, eos):
    pos, neg = row["chosen_input_ids"], row["rejected_input_ids"]
    if pos == neg:
        raise ValueError("TRL 处理后正负例相同")
    for reply in (pos, neg):
        if len(reply) < 2 or reply[-1] != eos or reply[-2] == eos:
            raise ValueError("偏好回答为空或结束符错误")
        if len(row["prompt_input_ids"]) + len(reply) > LIMIT:
            raise ValueError("偏好样本超长")


def build_dpo(model, cfg, opts, tok):
    config = DPOConfig(
        **opts,
        beta=0.15,
        max_length=LIMIT,
        max_prompt_length=None,
        max_completion_length=None,
        loss_type="sigmoid",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        peft_config=cfg,
        args=config,
        processing_class=tok,
        train_dataset=Dataset.from_list(preferences(tok, "dpo_train")),
        eval_dataset=Dataset.from_list(preferences(tok, "dpo_val")),
    )
    for split in (trainer.train_dataset, trainer.eval_dataset):
        for row in split:
            check_pair_ids(row, tok.eos_token_id)
    return trainer


def fit(trainer, tok, dest):
    trainer.model.print_trainable_parameters()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print("train peak MiB", round(torch.cuda.max_memory_allocated() / 2**20))
    torch.cuda.reset_peak_memory_stats()
    print("validation", trainer.evaluate())
    print("eval peak MiB", round(torch.cuda.max_memory_allocated() / 2**20))
    trainer.save_model(str(dest))
    tok.save_pretrained(dest)


def main():
    args = parse_args()
    check_data()
    set_seed(42)
    base, dest = stage_paths(args)
    if args.stage == "dpo":
        tok = AutoTokenizer.from_pretrained(base)
        tok.padding_side = "right"
        rows = collate = ids = None
    else:
        tok, rows, collate, ids = prepare_inputs(base)
    if args.stage == "inspect":
        preferences(tok, "dpo_train")
        print(tok.decode(rows[0]["input_ids"]))
        return
    if args.stage == "merge":
        return merge_adapter(base, args.out / "sft", dest, tok, ids)
    if not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise SystemExit("训练示例要求原生 BF16 CUDA 显卡")
    model = load(base, torch.bfloat16)
    model.config.use_cache = False
    cfg, opts = lora_config(args), training_options(args, dest)
    if args.stage == "sft":
        trainer = build_sft(model, cfg, opts, tok, rows, collate, ids)
    else:
        trainer = build_dpo(model, cfg, opts, tok)
    fit(trainer, tok, dest)


if __name__ == "__main__":
    main()
