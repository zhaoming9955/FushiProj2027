"""离线加载 Qwen3，批量生成单轮回复（只生成文本，不执行工具）。"""

import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen3-1.7B"
SMOKE = ROOT / "data" / "bash_smoke"

# 固定系统提示词（对照实验请保持不变）
SYSTEM = (
    "有 bash 工具时，请仅输出一次工具调用。用一行只读 Bash 命令完成任务，"
    "不解释，不猜测输出。使用题目给出的相对路径。"
    "必须以 <tool_call> 开头，以 </tool_call> 结尾。"
    '标签之间只能有一个 JSON 对象，格式为 {"name":"bash","arguments":{"command":"实际命令"}}。'
)


def read_tools():
    return json.loads((SMOKE / "tools.json").read_text(encoding="utf-8"))


class Qwen:
    """本地 Qwen3 推理封装。延迟导入 torch/transformers，无 GPU 单测也能快速运行。"""

    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(model_dir).resolve(strict=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True)
            .to(self.device)
            .eval()
        )

    def generate(self, prompt, tools, thinking=False, max_new_tokens=256):
        return next(self.generate_batch([prompt], tools, thinking, max_new_tokens))

    def generate_batch(self, prompts, tools, thinking=False, max_new_tokens=256):
        """左填充后并行贪心解码，按输入顺序逐条返回结果。"""
        import torch

        tok = self.tokenizer
        tok.padding_side = "left"

        conversations = [
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
            for p in prompts
        ]
        inputs = tok.apply_chat_template(
            conversations,
            tools=tools,
            enable_thinking=thinking,
            add_generation_prompt=True,
            padding=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)

        prompt_width = inputs["input_ids"].shape[1]
        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()

        start = perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )[:, prompt_width:].tolist()
        mean_seconds = round((perf_counter() - start) / len(prompts), 6)

        eos = self.model.generation_config.eos_token_id
        stop_ids = eos if isinstance(eos, list) else [eos]

        for token_ids, in_len in zip(generated, input_lengths, strict=True):
            # 截断到首个结束符，避免把批内其他样本拖出来的尾部 token 算进去
            stop_pos = next((i for i, tid in enumerate(token_ids) if tid in stop_ids), None)
            if stop_pos is not None:
                token_ids = token_ids[: stop_pos + 1]

            yield {
                "raw": tok.decode(token_ids, skip_special_tokens=False),
                "reply": tok.decode(token_ids, skip_special_tokens=True),
                "input_tokens": in_len,
                "output_tokens": len(token_ids),
                "seconds": mean_seconds,
                "truncated": stop_pos is None,
            }
