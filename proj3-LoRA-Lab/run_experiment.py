"""课堂评测入口。直接修改下方配置，在编辑器中运行本文件即可（无需命令行传参）。"""

from pathlib import Path

from evaluate import evaluate

ROOT = Path(__file__).resolve().parent

# 实验配置：
# 1. model_dir：评测原始基座用 models/Qwen3-1.7B；评测 LoRA 合并模型可改为 outputs/lora_qwen3_1_7b。
# 2. suite    ：快速检查选 "smoke"（25 题）；正式对照选 "full"（500 题）；
#               单项排查可选 "reading" / "fields" / "ordering" / "workspace"。
# 3. out      ：每次新实验换一个文件名，避免覆盖之前的对照报告。
MODEL_DIR = ROOT / "models" / "Qwen3-1.7B"
SUITE = "smoke"
BATCH_SIZE = 24
THINKING = False
MAX_NEW_TOKENS = 256
OUT_FILE = ROOT / "outputs" / "classroom.json"


def main() -> None:
    report = evaluate(
        model_dir=MODEL_DIR,
        suite=SUITE,
        batch_size=BATCH_SIZE,
        thinking=THINKING,
        max_new_tokens=MAX_NEW_TOKENS,
        out=OUT_FILE,
    )
    print(f"整题通过率 {report['summary']['task_accuracy']:.1%}")


if __name__ == "__main__":
    main()
