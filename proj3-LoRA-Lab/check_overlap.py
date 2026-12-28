"""训练前数据防泄露检查：直接运行本文件即可核验默认训练集与验证集。"""

import json
from pathlib import Path
import re
import sys
import unicodedata

from bashlab.dataset import read_cases
from bashlab.model import ROOT

FILENAME_RE = re.compile(r"[a-zA-Z0-9_/-]+\.[a-zA-Z]+")
DEFAULT_FILES = [
    ROOT / "data" / "sft" / "train.jsonl",
    ROOT / "data" / "sft" / "val.jsonl",
]


def normalize(text):
    """统一全半角、忽略大小写并去掉标点空白，减少简单格式改写造成的漏检。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def reserved():
    """收集所有保留评测题的题面与文件名；通用命令与工具名 bash 允许用于训练。"""
    blocked = {}
    for case in read_cases("smoke") + read_cases("full"):
        blocked[case["id"]] = normalize(case["prompt"])
        for file_path in FILENAME_RE.findall(case["prompt"]):
            blocked[file_path] = normalize(file_path)

    legacy = ROOT / "data/smoke/cases.jsonl"
    if legacy.exists():
        for line in legacy.read_text(encoding="utf-8").splitlines():
            if line.strip():
                case = json.loads(line)
                blocked[case["id"]] = normalize(case["prompt"])
    return blocked


def check_record(record, blocked):
    """检查单条训练样本是否命中保留项，返回命中的标签列表。"""
    if not isinstance(record, dict):
        raise TypeError("每行必须是一个 JSON 对象")

    prompt = record.get("prompt", record.get("messages"))
    if isinstance(prompt, list):
        users = [m.get("content") for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
    else:
        users = [prompt]
    if not users or not all(isinstance(u, str) and normalize(u) for u in users):
        raise ValueError("需要非空 prompt 或包含 user 文本的对话列表")

    text = normalize(json.dumps(record, ensure_ascii=False))
    return [label for label, key in blocked.items() if key in text]


def check_files(files):
    blocked = reserved()
    for path in files:
        count = 0
        with path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    hits = check_record(json.loads(line), blocked)
                except (ValueError, TypeError) as exc:
                    raise SystemExit(f"{path}:{line_no} {exc}") from exc
                if hits:
                    raise SystemExit(f"{path}:{line_no} 命中测试保留项 {', '.join(hits)}")
                count += 1
        if count == 0:
            raise SystemExit(f"{path} 为空")
        print(f"{path} 通过，共 {count} 条")


if __name__ == "__main__":
    targets = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else DEFAULT_FILES
    check_files(targets)
