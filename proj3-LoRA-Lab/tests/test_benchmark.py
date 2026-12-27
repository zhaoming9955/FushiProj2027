"""无 GPU 的回归检查。真实参考命令执行另见 verify_benchmark.py。"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bashlab.dataset import SHARDS, read_cases
from check_overlap import check_record, normalize, reserved
from evaluate import evaluate


class BenchmarkTests(unittest.TestCase):
    def test_partitions(self):
        """专题之和必须恰好等于正式集。快速集单独保留，避免重复计分。"""
        full = read_cases("full")
        self.assertEqual(len(full), 500)
        self.assertEqual(full, [case for name in SHARDS for case in read_cases(name)])
        all_cases = full + read_cases("smoke")
        self.assertEqual(len({normalize(c["prompt"]) for c in all_cases}), 525)
        self.assertEqual(len({c["reference"] for c in all_cases}), 525)
        with self.assertRaises(ValueError):
            read_cases("unknown")

    def test_variants(self):
        """两组答案应有区别，固定路径题除外。"""
        for case in read_cases("full"):
            first, second = case["variants"]
            if case["id"] not in {"work-037", "work-038", "work-039", "work-040"}:
                self.assertNotEqual(first["expected"], second["expected"], case["id"])

    def test_full_reservation(self):
        blocked = reserved()
        for case in read_cases("full"):
            self.assertIn(case["id"], check_record({"prompt": case["prompt"]}, blocked))

    @patch("evaluate.open_sandbox")
    @patch("evaluate.Qwen")
    def test_python_entry(self, model, _bash):
        """替身只返回文本。验证路径、专题选择、报告及模型输入，不启动真实 Bash。"""
        _bash.return_value.__enter__.return_value.info = {"sandbox": "mock"}
        model.return_value.device = "cpu"
        result = {
            "reply": "不知道",
            "truncated": False,
            "seconds": 1,
            "output_tokens": 2,
        }
        model.return_value.generate_batch.side_effect = lambda prompts, *args: [result] * len(prompts)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = Path(tmp) / "report.json"
            report = evaluate(model_dir="models/alternative", suite="workspace", out=out)
            self.assertEqual(report, json.loads(out.read_text(encoding="utf-8")))
        model.assert_called_once_with(Path("models/alternative"))
        self.assertEqual(report["summary"]["total"], 60)
        self.assertEqual(report["summary"]["reasons"], {"missed_call": 60})
        calls = model.return_value.generate_batch.call_args_list
        self.assertEqual(
            [text for call in calls for text in call.args[0]],
            [c["prompt"] for c in read_cases("workspace")],
        )
        self.assertNotIn("variants", report["samples"][0])
