"""不加载模型，验证测试集、协议、执行边界和保留集。"""

import json
import unittest

from bashlab.dataset import read_cases
from bashlab.model import read_tools
from bashlab.runner import open_sandbox
from bashlab.scoring import make_validators, parse_reply, score
from check_overlap import check_record, reserved


def tool_text(command, name="bash"):
    obj = {"name": name, "arguments": {"command": command}}
    return "<tool_call>" + json.dumps(obj) + "</tool_call>"


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox = cls.enterClassContext(open_sandbox())

    def test_all_references(self):
        for case in read_cases():
            with self.subTest(case=case["id"]):
                result = self.sandbox.grade(case, case["reference"])
                self.assertEqual(result["reason"], "ok", result)
                self.assertEqual(len(result["runs"]), 2)

    def test_protocol(self):
        validators = make_validators(read_tools())
        self.assertEqual(list(validators), ["bash"])
        text = tool_text("cat memo.txt")
        self.assertEqual(parse_reply("分析</think>" + text, True)[0], "call")
        for reply, reason in [
            (text + text, "invalid_format"),
            ("不清楚", "missed_call"),
            (tool_text("ls", "other"), "wrong_tool"),
            (tool_text(42), "invalid_arguments"),
            ('<tool_call>{"name":"a","name":"b","arguments":{}}</tool_call>', "invalid_format"),
            (text, "truncated"),
        ]:
            result = {"reply": reply, "truncated": reply == text}
            self.assertEqual(score(read_cases()[0], result, validators, None)["reason"], reason)

    def test_boundary(self):
        """语法不受白名单限制，写入题目目录和读取宿主路径仍受隔离。"""
        case = read_cases()[0]
        command = "cat < memo.txt | cat | cat | cat | cat"
        self.assertTrue(self.sandbox.grade(case, command)["passed"])
        for cmd in ["echo x > memo.txt", "ls /mnt", "ls /home"]:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.sandbox.grade(case, cmd)["reason"], "execution_error")

    def test_git_unmodified_files(self):
        """git ls-files 不能代替查看未暂存改动。两组环境都要识别误解。"""
        cases = {c["id"]: c for c in read_cases("workspace")}
        for key, bad in [
            ("work-048", "git ls-files | grep -v csv"),
            ("work-049", "git ls-files | sort | tail -n 1"),
        ]:
            case = cases[key]
            self.assertTrue(self.sandbox.grade(case, case["reference"])["passed"])
            for run in self.sandbox.grade(case, bad)["runs"]:
                self.assertEqual(run["reason"], "wrong_output")

    def test_equivalent_and_wrong(self):
        cases = {c["id"]: c for c in read_cases()}
        self.assertEqual(self.sandbox.grade(cases["bash-11"], "sort -u cities.txt")["reason"], "ok")
        self.assertEqual(
            self.sandbox.grade(cases["bash-15"], "cat stock.csv | awk -F ',' '{print $2}'")["reason"],
            "ok",
        )
        self.assertEqual(
            self.sandbox.grade(cases["bash-08"], "sort -n -k 1,1 --stable scores.txt")["reason"], "ok"
        )
        self.assertEqual(
            self.sandbox.grade(cases["bash-24"], "git log --pretty=%B")["reason"], "wrong_output"
        )
        result = self.sandbox.grade(cases["bash-02"], "cat route.txt")
        self.assertEqual([r["reason"] for r in result["runs"]], ["wrong_output", "ok"])
        runs = self.sandbox.grade(cases["bash-04"], "grep MISSING app.log")["runs"]
        self.assertEqual(runs[0]["exit_code"], 1)
        self.assertEqual(runs[0]["reason"], "wrong_output")

    def test_reservation(self):
        blocked = reserved()
        for case in read_cases():
            self.assertEqual(len(case["variants"]), 2)
            self.assertIn(case["id"], check_record({"prompt": case["prompt"].lower()}, blocked))
        self.assertFalse(check_record({"prompt": "新问题", "tools": read_tools()}, blocked))
        self.assertTrue(check_record({"prompt": "读 memo.txt"}, blocked))


if __name__ == "__main__":
    unittest.main()
