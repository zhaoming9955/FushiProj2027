import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import check_call, check_data, check_rejected, loads, read
from score import check_run, grade, parse, summary, valid


def turn(text):
    return {"text": text, "stopped": True}


def emit(calls):
    return turn("\n".join("<tool_call>" + json.dumps(c) + "</tool_call>" for c in calls))


class Lab(unittest.TestCase):
    def setUp(self):
        self.cases = {c["id"]: c for c in read("test")}
        self.c = self.cases["parallel"]
        self.a, self.b, self.x = self.c["steps"][0]["calls"]

    def test_data(self):
        check_data()
        self.assertEqual(
            [len(read(k)) for k in ["sft_train", "sft_val", "dpo_train", "dpo_val"]],
            [32, 4, 16, 4],
        )
        for r in read("dpo_train"):
            self.assertTrue(r["rejected"][0]["tool_calls"])
        for r in read("sft_train")[:4]:
            m = r["messages"]
            self.assertEqual(
                [x["role"] for x in m],
                ["user", "assistant", "tool", "assistant", "tool", "assistant"],
            )
            addr = loads(m[2]["content"])["matches"][0]["email"]
            self.assertEqual(addr, m[3]["tool_calls"][0]["function"]["arguments"]["to_email"])
            self.assertEqual(loads(m[4]["content"])["status"], "sent")
            self.assertIn(addr, m[5]["content"])

    def test_gold(self):
        for c in self.cases.values():
            ts = [emit(s["calls"]) for s in c["steps"]]
            if c["answers"]:
                ts.append(turn(c["answers"][0]))
            self.assertTrue(grade(c, ts)["success"])

    def test_parallel(self):
        self.assertTrue(grade(self.c, [emit([self.x, self.b, self.a])])["success"])
        missing = grade(self.c, [emit([self.x, self.a])])
        self.assertEqual(missing["name_f1"], 0.8)
        twice = grade(self.c, [emit([self.a, self.a, self.x])])
        self.assertEqual(twice["name_f1"], 1)
        self.assertAlmostEqual(twice["args_f1"], 2 / 3)
        self.assertFalse(twice["success"])

    def test_types(self):
        x = deepcopy(self.x)
        x["arguments"]["amount"] = 350.0
        self.assertTrue(grade(self.c, [emit([self.a, self.b, x])])["success"])
        for v in ("350", True, -1, 0):
            x["arguments"]["amount"] = v
            self.assertFalse(valid(x))
        x["arguments"]["amount"] = 350
        x["arguments"]["other"] = 1
        self.assertFalse(valid(x))
        for text in ("NaN", "Infinity", "1e999", '{"a":1,"a":2}'):
            with self.assertRaises(ValueError):
                loads(text)

    def test_malformed(self):
        ok = emit([self.a])["text"]
        for v in (
            "",
            ok + "<tool_call>",
            "<tool_response>ok</tool_response>",
            "<think>...</think>",
            ok + " extra",
        ):
            with self.assertRaises(ValueError):
                parse(v)
        self.assertFalse(grade(self.c, [{"text": ok, "stopped": False}])["success"])

    def test_semantic(self):
        q = self.cases["ask"]
        made_up = {
            "name": "search_contacts",
            "arguments": {"name": "王磊", "department": "engineering"},
        }
        check_call(made_up)
        bad = grade(q, [emit([made_up])])
        self.assertFalse(bad["success"])
        self.assertEqual(bad["answer"], "")
        with self.assertRaises(ValueError):
            check_rejected({"role": "user", "content": "x"})
        for text in ("", "已发出。", "好的。"):
            self.assertFalse(grade(q, [turn(text)])["success"])
        self.assertFalse(grade(self.cases["knowledge"], [turn("USD，CNY")])["success"])

    def test_receipt(self):
        for key in ["failed", "many", "none"]:
            c = self.cases[key]
            ts = [emit(s["calls"]) for s in c["steps"]]
            self.assertFalse(grade(c, ts + [turn("邮件已发送。")])["success"])
        c = self.cases["sent"]
        ts = [emit(s["calls"]) for s in c["steps"]]
        self.assertFalse(grade(c, ts)["success"])
        self.assertFalse(grade(c, ts[::-1] + [turn("邮件已发送。")])["success"])
        self.assertFalse(grade(self.cases["readonly"], ts)["success"])

    def test_metadata(self):
        cases = [self.c, self.cases["sent"]]
        rs = [
            {"id": c["id"], "gold": c, "stage": "base", "settings": {"do_sample": False}}
            for c in cases
        ]
        check_run(cases, rs, "base", {"do_sample": False})
        with self.assertRaises(ValueError):
            check_run(cases, rs, "base", {"do_sample": True})
        rs[0]["id"], rs[1]["id"] = rs[1]["id"], rs[0]["id"]
        with self.assertRaises(ValueError):
            check_run(cases, rs, "base", {"do_sample": False})

    def test_second_turn(self):
        c = self.cases["sent"]
        first = emit(c["steps"][0]["calls"])
        x = grade(c, [first, turn("已发送。")])
        self.assertFalse(x["format_ok"])
        self.assertFalse(x["success"])
        bad = grade(c, [first, {"text": "...", "stopped": False}])
        self.assertTrue(bad["first_call"])
        self.assertFalse(bad["format_ok"])

    def test_missing(self):
        with self.assertRaises(ValueError):
            summary([self.c], [])
        with self.assertRaises(ValueError):
            summary([self.c], [{"id": "parallel"}] * 2)


if __name__ == "__main__":
    unittest.main()
