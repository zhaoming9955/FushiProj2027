"""第 07 课 · 在临时副本里复现六次调用。模型的请求预先写好，文件操作和测试真实执行。"""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from _project import ROOT
from _script import ScriptedModel, python_command
from mini_pi.agent import run_agent
from mini_pi.cli import build_tool_map

NEW_TEST = '''import unittest
from slug import slugify


class TestSlugify(unittest.TestCase):
    def test_spaces(self):
        self.assertEqual(slugify("Hello   World"), "hello-world")
'''

# 两次测试都使用当前编辑器选中的 Python。
STEPS = [
    ("read", {"path": "docs_spec.md"}),
    ("read", {"path": "slug.py"}),
    ("write", {"path": "test_slugify.py", "text": NEW_TEST}),
    ("shell", {"command": python_command("-m unittest test_slugify.py")}),
    ("edit", {
        "path": "slug.py",
        "oldText": 'return s.strip().lower().replace(" ", "-")',
        "newText": 'import re\n    return re.sub(r"\\s+", "-", s.strip().lower())',
    }),
    ("shell", {"command": python_command("-m unittest test_legacy.py test_slugify.py")}),
]


def show_batch(batch):
    if batch[-1]["role"] != "tool":
        return
    receipt = batch[-1]
    output = receipt["content"]
    print(f"\n{receipt['tool_call_id']}  {receipt['name']}", flush=True)
    print(output.strip().replace("\r\n", "\n"), flush=True)

    # 第一次失败应当来自连续空格，不能把启动失败误当成复现成功。
    if output.startswith("错误："):
        raise RuntimeError(output)
    if receipt["tool_call_id"] == "step-4":
        if not output.startswith("退出码 1\n") or "hello---world" not in output:
            raise RuntimeError("未复现连续空格的问题，请核对练习起始文件")
    if receipt["tool_call_id"] == "step-6" and not output.startswith("退出码 0\n"):
        raise RuntimeError("新旧测试没有全部通过")


def main(root):
    for name in ("docs_spec.md", "slug.py", "test_legacy.py"):
        copyfile(ROOT / "exercises" / "slugify" / name, root / name)
    print("第 4 步会故意跑出一次失败。请对比第 6 步修复后的测试结果。")
    result = run_agent(
        ScriptedModel(STEPS),
        "修复新版网址生成规则，保留旧版行为。",
        build_tool_map(root, shell_only=False),
        on_batch=show_batch,
    )
    if result["status"] != "complete":
        raise RuntimeError(result["text"])
    print("新旧测试都已通过。原始练习文件保持不变。")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
