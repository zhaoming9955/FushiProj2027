# 第 08 课（拓展 A）：Skills —— 按需加载领域规范

**离线演示**　打开 [08_skills.py](../examples/08_skills.py)，点击「运行 Python 文件」。比较系统提示词里的技能目录和 `read` 读到的完整网址规范。

当项目里积累了多份工作流规范（发版检查、提交信息格式、代码审查清单）时，如果把全文都塞进 System Prompt，每一轮都会浪费大量 Token。

**Skill 的做法很简单**：程序读取 `skills/<技能名>/SKILL.md`，提取顶部的 `name` 和 `description`，把简短目录放进提示词。任务匹配时模型用 `read` 读取正文；只启用 Shell 时用 `shell` 读取。

**本课产出文件**：
- 新建 `mini_pi/extensions/__init__.py`（空文件）
- 新建 `mini_pi/extensions/skills.py`
- 更新 `mini_pi/cli.py`（接入 `--skills-dir`）
- 新建 `tests/test_extensions.py`

---

## 1. 逐函数拆解 `mini_pi/extensions/skills.py`

1. **`SkillMeta`** `【动手实现】`：存放单个 Skill 的 `name`、`description`、`file_path`、`relative_path`。
2. **`parse_skill_frontmatter(raw)`** `【直接复制 · 了解原理即可】`：解析 `SKILL.md` 开头两个 `---` 之间的 `name:` 和 `description:` 行。
3. **`discover_skills(skills_dir, workspace_root)`** `【动手实现】`：遍历 `skills/` 下的一级子目录，找到每个 `SKILL.md` 并提取元信息与相对路径。
4. **`format_skill_catalog(skills, shell_only=False)`** `【动手实现】`：把目录拼成几行纯文本，传给 `build_system_prompt(..., skill_catalog=catalog)` 追加到系统提示词末尾。

---

## 2. 编写 Skills 模块（新建 `mini_pi/extensions/skills.py`）

在 VS Code 资源管理器中右键 `mini_pi`，新建文件夹 `extensions`。在里面创建空文件 `__init__.py` 和本课要写的 `skills.py`。

```python
"""拓展 A：Skills 按需加载模块（提示词只列技能目录，正文由模型按需读取）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


# 【动手实现】Skill 元数据结构
@dataclass
class SkillMeta:
    name: str
    description: str
    file_path: Path
    relative_path: str


# 【直接复制 · 了解原理即可】解析 SKILL.md 顶部的 Frontmatter
def parse_skill_frontmatter(raw: str) -> dict[str, str]:
    """解析 SKILL.md 顶部的简易 YAML Frontmatter（提取 name 和 description）。"""
    lines = re.split(r"\r?\n", raw)
    if not lines or lines[0].strip() != "---":
        return {}

    meta: dict[str, str] = {}
    for line in lines[1:]:
        stripped = line.strip()
        if stripped == "---":
            break
        if ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = re.sub(r'^["\']|["\']$', "", value.strip())
        if key in ("name", "description") and value:
            meta[key] = value
    return meta


# 【动手实现】扫描 skills 目录，只收集名称、简介与相对路径
def discover_skills(skills_dir: Path, workspace_root: Path) -> list[SkillMeta]:
    """扫描 <skills_dir>/<skill-name>/SKILL.md，仅收集元数据与相对路径。"""
    if not skills_dir.is_dir():
        return []

    skills: list[SkillMeta] = []
    for entry in sorted(skills_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        skill_file = entry / "SKILL.md"
        if not skill_file.is_file():
            continue
        raw = skill_file.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            continue
        meta = parse_skill_frontmatter(raw)
        try:
            rel = skill_file.resolve().relative_to(workspace_root.resolve()).as_posix()
        except ValueError:
            rel = skill_file.as_posix()
        skills.append(
            SkillMeta(
                name=meta.get("name", entry.name),
                description=meta.get("description", "未提供简介"),
                file_path=skill_file,
                relative_path=rel,
            )
        )
    return skills


# 【动手实现】生成追加到 System Prompt 的简短目录
def format_skill_catalog(skills: list[SkillMeta], *, shell_only: bool = False) -> str:
    """生成简短的 Skill 目录片段，追加到 System Prompt 末尾。"""
    if not skills:
        return ""
    reader = "shell" if shell_only else "read"
    lines = [f"当前工作区提供以下可选 Skill。任务匹配时，请先用 {reader} 工具读取对应 SKILL.md 全文："]
    for skill in skills:
        lines.append(f"- {skill.name}（{skill.relative_path}）：{skill.description}")
    return "\n".join(lines)
```

---

## 3. 接入 `mini_pi/cli.py` 并运行测试

本课只接 Skills。每次提问和执行 `/context` 都会用工作区内的技能生成目录；普通模式用 `read` 打开技能，`--shell-only` 模式用 `shell`。

对照下面的差异逐处修改 `mini_pi/cli.py`。`+` 表示加入，`-` 表示移去，其余行用于定位。完成后运行本节末尾的测试。

```diff
--- a/mini_pi/cli.py
+++ b/mini_pi/cli.py
@@ -11,4 +11,5 @@

 from .agent import run_agent
+from .extensions.skills import discover_skills, format_skill_catalog
 from .llm import DemoLLM, OpenAICompatibleLLM
 from .session import Session, compact_session, format_context_stats, list_sessions, micro_compact
@@ -47,4 +48,10 @@


+def resolve_system_prompt(root: Path, skills_dir: Path, shell_only: bool) -> str:
+    skills = discover_skills(skills_dir, root)
+    catalog = format_skill_catalog(skills, shell_only=shell_only)
+    return build_system_prompt(root, shell_only=shell_only, skill_catalog=catalog)
+
+
 # 【动手实现】执行单次提问，把会话落盘、自动压缩和流式打印接进 run_agent
 def ask_once(prompt: str, state: dict[str, Any]) -> dict[str, Any]:
@@ -52,5 +59,5 @@
         state["session"] = Session.open(state["sessions_dir"])

-    system = build_system_prompt(state["root"], shell_only=state["shell_only"])
+    system = resolve_system_prompt(state["root"], state["skills_dir"], state["shell_only"])
     tools = build_tool_map(state["root"], state["shell_only"])
     session: Session | None = state["session"]
@@ -117,5 +124,5 @@
         return SLASH_HELP
     if cmd == "context":
-        system = build_system_prompt(state["root"], shell_only=state["shell_only"])
+        system = resolve_system_prompt(state["root"], state["skills_dir"], state["shell_only"])
         session: Session | None = state["session"]
         msgs = micro_compact(session.get_visible_messages()) if session else []
@@ -178,4 +185,5 @@
     parser.add_argument("--resume", help="恢复指定 ID 的历史会话")
     parser.add_argument("--no-session", action="store_true", help="不落盘保存本次对话")
+    parser.add_argument("--skills-dir", help="指定 Skills 目录（默认 <cwd>/skills）")
     args = parser.parse_args(argv)

@@ -185,4 +193,5 @@
     root = Path(args.cwd).resolve()
     sessions_dir = root / ".mini-pi-py" / "sessions"
+    skills_dir = Path(args.skills_dir).resolve() if args.skills_dir else (root / "skills")
     llm = create_llm(args.demo, args.model)

@@ -199,4 +208,5 @@
         "root": root,
         "sessions_dir": sessions_dir,
+        "skills_dir": skills_dir,
         "llm": llm,
         "session": session,
```

在 `tests/` 下新建 `tests/test_extensions.py`：

```python
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mini_pi.cli import main
from mini_pi.extensions.skills import discover_skills, format_skill_catalog


class TestExtensions(unittest.TestCase):
    def test_skills_discovery_only_loads_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill_dir = root / "skills" / "release-check"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\n"
                "name: release-check\n"
                "description: 发布前的版本号与变更日志检查规范\n"
                "---\n\n"
                "正文中包含非常详细的发布步骤（启动时不应直接塞进 System Prompt）。\n",
                encoding="utf-8",
            )

            skills = discover_skills(root / "skills", root)
            self.assertEqual(len(skills), 1)
            self.assertEqual(skills[0].name, "release-check")
            self.assertEqual(skills[0].relative_path, "skills/release-check/SKILL.md")

            catalog = format_skill_catalog(skills)
            self.assertIn("release-check", catalog)
            self.assertIn("skills/release-check/SKILL.md", catalog)
            self.assertNotIn("非常详细的发布步骤", catalog)

    def test_cli_uses_available_reader_for_custom_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            skill = root / "guides" / "release" / "SKILL.md"
            skill.parent.mkdir(parents=True)
            skill.write_text("---\nname: release\ndescription: 发布检查\n---\n正文标记", encoding="utf-8")
            for flags, reader in [([], "read"), (["--shell-only"], "shell")]:
                with self.subTest(reader=reader), patch("mini_pi.cli.create_llm") as factory:
                    model = factory.return_value
                    model.complete.return_value = {"role": "assistant", "content": "ok"}
                    with redirect_stdout(io.StringIO()):
                        status = main(["--cwd", tmp, "--skills-dir", str(skill.parents[1]), "--no-session", *flags, "发布"])
                    self.assertEqual(status, 0)
                    request = model.complete.call_args.kwargs
                    self.assertIn("guides/release/SKILL.md", request["system"])
                    self.assertNotIn("正文标记", request["system"])
                    self.assertIn(f"用 {reader} 工具读取", request["system"])
                    self.assertIn(reader, [t["function"]["name"] for t in request["tools"]])

if __name__ == "__main__":
    unittest.main()
```

测试从 `main` 传入自定义 `--skills-dir`。对照普通模式与 `--shell-only`：两次模型都收到目录而非技能正文，目录里指定的读取工具都出现在本轮工具列表中。

打开[测试视图](README.md#在编辑器里运行测试)，展开 `tests`，点击 `test_extensions.py` 旁的运行按钮。本课修改了命令行入口，也请点击顶部的“运行所有测试”检查其他功能。

---

下一课：[第 09 课（拓展 B）：MCP 最小客户端](./09-extension-mcp.md)
