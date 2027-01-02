"""第 08 课 · 对比提示词中的技能目录和工具读取的完整规范。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import _project
from mini_pi.extensions.skills import discover_skills, format_skill_catalog
from mini_pi.tools_files import create_file_tools


def main(root):
    guide = root / "skills" / "url-check" / "SKILL.md"
    guide.parent.mkdir(parents=True)
    guide.write_text(
        "---\nname: url-check\ndescription: 检查网址兼容性\n---\n"
        "新版把连续空白合成一个连字符。旧版继续使用下划线。\n",
        encoding="utf-8",
    )
    skills = discover_skills(root / "skills", root)
    print("加入系统提示词的目录")
    print(format_skill_catalog(skills))

    tools = {tool.name: tool for tool in create_file_tools(root)}
    print("\n需要检查网址时，read 才把正文带进对话")
    print(tools["read"].run({"path": skills[0].relative_path}))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
