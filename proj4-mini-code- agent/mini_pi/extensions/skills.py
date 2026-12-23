"""拓展 A：Skills 按需加载模块（提示词只列技能目录，正文由模型按需读取）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillMeta:
    name: str
    description: str
    file_path: Path
    relative_path: str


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


def format_skill_catalog(skills: list[SkillMeta], *, shell_only: bool = False) -> str:
    """生成简短的 Skill 目录片段，追加到 System Prompt 末尾。"""
    if not skills:
        return ""
    reader = "shell" if shell_only else "read"
    lines = [f"当前工作区提供以下可选 Skill。任务匹配时，请先用 {reader} 工具读取对应 SKILL.md 全文："]
    for skill in skills:
        lines.append(f"- {skill.name}（{skill.relative_path}）：{skill.description}")
    return "\n".join(lines)
