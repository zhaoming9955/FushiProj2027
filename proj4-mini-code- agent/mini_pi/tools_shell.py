"""Shell 工具与系统提示词拼装（Windows 下调用 PowerShell，Linux/macOS 下调用 Bash）。"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass
class Tool:
    """单个工具的统一结构：名称、说明、参数 Schema 与执行函数。"""

    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[[dict[str, Any]], str]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


SAFE_ENV_KEYS = {
    "path", "pathext", "systemroot", "systemdrive", "comspec", "windir",
    "temp", "tmp", "tmpdir", "home", "homedrive", "homepath",
    "userprofile", "appdata", "localappdata", "programfiles", "programfiles(x86)",
    "pythonpath", "lang",
}


def pick_safe_env() -> dict[str, str]:
    """只透传白名单环境变量，避免子进程意外打印 OPENAI_API_KEY。"""
    clean: dict[str, str] = {}
    for key, value in os.environ.items():
        lower = key.lower()
        if lower in SAFE_ENV_KEYS or lower.startswith("lc_"):
            clean[key] = value
    return clean


def run_shell_command(
    cwd: Path,
    command: str,
    timeout: int = 30,
    max_bytes: int = 24 * 1024,
) -> str:
    """在指定工作区执行一条 Shell 命令，捕获退出码与合并输出，超长自动截断。"""
    is_windows = os.name == "nt"
    if is_windows:
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
    else:
        argv = ["/bin/bash", "-c", command]

    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            env=pick_safe_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        raw = completed.stdout or b""
        truncated = len(raw) > max_bytes
        text = raw[:max_bytes].decode("utf-8", errors="replace")
        suffix = f"\n[输出超过 {max_bytes // 1024} KiB，已截断]" if truncated else ""
        return f"退出码 {completed.returncode}\n{text}{suffix}"
    except subprocess.TimeoutExpired as err:
        raw = (err.stdout or b"")[:max_bytes]
        text = raw.decode("utf-8", errors="replace")
        raise RuntimeError(f"命令执行超时（>{timeout}s）\n{text}") from err


def create_shell_tool(root: Path) -> Tool:
    """创建绑定在工作区根目录的 shell 工具。"""
    shell_name = "PowerShell" if os.name == "nt" else "Bash"

    def run(args: dict[str, Any]) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            raise ValueError("缺少必填参数：command")
        timeout = int(args.get("timeout", 30))
        return run_shell_command(root, command, timeout=timeout)

    return Tool(
        name="shell",
        description=f"在当前工作区执行 {shell_name} 命令，返回退出码与输出，可用于查目录、搜索文本或运行测试。",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": f"要执行的 {shell_name} 命令"},
                "timeout": {"type": "integer", "description": "超时秒数（默认 30）"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        run=run,
    )


def build_system_prompt(
    root: Path,
    shell_only: bool = False,
    skill_catalog: str = "",
) -> str:
    """组装系统提示词：告知工作区路径、Shell 环境，并按需附加 AGENTS.md 与 Skills 目录。"""
    if os.name == "nt":
        shell_hint = "Windows PowerShell（请使用标准 PowerShell 命令，避免 Linux 专用 heredoc 语法）"
    else:
        shell_hint = "Linux/macOS Bash"

    tool_hint = (
        "当前仅提供 shell 工具，请通过命令查看文件、修改代码并运行测试。"
        if shell_only
        else "查看和修改文件请优先使用 read / write / edit，执行搜索或运行测试请使用 shell。"
    )

    parts = [
        "你是一个务实的终端编程助手。",
        f"当前工作区目录：{root}",
        f"当前 Shell 环境：{shell_hint}",
        tool_hint,
        "工作原则：先收集真实文件内容或测试输出，再动手修改；修改后务必运行测试验证，严格依据工具输出汇报结果。",
    ]

    agents_file = root / "AGENTS.md"
    if agents_file.is_file():
        rules = agents_file.read_text(encoding="utf-8", errors="replace").strip()
        if rules:
            parts.append(f"以下是本项目根目录的 AGENTS.md 规则，请遵守：\n{rules[:6000]}")

    if skill_catalog.strip():
        parts.append(skill_catalog.strip())

    return "\n\n".join(parts)
