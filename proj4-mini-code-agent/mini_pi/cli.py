"""命令行入口：支持单次提问、交互式多轮对话、上下文观测与拓展模块挂载。"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any

from .agent import run_agent
from .extensions.mcp import McpStdioClient, load_mcp_tools
from .extensions.skills import discover_skills, format_skill_catalog
from .llm import DemoLLM, OpenAICompatibleLLM
from .session import Session, compact_session, format_context_stats, list_sessions, micro_compact
from .tools_files import create_file_tools
from .tools_shell import Tool, build_system_prompt, create_shell_tool

SLASH_HELP = """交互模式斜杠命令：
  /help              显示帮助
  /context           查看当前会话的上下文 Token 估算与消息清单
  /compact           手动触发会话摘要压缩
  /sessions          列出已保存的历史会话
  /resume [ID]       切换或恢复历史会话
  /exit              退出程序"""


def create_llm(demo: bool, model_arg: str | None) -> Any:
    if demo:
        return DemoLLM()
    model_name = model_arg or os.environ.get("MINIPI_MODEL")
    if not model_name:
        raise ValueError("请通过 --model 或环境变量 MINIPI_MODEL 指定模型名，或传入 --demo 离线演示")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("请先设置环境变量 OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return OpenAICompatibleLLM(model=model_name, api_key=api_key, base_url=base_url)


def build_tool_map(root: Path, shell_only: bool, extra_tools: list[Tool] | None = None) -> dict[str, Tool]:
    tools: list[Tool] = [create_shell_tool(root)]
    if not shell_only:
        tools.extend(create_file_tools(root))
    if extra_tools:
        tools.extend(extra_tools)
    return {tool.name: tool for tool in tools}


def resolve_system_prompt(root: Path, skills_dir: Path, shell_only: bool) -> str:
    skills = discover_skills(skills_dir, root)
    catalog = format_skill_catalog(skills, shell_only=shell_only)
    return build_system_prompt(root, shell_only=shell_only, skill_catalog=catalog)


def ask_once(prompt: str, state: dict[str, Any]) -> dict[str, Any]:
    if not state["no_session"] and state["session"] is None:
        state["session"] = Session.open(state["sessions_dir"])

    system = resolve_system_prompt(state["root"], state["skills_dir"], state["shell_only"])
    tools = build_tool_map(state["root"], state["shell_only"], state["extra_tools"])
    session: Session | None = state["session"]
    streamed = False

    def on_event(event: dict[str, Any]) -> None:
        nonlocal streamed
        kind = event["kind"]
        if kind == "turn.start":
            streamed = False
            if state["debug_messages"]:
                print(f"\n--- [第 {event['turn']} 轮发送给模型的上下文] ---", file=sys.stderr)
                print(format_context_stats(event["messages"], system, state["budget"]), file=sys.stderr)
                print("----------------------------------------", file=sys.stderr)
        elif kind == "text.delta":
            streamed = True
            print(event["text"], end="", flush=True)
        elif kind == "tool.start":
            if streamed:
                print("", flush=True)
                streamed = False
            print(f"[工具开始] {event['name']}", file=sys.stderr)
        elif kind == "tool.end":
            status = "失败" if event["error"] else "成功"
            print(f"[工具结束] {event['name']} ({status}, {event['ms']}ms)", file=sys.stderr)

    def prepare(current_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if session is not None:
            try:
                compact_session(session, state["llm"], budget=state["budget"], system=system)
            except Exception as exc:  # noqa: BLE001
                print(f"[压缩提示] {exc}", file=sys.stderr)
            return micro_compact(session.get_visible_messages())
        return micro_compact(current_messages)

    result = run_agent(
        llm=state["llm"],
        prompt=prompt,
        tools=tools,
        history=session.get_visible_messages() if session else None,
        system=system,
        on_event=on_event,
        on_batch=session.append_batch if session else None,
        prepare_messages=prepare,
    )

    if streamed:
        print("", flush=True)
    elif result["status"] == "complete" and result["text"]:
        print(result["text"])

    if result["status"] != "complete":
        print(f"[运行结束: {result['status']}] {result['text']}", file=sys.stderr)
    return result


def handle_slash_command(line: str, state: dict[str, Any]) -> str:
    parts = line[1:].split(" ", 1)
    cmd = parts[0].strip()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "help":
        return SLASH_HELP
    if cmd == "context":
        system = resolve_system_prompt(state["root"], state["skills_dir"], state["shell_only"])
        session: Session | None = state["session"]
        msgs = micro_compact(session.get_visible_messages()) if session else []
        return format_context_stats(msgs, system, state["budget"])
    if cmd == "sessions":
        return json.dumps(list_sessions(state["sessions_dir"]), ensure_ascii=False, indent=2)
    if cmd == "resume":
        if state["no_session"]:
            raise ValueError("当前处于 --no-session 模式，无法恢复会话")
        sessions = list_sessions(state["sessions_dir"])
        target_id = arg or (sessions[0]["id"] if sessions else "")
        if not target_id:
            raise ValueError("当前还没有已保存的历史会话")
        state["session"] = Session.open(state["sessions_dir"], target_id)
        return f"已切换到会话：{state['session'].id}"
    if cmd == "compact":
        if state["session"] is None:
            raise ValueError("压缩功能需要启用会话持久化（请勿使用 --no-session）")
        done = compact_session(state["session"], state["llm"])
        return "会话历史已完成摘要压缩" if done else "当前历史较短，无需压缩"
    raise ValueError(f"未知命令：/{cmd}（输入 /help 查看所有命令）")


def start_interactive(state: dict[str, Any]) -> None:
    print("欢迎使用 Mini Pi Py。输入 /help 查看命令，输入 /exit 退出。")
    while True:
        try:
            line = input("mini-pi-py › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            break

        if not line:
            continue
        if line in ("/exit", "/quit"):
            break

        try:
            if line.startswith("/"):
                print(handle_slash_command(line, state))
            else:
                ask_once(line, state)
        except KeyboardInterrupt:
            print("\n已取消当前轮次。", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"错误：{exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mini Pi Py —— 极简 Coding Agent")
    parser.add_argument("prompt", nargs="*", help="单次执行的提示词；留空则进入交互模式")
    parser.add_argument("--cwd", default=".", help="指定工作区目录（默认当前目录）")
    parser.add_argument("--model", help="指定模型名（也可设环境变量 MINIPI_MODEL）")
    parser.add_argument("--demo", action="store_true", help="使用离线演示模型")
    parser.add_argument("--shell-only", action="store_true", help="只启用 shell 工具")
    parser.add_argument("--budget", type=int, default=24000, help="自动压缩的估算 Token 预算（默认 24000）")
    parser.add_argument("--debug-messages", action="store_true", help="每轮调用前打印上下文统计")
    parser.add_argument("--continue", dest="continue_last", action="store_true", help="恢复最近一次历史会话")
    parser.add_argument("--resume", help="恢复指定 ID 的历史会话")
    parser.add_argument("--no-session", action="store_true", help="不落盘保存本次对话")
    parser.add_argument("--skills-dir", help="指定 Skills 目录（默认 <cwd>/skills）")
    parser.add_argument("--mcp", help="挂载一个本地 stdio MCP Server 命令")
    args = parser.parse_args(argv)

    if args.budget < 256:
        raise ValueError("--budget 必须是至少为 256 的整数")

    root = Path(args.cwd).resolve()
    sessions_dir = root / ".mini-pi-py" / "sessions"
    skills_dir = Path(args.skills_dir).resolve() if args.skills_dir else (root / "skills")
    llm = create_llm(args.demo, args.model)

    mcp_client: McpStdioClient | None = None

    session: Session | None = None
    if not args.no_session:
        resume_id = args.resume
        if not resume_id and args.continue_last:
            saved = list_sessions(sessions_dir)
            resume_id = saved[0]["id"] if saved else None
        if resume_id:
            session = Session.open(sessions_dir, resume_id)

    state: dict[str, Any] = {
        "root": root,
        "sessions_dir": sessions_dir,
        "skills_dir": skills_dir,
        "llm": llm,
        "session": session,
        "no_session": args.no_session,
        "shell_only": args.shell_only,
        "budget": args.budget,
        "debug_messages": args.debug_messages,
        "extra_tools": [],
    }

    try:
        if args.mcp:
            mcp_client = McpStdioClient(shlex.split(args.mcp, posix=(os.name != "nt")), cwd=root)
            mcp_client.connect()
            state["extra_tools"] = load_mcp_tools(mcp_client, prefix="mcp")
        prompt_text = " ".join(args.prompt).strip()
        if not prompt_text and sys.stdin.isatty():
            start_interactive(state)
            return 0
        if not prompt_text:
            prompt_text = sys.stdin.read().strip()
        if not prompt_text:
            parser.print_help()
            return 0

        result = ask_once(prompt_text, state)
        if state["session"] is not None:
            print(f"会话 ID：{state['session'].id}", file=sys.stderr)
        return 0 if result["status"] == "complete" else 1
    finally:
        if mcp_client is not None:
            mcp_client.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"启动失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
