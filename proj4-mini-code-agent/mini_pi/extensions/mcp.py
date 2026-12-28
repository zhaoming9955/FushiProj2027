"""拓展 B：零第三方依赖的极简 stdio MCP（Model Context Protocol）客户端。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from ..tools_shell import Tool


class McpStdioClient:
    """
    通过标准输入输出（每行一条 JSON-RPC 2.0）与本地 MCP Server 通信：
    initialize -> notifications/initialized -> tools/list -> tools/call。
    """

    def __init__(self, command: list[str], cwd: Path | None = None) -> None:
        self.command = command
        self.cwd = cwd
        self.process: subprocess.Popen[str] | None = None
        self.next_id = 1

    def connect(self) -> None:
        self.process = subprocess.Popen(
            self.command,
            cwd=str(self.cwd) if self.cwd else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "mini-pi-py", "version": "1.0.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if not self.process or not self.process.stdin:
            raise RuntimeError("MCP 客户端尚未连接")
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self.process.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        if not self.process or not self.process.stdin or not self.process.stdout:
            raise RuntimeError("MCP 客户端尚未连接")

        req_id = self.next_id
        self.next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

        # 逐行读取 stdout，跳过不带 id 的服务端通知，直到拿到匹配 req_id 的响应
        for raw_line in self.process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") != req_id:
                continue
            if "error" in msg:
                err = msg["error"]
                raise RuntimeError(f"MCP 错误 ({err.get('code')})：{err.get('message')}")
            return msg.get("result")

        raise RuntimeError(f"MCP 进程在响应 {method} 前意外退出")

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else []
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        blocks = result.get("content") if isinstance(result, dict) else []
        parts = [
            str(block.get("text", "")) if block.get("type") == "text" else json.dumps(block, ensure_ascii=False)
            for block in (blocks or [])
        ]
        text = "\n".join(parts)
        if isinstance(result, dict) and result.get("isError"):
            raise RuntimeError(text or f"MCP 工具 {name} 执行失败")
        return text or json.dumps(result, ensure_ascii=False)

    def close(self) -> None:
        if self.process:
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream:
                    stream.close()
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None


def load_mcp_tools(client: McpStdioClient, prefix: str = "mcp") -> list[Tool]:
    """将 MCP Server 暴露的工具列表包装为本项目统一的 Tool 对象。"""
    tools: list[Tool] = []
    for remote in client.list_tools():
        remote_name = str(remote.get("name", ""))
        local_name = f"{prefix}_{remote_name}" if prefix else remote_name
        schema = remote.get("inputSchema") or {"type": "object", "properties": {}, "required": []}

        def make_runner(tool_name: str):
            return lambda args: client.call_tool(tool_name, args)

        tools.append(
            Tool(
                name=local_name,
                description=str(remote.get("description") or f"MCP 工具：{remote_name}"),
                parameters=schema,
                run=make_runner(remote_name),
            )
        )
    return tools
