"""第 09 课 · 同一文件分两个进程运行，客户端通过标准输入输出调用本地加法工具。"""

import json
import sys
from pathlib import Path

import _project
from mini_pi.extensions.mcp import McpStdioClient, load_mcp_tools


def serve():
    """教学用服务端只处理本例的握手、列举和调用。标准输出只写协议消息。"""
    for line in sys.stdin:
        request = json.loads(line)
        method = request["method"]
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                      "serverInfo": {"name": "lesson-09", "version": "1.0"}}
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            schema = {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                      "required": ["a", "b"]}
            result = {"tools": [{"name": "add_numbers", "description": "求和", "inputSchema": schema}]}
        elif method == "tools/call":
            args = request["params"]["arguments"]
            result = {"content": [{"type": "text", "text": str(args["a"] + args["b"])}]}
        else:
            raise ValueError(method)
        print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)


def main():
    client = McpStdioClient([sys.executable, "-B", str(Path(__file__).resolve()), "--server"])
    try:
        client.connect()
        print("握手完成")
        tool, = load_mcp_tools(client)
        print("发现工具", tool.name)
        print("17 + 25 =", tool.run({"a": 17, "b": 25}))
    finally:
        client.close()


if __name__ == "__main__":
    if "--server" in sys.argv:
        serve()
    else:
        main()
