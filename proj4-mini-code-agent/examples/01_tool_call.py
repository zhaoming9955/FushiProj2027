"""第 01 课 · 展开一次读取请求，核对请求与回执的编号。"""

from _project import ROOT
from mini_pi.agent import execute_tool_call
from mini_pi.llm import DemoLLM
from mini_pi.tools_files import create_file_tools


def main():
    tools = {tool.name: tool for tool in create_file_tools(ROOT)}
    schemas = [tools["read"].to_openai_schema()]
    model = DemoLLM()
    messages = [{"role": "user", "content": "帮我看看 README.md"}]

    reply = model.complete("", messages, schemas)
    call = reply["tool_calls"][0]
    print("第 1 轮请求", call["id"], call["function"]["name"], call["function"]["arguments"])
    receipt = execute_tool_call(call, tools, turn=1)
    print("工具回执   ", receipt["tool_call_id"], receipt["content"].splitlines()[0])

    messages.extend([reply, receipt])
    answer = model.complete("", messages, schemas)
    print("第 2 轮答复", answer["content"])


if __name__ == "__main__":
    main()
