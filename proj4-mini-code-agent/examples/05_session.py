"""第 05 课 · 把一次完整对话写进临时日志，再按会话 ID 重新打开。"""

from pathlib import Path
from tempfile import TemporaryDirectory

from _project import ROOT
from mini_pi.agent import run_agent
from mini_pi.llm import DemoLLM
from mini_pi.session import Session, format_context_stats
from mini_pi.tools_files import create_file_tools


def main(folder):
    session = Session.open(folder)
    tools = {tool.name: tool for tool in create_file_tools(ROOT)}
    result = run_agent(DemoLLM(), "读取 README", tools, on_batch=session.append_batch)
    if result["status"] != "complete":
        raise RuntimeError(result["text"])

    print("临时日志", session.file_path.name)
    restored = Session.open(folder, session.id)
    for batch in restored.get_all_batches():
        print("同一批写入", [message["role"] for message in batch["messages"]])
    print("重新打开后的消息")
    print(format_context_stats(restored.get_visible_messages(), system="", budget=24000))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
