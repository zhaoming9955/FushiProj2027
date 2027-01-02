"""第 02 课 · 让循环执行旧版网址测试，比较一轮和两轮的区别。"""

from _project import ROOT
from _script import ScriptedModel, python_command
from mini_pi.agent import run_agent
from mini_pi.tools_shell import create_shell_tool


def show_turn(event):
    if event["kind"] == "turn.start":
        roles = [message["role"] for message in event["messages"]]
        print(f"第 {event['turn']} 轮收到", " → ".join(roles))


def main():
    shell = create_shell_tool(ROOT / "exercises" / "slugify")
    steps = [("shell", {"command": python_command("-m unittest test_legacy.py")})]
    for limit in (1, 2):
        print(f"\n最多 {limit} 轮")
        result = run_agent(ScriptedModel(steps), "检查旧版网址", {"shell": shell},
                           max_turns=limit, on_event=show_turn)
        if result["status"] == "error":
            raise RuntimeError(result["text"])
        output = result["messages"][2]["content"]
        print(output.strip().replace("\r\n", "\n"))
        if not output.startswith("退出码 0\n"):
            raise RuntimeError("旧版网址测试未通过")
        print(result["status"], result["text"])


if __name__ == "__main__":
    main()
