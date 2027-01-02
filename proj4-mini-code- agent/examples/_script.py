"""第 02、07 课共用的离线模型。每轮发出一条预设请求，工具由 run_agent 实际执行。"""

import json
import os
import shlex
import sys


def python_command(args):
    """用编辑器选中的 Python 跑练习，路径含空格时也能启动。"""
    if os.name == "nt":
        executable = "& '" + sys.executable.replace("'", "''") + "'"
    else:
        executable = shlex.quote(sys.executable)
    return f"{executable} -B {args}"


class ScriptedModel:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.count = 0

    def complete(self, system, messages, tools, on_text=None):
        step = next(self.steps, None)
        if step is None:
            return {"role": "assistant", "content": "脚本已走完，本轮没有新的工具请求。"}

        name, args = step
        self.count += 1
        call = {
            "id": f"step-{self.count}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }
        return {"role": "assistant", "content": "", "tool_calls": [call]}
