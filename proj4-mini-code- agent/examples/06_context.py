"""第 06 课 · 复现首页动图，检查压缩前后的词元估算与最近一对消息。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import _project
from mini_pi.session import Session, compact_session, estimate_tokens


class SummaryModel:
    """固定摘要便于复现数字，真实模型生成的摘要需要人工核对。"""

    def complete(self, system, messages, tools):
        return {"role": "assistant", "content": "关键约束：必须保留 add 函数接口。"}


def main(folder):
    session = Session.open(folder)
    session.append_batch([{"role": "user", "content": "请保留 add 函数接口。" + "历史背景" * 300}])
    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}
    session.append_batch([
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "1: def add(a, b): return a + b"},
    ])

    print("压缩前估算词元数", estimate_tokens(session.get_visible_messages()))
    compact_session(session, SummaryModel(), keep_batches=1)
    visible = session.get_visible_messages()
    print("压缩后估算词元数", estimate_tokens(visible))
    summary, request, receipt = visible
    print(summary["content"])
    print("请求", request["tool_calls"][0]["id"], "回执", receipt["tool_call_id"], receipt["content"])
    print("日志仍保留的原始批次数", len(session.get_all_batches()))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
