"""第 04 课 · 两行都匹配时拒绝编辑，补全上下文后只改一行。"""

from pathlib import Path
from tempfile import TemporaryDirectory

import _project
from mini_pi.tools_files import create_file_tools


def main(root):
    tools = {tool.name: tool for tool in create_file_tools(root)}
    path = "urls.txt"
    print(tools["write"].run({"path": path, "text": "旧版 hello_world\n新版 hello_world\n"}))
    print(tools["read"].run({"path": path}))

    try:
        tools["edit"].run({"path": path, "oldText": "hello_world", "newText": "hello-world"})
    except ValueError as error:
        print("第一次编辑被拒绝", error)

    print(tools["edit"].run({"path": path, "oldText": "新版 hello_world", "newText": "新版 hello-world"}))
    print(tools["read"].run({"path": path}))


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(Path(folder))
