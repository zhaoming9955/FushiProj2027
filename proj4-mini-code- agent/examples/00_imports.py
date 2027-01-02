"""第 00 课 · 文件位置、工作目录和包名。"""

from pathlib import Path

from _project import ROOT
from mini_pi import cli


if __name__ == "__main__":
    print("启动时的工作目录", Path.cwd())
    print("项目目录", ROOT)
    print("导入的文件", cli.__file__)
    print("模块名", cli.__name__)
    print("所属包", cli.__package__)
    print("在这个包里，from .agent import run_agent 指向", cli.run_agent.__module__)
