"""通过标准输入/输出与隔离沙箱工作进程收发 JSON（Windows 走 WSL 2，Linux 直接运行）。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_DISTRO = "Ubuntu"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Sandbox:
    """复用一条工作进程通信管道，但每题每组测试的目录和 Bash 沙箱都会独立重建。"""

    def __init__(self, process):
        self.process = process
        # 工作进程启动后先做隔离自检，通过后第一行会打印环境信息 JSON
        self.info = self.receive()

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("沙箱工作进程未启动或已退出，请检查 bwrap 与环境配置")
        return json.loads(line)

    def grade(self, case, command):
        self.process.stdin.write(json.dumps([case, command]) + "\n")
        self.process.stdin.flush()
        return self.receive()


@contextmanager
def open_sandbox():
    """以非特权用户启动沙箱工作进程；隔离自检失败直接停止，绝不降级。"""
    if os.name == "nt":
        distro = os.environ.get("BASHLAB_DISTRO", DEFAULT_DISTRO)
        cmd = [
            "wsl.exe", "-d", distro, "-u", "nobody",
            "--exec", "/usr/bin/python3", "-I", "-B", "bashlab/worker.py",
        ]
    else:
        cmd = [sys.executable, "-I", "-B", "bashlab/worker.py"]

    with subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    ) as process:
        try:
            yield Sandbox(process)
        finally:
            process.stdin.close()
