"""点击运行即可离线读取本项目 README。提供命令行参数时交给原有 CLI。"""

import sys
from pathlib import Path

from mini_pi.cli import main


if __name__ == "__main__":
    project = Path(__file__).resolve().parent
    demo = ["--cwd", str(project), "--demo", "--no-session", "--debug-messages", "帮我看看 README.md"]
    raise SystemExit(main(sys.argv[1:] or demo))
