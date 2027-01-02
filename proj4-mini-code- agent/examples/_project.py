"""让直接运行的示例能找到同级目录外的 mini_pi，仅影响当前 Python 进程。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
