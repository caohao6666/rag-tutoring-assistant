from __future__ import annotations

import sys
from pathlib import Path

# 让 pytest 在任意工作目录下都能 import app
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
