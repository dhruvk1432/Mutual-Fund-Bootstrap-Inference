"""Make the local src/ layout importable for `python -m mfbootstrap...`.

This keeps the repo runnable without requiring an editable install first.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
