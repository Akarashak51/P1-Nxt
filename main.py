"""Root ASGI entrypoint so `uvicorn main:app --reload` works cleanly without PYTHONPATH setup."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from agentnet.api.app import create_app  # noqa: E402

app = create_app()
