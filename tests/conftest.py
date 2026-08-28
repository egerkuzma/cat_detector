"""Import cat_detector off-Pi.

The module needs cv2, tflite_runtime and dotenv at import time, and reads three
required env vars at module level. tflite_runtime has no wheel for x86, so the
Pi-only dependencies are replaced with stubs before the import happens.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _stub(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


_stub(
    "cv2",
    resize=lambda frame, size: frame,
    cvtColor=lambda frame, code: frame,
    imdecode=lambda buf, flags: None,
    imwrite=lambda path, frame: True,
    IMREAD_COLOR=1,
    COLOR_BGR2GRAY=6,
)
_stub("tflite_runtime")
_stub("tflite_runtime.interpreter", Interpreter=object)
sys.modules["tflite_runtime"].interpreter = sys.modules["tflite_runtime.interpreter"]
_stub("dotenv", load_dotenv=lambda *a, **kw: False)

os.environ.setdefault("CAMERA_URL", "http://camera.invalid/snapshot.jpg")
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "test-token")
os.environ.setdefault("TELEGRAM_CHAT_ID", "test-chat")

sys.path.insert(0, str(ROOT))


@pytest.fixture
def cat_detector():
    import cat_detector

    return cat_detector
