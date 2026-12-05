import sys

import pytest

from app.config import Settings
from app.tts.piper_engine import PiperEngine


def test_missing_piper_extra_says_how_to_install_it(monkeypatch, tmp_path):
    # Piper is an opt-in GPL extra: without it the engine must fail with the fix, not a bare ImportError.
    monkeypatch.setitem(sys.modules, "piper", None)
    engine = PiperEngine(Settings(api_token="t", models_dir=tmp_path))

    with pytest.raises(RuntimeError, match="uv sync --extra piper"):
        engine._get_voice("ar_JO-kareem-medium")
