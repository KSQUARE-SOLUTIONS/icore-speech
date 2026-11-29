import pytest

from app import stt as stt_module
from app.config import Settings
from app.stt import build_stt_engine, resolve_stt_engine
from app.stt.faster_whisper_engine import FasterWhisperEngine
from app.stt.mlx_engine import MlxWhisperEngine


@pytest.mark.parametrize(
    ("apple_silicon", "mlx_available", "expected"),
    [
        (True, True, "mlx"),
        (True, False, "faster-whisper"),  # Mac without `uv sync --extra mlx`
        (False, False, "faster-whisper"),  # Docker / Linux server
        (False, True, "faster-whisper"),
    ],
)
def test_auto_uses_the_apple_gpu_only_when_it_can(apple_silicon, mlx_available, expected):
    assert resolve_stt_engine("auto", apple_silicon=apple_silicon, mlx_available=mlx_available) == expected


def test_faster_whisper_is_always_allowed():
    assert resolve_stt_engine("faster-whisper", apple_silicon=True, mlx_available=True) == "faster-whisper"
    assert resolve_stt_engine("faster-whisper", apple_silicon=False, mlx_available=False) == "faster-whisper"


@pytest.mark.parametrize(("apple_silicon", "mlx_available", "message"), [(False, True, "Apple Silicon"), (True, False, "--extra mlx")])
def test_explicit_mlx_fails_loudly_instead_of_falling_back(apple_silicon, mlx_available, message):
    with pytest.raises(RuntimeError, match=message):
        resolve_stt_engine("mlx", apple_silicon=apple_silicon, mlx_available=mlx_available)


def test_unknown_engine_is_rejected():
    with pytest.raises(ValueError):
        resolve_stt_engine("whisper.cpp", apple_silicon=True, mlx_available=True)


@pytest.mark.parametrize(("resolved", "engine_class", "model", "device"), [
    ("mlx", MlxWhisperEngine, "mlx-community/test-model", "metal"),
    ("faster-whisper", FasterWhisperEngine, "large-v3", "cpu"),
])
def test_build_returns_the_resolved_engine_without_loading_a_model(monkeypatch, resolved, engine_class, model, device):
    monkeypatch.setattr(stt_module, "resolve_stt_engine", lambda choice: resolved)
    settings = Settings(_env_file=None, stt_model="large-v3", stt_mlx_model="mlx-community/test-model", stt_device="cpu")
    engine = build_stt_engine(settings)
    assert isinstance(engine, engine_class)
    assert (engine.model_name, engine.device, engine.is_loaded) == (model, device, False)


def test_engine_setting_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("ICORE_STT_ENGINE", "faster-whisper")
    assert Settings(_env_file=None).stt_engine == "faster-whisper"
    assert Settings(_env_file=None, stt_engine="auto").stt_engine == "auto"
