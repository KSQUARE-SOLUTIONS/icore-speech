import importlib.util
import logging
import platform
import sys

from app.config import Settings
from app.stt.engine import SttEngine

logger = logging.getLogger("icore_speech")


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def mlx_installed() -> bool:
    return importlib.util.find_spec("mlx_whisper") is not None


def resolve_stt_engine(
    choice: str,
    *,
    apple_silicon: bool | None = None,
    mlx_available: bool | None = None,
) -> str:
    """Pick the STT backend. "auto" uses the Apple GPU (MLX) when this is an Apple Silicon Mac
    with the mlx extra installed, else faster-whisper (CPU/CUDA: Docker, Linux, Intel Macs).
    An explicit "mlx" that cannot run is a configuration error, not a silent fallback."""
    apple_silicon = is_apple_silicon() if apple_silicon is None else apple_silicon
    mlx_available = mlx_installed() if mlx_available is None else mlx_available
    if choice == "faster-whisper":
        return "faster-whisper"
    if choice == "mlx":
        if not apple_silicon:
            raise RuntimeError("ICORE_STT_ENGINE=mlx needs an Apple Silicon Mac; use faster-whisper here.")
        if not mlx_available:
            raise RuntimeError("ICORE_STT_ENGINE=mlx needs mlx-whisper: run `uv sync --extra mlx` (plus your other extras).")
        return "mlx"
    if choice == "auto":
        return "mlx" if apple_silicon and mlx_available else "faster-whisper"
    raise ValueError(f"Unknown STT engine '{choice}'. Use auto, mlx or faster-whisper.")


def build_stt_engine(settings: Settings) -> SttEngine:
    engine = resolve_stt_engine(settings.stt_engine)
    if engine == "mlx":
        from app.stt.mlx_engine import MlxWhisperEngine

        stt = MlxWhisperEngine(settings)
    else:
        from app.stt.faster_whisper_engine import FasterWhisperEngine

        stt = FasterWhisperEngine(settings)
    logger.info("stt engine=%s model=%s device=%s", stt.name, stt.model_name, stt.device)
    return stt
