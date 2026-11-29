import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.config import Settings
from app.stt.engine import Segment, SttEngine, Transcription

SAMPLE_RATE = 16000


class MlxWhisperEngine(SttEngine):
    """Whisper on the Apple GPU through MLX (mlx-whisper). Needs Apple Silicon and
    `uv sync --extra mlx`.

    Every MLX call runs on one dedicated thread: MLX streams belong to the thread that created
    them, and FastAPI runs sync endpoints on a pool of threads. One thread also serialises calls.
    mlx-whisper only decodes greedily, so app/stt/mlx_beam.py adds beam search (ICORE_STT_MLX_BEAM_SIZE). Silence is cut with the same Silero VAD the faster-whisper path
    uses, so both engines see the same speech."""

    name = "mlx"

    def __init__(self, settings: Settings):
        self._settings = settings
        self._model = None
        self._model_path: str | None = None
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-stt")

    @property
    def model_name(self) -> str:
        return self._settings.stt_mlx_model

    @property
    def device(self) -> str:
        return "metal"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is None:
            self._worker.submit(self._load).result()

    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        initial_prompt: str | None = None,
    ) -> Transcription:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
        return self._worker.submit(self._transcribe, audio, language, initial_prompt).result()

    # Everything below runs on the worker thread.

    def _load(self) -> None:
        if self._model is not None:
            return
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        from app.stt import mlx_beam

        mlx_beam.install()
        # Cap MLX's buffer cache so one request cannot grow the process by gigabytes of reusable
        # buffers (peak 5.1 GB uncapped); see the clear_cache() call in _transcribe.
        mx.set_cache_limit(512 * 1024 * 1024)

        model = self._settings.stt_mlx_model
        if Path(model).exists():
            path = model
        else:
            from huggingface_hub import snapshot_download

            path = snapshot_download(repo_id=model, cache_dir=str(self._settings.models_dir / "whisper"))
        # ModelHolder is mlx_whisper.transcribe's one-model cache; loading through it means the
        # transcribe call below reuses this model instead of loading a second copy.
        self._model = ModelHolder.get_model(path, mx.float16)
        self._model_path = path

    def _transcribe(self, audio: np.ndarray, language: str | None, initial_prompt: str | None) -> Transcription:
        import mlx.core as mx

        self._load()
        try:
            return self._decode(audio, language, initial_prompt)
        finally:
            # MLX keeps freed GPU buffers for reuse: ~3 GB after one large-v3 request, on top of the
            # 1.7 GB of weights. Handing them back keeps the server at ~2.2 GB on a Mac short of RAM.
            mx.clear_cache()

    def _decode(self, audio: np.ndarray, language: str | None, initial_prompt: str | None) -> Transcription:
        started = time.perf_counter()
        audio_seconds = round(len(audio) / SAMPLE_RATE, 2)

        timestamps = None
        if self._settings.stt_vad_filter:
            from faster_whisper.vad import SpeechTimestampsMap, VadOptions, collect_chunks, get_speech_timestamps

            chunks = get_speech_timestamps(audio, VadOptions())
            if not chunks:
                return self._result("", language or "", 1.0, audio_seconds, started, [])
            audio = np.concatenate(collect_chunks(audio, chunks)[0])
            timestamps = SpeechTimestampsMap(chunks, SAMPLE_RATE)

        probability = 1.0
        if language is None:
            language, probability = self._detect_language(audio)

        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self._model_path,
            language=language,
            task="transcribe",
            initial_prompt=initial_prompt,
            beam_size=self._settings.stt_mlx_beam_size if self._settings.stt_mlx_beam_size > 1 else None,
            verbose=None,
        )
        segments = []
        for s in result["segments"]:
            start, end = s["start"], s["end"]
            if timestamps is not None:
                start, end = timestamps.get_original_time(start), timestamps.get_original_time(end, is_end=True)
            segments.append(Segment(round(start, 2), round(end, 2), s["text"].strip()))

        text = " ".join(s.text for s in segments if s.text).strip()
        return self._result(text, language, probability, audio_seconds, started, segments)

    def _detect_language(self, audio: np.ndarray) -> tuple[str, float]:
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim

        mel = log_mel_spectrogram(audio, n_mels=self._model.dims.n_mels)
        _, probs = self._model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16))
        language = max(probs, key=probs.get)
        return language, float(probs[language])

    def _result(self, text, language, probability, audio_seconds, started, segments) -> Transcription:
        return Transcription(
            text=text,
            language=language,
            language_probability=round(probability, 3),
            audio_seconds=audio_seconds,
            processing_ms=int((time.perf_counter() - started) * 1000),
            model=self.model_name,
            segments=segments,
        )
