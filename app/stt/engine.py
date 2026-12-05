from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str
    language_probability: float
    audio_seconds: float
    processing_ms: int
    model: str
    segments: list[Segment] = field(default_factory=list)


class SttEngine(ABC):
    """One loaded Whisper model. Implementations load lazily, keep a single model in memory
    and serialise calls, so one server never holds two STT models."""

    name: str

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    @abstractmethod
    def device(self) -> str: ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        language: str | None,
        initial_prompt: str | None = None,
    ) -> Transcription: ...
