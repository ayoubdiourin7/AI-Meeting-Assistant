"""Shared data models for meeting processing."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class WordTiming:
    """A word-level transcription item."""

    word: str
    start: float
    end: float
    probability: Optional[float] = None


@dataclass
class TranscriptSegment:
    """A single transcript segment with optional speaker attribution."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    words: list[WordTiming] = field(default_factory=list)


@dataclass
class ProcessedAudio:
    """Metadata for normalized audio ready for transcription."""

    source_path: Path
    processed_path: Path
    chunk_paths: list[Path]
    duration_seconds: float
    sample_rate: int
    file_size_bytes: int
    working_directory: Path


@dataclass
class TranscriptionResult:
    """Structured transcription output."""

    text: str
    language: Optional[str]
    segments: list[TranscriptSegment]
    raw: dict[str, Any]


@dataclass
class DiarizationTurn:
    """A diarization span for a single speaker."""

    start: float
    end: float
    speaker: str
