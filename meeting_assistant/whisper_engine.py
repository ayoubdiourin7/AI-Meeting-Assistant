"""Whisper transcription engine with cached model loading."""

from __future__ import annotations

from typing import Any

from .audio_utils import _probe_duration
from .models import ProcessedAudio, TranscriptionResult, TranscriptSegment, WordTiming


ALLOWED_MODEL_SIZES = {"tiny", "base", "small", "medium", "large-v3"}
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _resolve_device(device: str) -> str:
    """Resolve a requested device to an available runtime target."""
    if device != "cuda":
        return device

    try:
        import torch
    except ImportError:
        return "cpu"

    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_model(model_size: str, device: str):
    """Load and cache a Whisper model by size and device."""
    if model_size not in ALLOWED_MODEL_SIZES:
        raise ValueError(f"Unsupported Whisper model size: {model_size}")

    resolved_device = _resolve_device(device)
    cache_key = (model_size, resolved_device)
    if cache_key not in _MODEL_CACHE:
        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError("openai-whisper is required for transcription.") from exc
        _MODEL_CACHE[cache_key] = whisper.load_model(model_size, device=resolved_device)
    return _MODEL_CACHE[cache_key]


def _normalize_segment(segment: dict[str, Any], offset_seconds: float) -> TranscriptSegment:
    """Convert a raw Whisper segment into an internal segment object."""
    words = []
    for word in segment.get("words", []):
        words.append(
            WordTiming(
                word=str(word.get("word", "")).strip(),
                start=float(word.get("start", 0.0)) + offset_seconds,
                end=float(word.get("end", 0.0)) + offset_seconds,
                probability=word.get("probability"),
            )
        )

    return TranscriptSegment(
        start=float(segment.get("start", 0.0)) + offset_seconds,
        end=float(segment.get("end", 0.0)) + offset_seconds,
        text=str(segment.get("text", "")).strip(),
        words=words,
    )


def transcribe_processed_audio(
    processed_audio: ProcessedAudio, model_size: str, language: str, device: str
) -> TranscriptionResult:
    """Transcribe normalized audio, chunking when required."""
    model = _load_model(model_size, device)
    language_arg = None if language == "auto" else language

    all_segments: list[TranscriptSegment] = []
    raw_chunks: list[dict[str, Any]] = []
    transcript_parts: list[str] = []
    detected_language: str | None = None
    offset_seconds = 0.0

    for chunk_path in processed_audio.chunk_paths:
        try:
            raw_result = model.transcribe(str(chunk_path), language=language_arg, verbose=False, word_timestamps=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to transcribe audio: {exc}") from exc

        if detected_language is None:
            detected_language = raw_result.get("language")

        raw_chunks.append(raw_result)
        transcript_parts.append(str(raw_result.get("text", "")).strip())
        for raw_segment in raw_result.get("segments", []):
            all_segments.append(_normalize_segment(raw_segment, offset_seconds))

        offset_seconds += _probe_duration(chunk_path)

    full_text = " ".join(part for part in transcript_parts if part).strip()
    if not full_text:
        raise RuntimeError("Transcription completed, but no text was returned.")

    return TranscriptionResult(
        text=full_text,
        language=detected_language,
        segments=all_segments,
        raw={
            "text": full_text,
            "language": detected_language,
            "segments": [
                {
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                    "speaker": segment.speaker,
                    "words": [
                        {
                            "word": word.word,
                            "start": word.start,
                            "end": word.end,
                            "probability": word.probability,
                        }
                        for word in segment.words
                    ],
                }
                for segment in all_segments
            ],
            "chunks": raw_chunks,
        },
    )
