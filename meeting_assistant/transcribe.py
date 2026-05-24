"""Backward-compatible transcription helper."""

from .audio_utils import process_audio
from .config import load_config
from .whisper_engine import transcribe_processed_audio


def transcribe_audio(audio_path: str) -> str:
    """Transcribe an audio file and return the full transcript text."""
    config = load_config()
    processed_audio = process_audio(
        audio_path=audio_path,
        chunk_duration_minutes=int(config.get("audio", {}).get("chunk_duration_minutes", 10)),
        max_file_size_mb=int(config.get("audio", {}).get("max_file_size_mb", 25)),
    )
    transcription = transcribe_processed_audio(
        processed_audio=processed_audio,
        model_size=str(config.get("whisper", {}).get("model_size", "base")),
        language=str(config.get("whisper", {}).get("language", "auto")),
        device=str(config.get("whisper", {}).get("device", "cpu")),
    )
    return transcription.text
