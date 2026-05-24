"""Audio validation, normalization, and chunking utilities."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from .models import ProcessedAudio


SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4"}


def _run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and return the completed result."""
    try:
        return subprocess.run(args, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required command not found: {args[0]}") from exc
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(stderr or f"Command failed: {' '.join(args)}") from exc


def _probe_media(path: Path) -> dict:
    """Read media metadata using ffprobe."""
    result = _run_command(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=index,codec_type,sample_rate",
            "-of",
            "json",
            str(path),
        ]
    )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid ffprobe output for {path}") from exc


def _get_audio_stream(metadata: dict) -> dict:
    """Return the first audio stream from ffprobe metadata."""
    for stream in metadata.get("streams", []):
        if stream.get("codec_type") == "audio":
            return stream
    raise RuntimeError("No audio stream found in input file.")


def _probe_duration(path: Path) -> float:
    """Return media duration in seconds."""
    metadata = _probe_media(path)
    return float(metadata.get("format", {}).get("duration", 0.0))


def validate_audio_file(audio_path: str) -> Path:
    """Validate that an input file exists, is supported, and is readable by ffprobe."""
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {path.suffix}. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    metadata = _probe_media(path)
    _get_audio_stream(metadata)
    duration = float(metadata.get("format", {}).get("duration", 0.0))
    if duration <= 0:
        raise RuntimeError("Invalid or corrupted media file: duration could not be determined.")

    return path


def convert_to_wav(audio_path: Path, output_path: Path) -> None:
    """Convert audio to 16kHz mono WAV."""
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(output_path),
        ]
    )


def split_audio(processed_path: Path, chunk_duration_minutes: int, output_dir: Path) -> list[Path]:
    """Split normalized audio into fixed-duration WAV chunks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = output_dir / "chunk_%03d.wav"
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(processed_path),
            "-f",
            "segment",
            "-segment_time",
            str(chunk_duration_minutes * 60),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(pattern),
        ]
    )
    chunk_paths = sorted(output_dir.glob("chunk_*.wav"))
    if not chunk_paths:
        raise RuntimeError("Chunking failed: no audio segments were created.")
    return chunk_paths


def process_audio(audio_path: str, chunk_duration_minutes: int = 10, max_file_size_mb: int = 25) -> ProcessedAudio:
    """Validate, normalize, and optionally chunk a media file."""
    source_path = validate_audio_file(audio_path)
    working_directory = Path(tempfile.mkdtemp(prefix="meeting_assistant_"))
    processed_path = working_directory / "normalized.wav"

    convert_to_wav(source_path, processed_path)

    metadata = _probe_media(processed_path)
    audio_stream = _get_audio_stream(metadata)
    duration_seconds = float(metadata.get("format", {}).get("duration", 0.0))
    sample_rate = int(audio_stream.get("sample_rate", 16000))
    file_size_bytes = processed_path.stat().st_size

    chunk_paths = [processed_path]
    if file_size_bytes > max_file_size_mb * 1024 * 1024:
        chunk_paths = split_audio(processed_path, chunk_duration_minutes, working_directory / "chunks")

    return ProcessedAudio(
        source_path=source_path,
        processed_path=processed_path,
        chunk_paths=chunk_paths,
        duration_seconds=duration_seconds,
        sample_rate=sample_rate,
        file_size_bytes=file_size_bytes,
        working_directory=working_directory,
    )
