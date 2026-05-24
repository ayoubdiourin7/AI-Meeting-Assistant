"""Speaker diarization using pyannote.audio.

This implementation uses `pyannote.audio` with the requested
`pyannote/speaker-diarization-3.1` pipeline instead of WhisperX so the
project keeps Whisper as the single transcription engine and layers
diarization on top of its segment output.
"""

from __future__ import annotations

from .models import DiarizationTurn, TranscriptSegment


def _resolve_device(device: str, torch_module) -> str:
    """Resolve the diarization runtime device."""
    if device != "cuda":
        return device
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def run_diarization(
    audio_path: str,
    model_name: str,
    hf_token: str | None,
    device: str,
    min_speakers: int,
    max_speakers: int,
) -> list[DiarizationTurn]:
    """Run speaker diarization and return diarization turns."""
    if not hf_token:
        raise RuntimeError("Diarization requires a Hugging Face token. Pass --hf-token or set HUGGINGFACE_TOKEN.")

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError("pyannote.audio is required for diarization.") from exc

    try:
        try:
            pipeline = Pipeline.from_pretrained(model_name, token=hf_token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(model_name, use_auth_token=hf_token)
        pipeline.to(torch.device(_resolve_device(device, torch)))
        diarization = pipeline(audio_path, min_speakers=min_speakers, max_speakers=max_speakers)
    except Exception as exc:
        raise RuntimeError(f"Failed to run diarization: {exc}") from exc

    turns: list[DiarizationTurn] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append(DiarizationTurn(start=float(turn.start), end=float(turn.end), speaker=str(speaker)))
    return turns


def assign_speakers(segments: list[TranscriptSegment], turns: list[DiarizationTurn]) -> list[TranscriptSegment]:
    """Assign speaker labels to transcript segments based on overlap."""
    labeled_segments: list[TranscriptSegment] = []
    for segment in segments:
        overlaps: dict[str, float] = {}
        for turn in turns:
            overlap_start = max(segment.start, turn.start)
            overlap_end = min(segment.end, turn.end)
            overlap = max(0.0, overlap_end - overlap_start)
            if overlap > 0:
                overlaps[turn.speaker] = overlaps.get(turn.speaker, 0.0) + overlap

        if not overlaps:
            segment.speaker = "unknown"
        elif len(overlaps) > 1 and sum(overlaps.values()) > 2.0:
            segment.speaker = "multiple speakers"
        else:
            segment.speaker = max(overlaps, key=overlaps.get)

        labeled_segments.append(segment)

    return labeled_segments
