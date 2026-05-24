"""OpenAI client for transcript segmentation, extraction, and synthesis."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from .models import TranscriptSegment
from .prompts import EXTRACTION_PROMPT, REPORT_PROMPT, SEGMENTATION_PROMPT


def _parse_json_response(payload: str) -> Any:
    """Parse JSON, falling back to regex extraction when needed."""
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", payload, re.DOTALL)
        if not match:
            raise RuntimeError("Model output was not valid JSON.")
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise RuntimeError("Model output could not be parsed as JSON.") from exc


def _call_openai(prompt: str, api_key: str, model: str, temperature: float, max_tokens: int) -> str:
    """Call the OpenAI API with retry and exponential backoff."""
    try:
        from openai import APIError, OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for report generation.") from exc

    client = OpenAI(api_key=api_key)
    delay_seconds = 1.0

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("The model returned an empty response.")
            return content
        except APIError as exc:
            if attempt == 2:
                raise RuntimeError(f"OpenAI API error: {exc}") from exc
            time.sleep(delay_seconds)
            delay_seconds *= 2
        except Exception as exc:
            if attempt == 2:
                raise RuntimeError(f"Failed to call OpenAI: {exc}") from exc
            time.sleep(delay_seconds)
            delay_seconds *= 2

    raise RuntimeError("OpenAI request failed after retries.")


def _timestamp_to_seconds(value: str) -> float:
    """Convert M:SS or H:MM:SS timestamps into seconds."""
    parts = [int(part) for part in value.strip().split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return float(minutes * 60 + seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return float(hours * 3600 + minutes * 60 + seconds)
    raise ValueError(f"Invalid timestamp: {value}")


def _segment_excerpt(segment_info: dict[str, Any], transcript_segments: list[TranscriptSegment]) -> str:
    """Extract transcript text for one logical segment."""
    start_seconds = _timestamp_to_seconds(str(segment_info.get("start", "0:00")))
    end_seconds = _timestamp_to_seconds(str(segment_info.get("end", "0:00")))

    matching_lines: list[str] = []
    for transcript_segment in transcript_segments:
        if transcript_segment.end < start_seconds or transcript_segment.start > end_seconds:
            continue
        speaker = transcript_segment.speaker or "speaker"
        matching_lines.append(
            f"[{_format_timestamp(transcript_segment.start)}-{_format_timestamp(transcript_segment.end)}] "
            f"{speaker}: {transcript_segment.text}"
        )

    return "\n".join(matching_lines) or segment_info.get("summary", "")


def _format_timestamp(seconds: float) -> str:
    """Format seconds as M:SS."""
    total_seconds = max(0, int(seconds))
    minutes, remainder = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remainder:02d}"
    return f"{minutes}:{remainder:02d}"


def analyze_transcript(
    transcript_text: str,
    transcript_segments: list[TranscriptSegment],
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Run the three-stage LLM pipeline and return a report payload."""
    segmentation_payload = _call_openai(
        SEGMENTATION_PROMPT.format(transcript=transcript_text),
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    segments = _parse_json_response(segmentation_payload)
    if not isinstance(segments, list):
        raise RuntimeError("Segmentation output must be a JSON list.")

    enriched_segments: list[dict[str, Any]] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        excerpt = _segment_excerpt(segment, transcript_segments)
        extraction_payload = _call_openai(
            EXTRACTION_PROMPT.format(segment=excerpt),
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        extraction = _parse_json_response(extraction_payload)
        if not isinstance(extraction, dict):
            raise RuntimeError("Extraction output must be a JSON object.")
        enriched_segments.append(
            {
                "topic": segment.get("topic", "Untitled"),
                "start": segment.get("start", "0:00"),
                "end": segment.get("end", "0:00"),
                "summary": segment.get("summary", ""),
                "details": extraction,
            }
        )

    synthesis_payload = _call_openai(
        REPORT_PROMPT.format(segments=json.dumps(enriched_segments, ensure_ascii=False)),
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    report = _parse_json_response(synthesis_payload)
    if not isinstance(report, dict):
        raise RuntimeError("Final report output must be a JSON object.")

    report.setdefault("segments", enriched_segments)
    return report
