"""Transcript formatting and Markdown report rendering."""

from __future__ import annotations

from typing import Any

from .models import TranscriptSegment


def _format_timestamp(seconds: float) -> str:
    """Format seconds as M:SS."""
    total_seconds = max(0, int(seconds))
    minutes, remainder = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remainder:02d}"
    return f"{minutes}:{remainder:02d}"


def build_transcript_text(segments: list[TranscriptSegment]) -> str:
    """Render transcript segments as timestamped plain text."""
    lines: list[str] = []
    for segment in segments:
        speaker = segment.speaker or "speaker"
        lines.append(f"[{_format_timestamp(segment.start)}-{_format_timestamp(segment.end)}] {speaker}: {segment.text}")
    return "\n".join(lines)


def _render_bullets(items: list[Any], fallback: str = "None") -> list[str]:
    """Render JSON-like items as Markdown bullet lines."""
    if not items:
        return [f"- {fallback}"]

    rendered: list[str] = []
    for item in items:
        if isinstance(item, str):
            rendered.append(f"- {item}")
        elif isinstance(item, dict):
            parts = [f"{key}: {value}" for key, value in item.items() if value not in (None, "", [])]
            rendered.append(f"- {'; '.join(parts)}" if parts else "-")
        else:
            rendered.append(f"- {item}")
    return rendered


def render_markdown_report(
    report_payload: dict[str, Any], template: str, include_transcript: bool, transcript_text: str
) -> str:
    """Render the final JSON report payload into Markdown."""
    executive_summary = report_payload.get("executive_summary", [])
    decisions = report_payload.get("decisions", [])
    action_items = report_payload.get("action_items", [])
    open_questions = report_payload.get("open_questions", [])
    key_topics = report_payload.get("key_topics", report_payload.get("segments", []))

    lines = ["# Meeting Report", ""]

    lines.append("## Executive Summary")
    lines.extend(_render_bullets(executive_summary))
    lines.append("")

    lines.append("## Decisions")
    lines.extend(_render_bullets(decisions))
    lines.append("")

    lines.append("## Action Items")
    lines.extend(_render_bullets(action_items))
    lines.append("")

    if template != "executive":
        lines.append("## Open Questions")
        lines.extend(_render_bullets(open_questions))
        lines.append("")

        lines.append("## Key Topics")
        if isinstance(key_topics, list) and key_topics:
            for topic in key_topics:
                if isinstance(topic, dict):
                    title = topic.get("topic") or topic.get("title") or "Untitled Topic"
                    summary = topic.get("summary") or topic.get("details", {}).get("key_points", "")
                    lines.append(f"### {title}")
                    if summary:
                        lines.append(str(summary))
                    lines.append("")
        else:
            lines.append("- None")
            lines.append("")

    if include_transcript and transcript_text:
        lines.append("## Transcript")
        lines.append("")
        lines.append("```text")
        lines.append(transcript_text)
        lines.append("```")

    return "\n".join(lines).strip() + "\n"
