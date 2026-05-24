"""Prompt templates for LLM analysis."""


SEGMENTATION_PROMPT = """You are a meeting analyst. Divide the following transcript into logical topic segments.
For each segment, provide: topic title, start timestamp, end timestamp, and a 1-sentence summary.
Transcript: {transcript}
Output as JSON list: [{"topic": "...", "start": "0:00", "end": "5:30", "summary": "..."}]"""

EXTRACTION_PROMPT = """Extract structured information from this meeting segment.
Segment: {segment}
Identify:
1. Decisions made (what was decided, why, any dissent)
2. Action items (specific task, owner if mentioned, deadline if mentioned, priority)
3. Open questions (unresolved items, who needs to answer)
4. Key discussion points (main arguments, concerns)

Output strict JSON:
{"decisions": [...], "action_items": [...], "open_questions": [...], "key_points": [...]}"""

REPORT_PROMPT = """Synthesize the following meeting segments into a final report.
Segments: {segments}
Create:
- Executive summary (3-5 bullets)
- All decisions with context
- All action items (flag "NEEDS_ASSIGNMENT" if owner unclear, infer deadline if implied)
- All open questions
- Key topics with summaries

Output strict JSON matching the MeetingReport schema."""
