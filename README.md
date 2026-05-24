# AI Meeting Assistant

Simple Python CLI app for meeting audio.

## What it does

- transcribes audio with Whisper
- optionally diarizes speakers
- generates a structured report with OpenAI

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Use

```bash
meeting-assistant process meeting.mp3 --api-key sk-xxx
meeting-assistant config show
meeting-assistant config set whisper.model_size large
```

## Data Flow

1. Input file check
   The app first checks that the file exists and that the format is supported.
   If the file is missing, unsupported, or unreadable, the command stops with an error.

2. Audio normalization
   The file is converted with `ffmpeg` to WAV, 16kHz, mono.
   This makes the next steps use one consistent audio format.

3. File size condition
   If the processed audio is `<= 25MB`, the app keeps it as one file.
   If the processed audio is `> 25MB`, the app splits it into 10-minute chunks.

4. Whisper transcription
   The app loads the selected Whisper model once and reuses it.
   Each chunk is transcribed, then all chunk results are merged into one transcript.

5. Diarization condition
   If diarization is disabled, the app keeps the transcript without speaker labels.
   If diarization is enabled, the app runs `pyannote.audio` and assigns speakers to transcript segments.
   If overlapping speech is detected for more than 2 seconds, the segment is labeled `multiple speakers`.

6. LLM segmentation
   The full transcript is sent to the first prompt.
   This returns logical topic segments with topic, start time, end time, and summary.

7. LLM extraction
   Each topic segment is sent to the second prompt.
   This extracts decisions, action items, open questions, and key discussion points.

8. LLM synthesis
   All extracted segment results are sent to the final prompt.
   This produces the final structured report payload.

9. JSON parsing condition
   If the model returns valid JSON, the app uses it directly.
   If JSON parsing fails, the app tries regex extraction as a fallback.
   If fallback parsing also fails, the command stops with an error.

10. Report output
    The final payload is rendered into Markdown and written to the output report file.

## Project

```text
meeting_assistant/
  cli.py
  audio_utils.py
  whisper_engine.py
  diarizer.py
  client.py
  report.py
  config.py
  prompts.py
  models.py
main.py
default.yaml
requirements.txt
pyproject.toml
```
