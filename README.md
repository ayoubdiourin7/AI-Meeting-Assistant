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
