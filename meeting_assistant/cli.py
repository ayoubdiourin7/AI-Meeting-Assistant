"""CLI entry point for the meeting assistant."""

from pathlib import Path
from typing import Optional

import typer

from .audio_utils import process_audio
from .client import analyze_transcript
from .config import load_config, serialize_config, set_config_value
from .diarizer import assign_speakers, run_diarization
from .report import build_transcript_text, render_markdown_report
from .whisper_engine import transcribe_processed_audio


app = typer.Typer(help="Transcribe meeting audio and generate structured meeting reports.")
config_app = typer.Typer(help="Inspect or update configuration.")
app.add_typer(config_app, name="config")


def _resolve_overrides(
    config: dict,
    *,
    model_size: Optional[str],
    language: Optional[str],
    device: Optional[str],
    diarization_enabled: Optional[bool],
    template: Optional[str],
) -> dict:
    """Return a config copy with CLI overrides applied."""
    resolved = {
        "audio": dict(config.get("audio", {})),
        "whisper": dict(config.get("whisper", {})),
        "diarization": dict(config.get("diarization", {})),
        "llm": dict(config.get("llm", {})),
        "report": dict(config.get("report", {})),
    }

    if model_size is not None:
        resolved["whisper"]["model_size"] = model_size
    if language is not None:
        resolved["whisper"]["language"] = language
    if device is not None:
        resolved["whisper"]["device"] = device
    if diarization_enabled is not None:
        resolved["diarization"]["enabled"] = diarization_enabled
    if template is not None:
        resolved["report"]["default_template"] = template

    return resolved


@app.command()
def process(
    audio_file: str = typer.Argument(..., help="Path to the meeting audio or video file."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="OPENAI_API_KEY", help="OpenAI API key."),
    output_dir: Path = typer.Option(Path("./reports"), "--output-dir", help="Directory for generated reports."),
    template: Optional[str] = typer.Option(None, "--template", help="Report template name."),
    model_size: Optional[str] = typer.Option(None, "--model-size", help="Whisper model size override."),
    language: Optional[str] = typer.Option(None, "--language", help="Language code or 'auto'."),
    device: Optional[str] = typer.Option(None, "--device", help="Inference device: cpu or cuda."),
    diarization: Optional[bool] = typer.Option(None, "--diarization/--no-diarization", help="Enable diarization."),
    hf_token: Optional[str] = typer.Option(
        None,
        "--hf-token",
        envvar="HUGGINGFACE_TOKEN",
        help="Hugging Face token for pyannote.",
    ),
) -> None:
    """Process an audio file into a structured meeting report."""
    try:
        config = _resolve_overrides(
            load_config(),
            model_size=model_size,
            language=language,
            device=device,
            diarization_enabled=diarization,
            template=template,
        )

        llm_config = config.get("llm", {})
        whisper_config = config.get("whisper", {})
        diarization_config = config.get("diarization", {})
        report_config = config.get("report", {})
        audio_config = config.get("audio", {})

        if llm_config.get("provider") != "openai":
            raise RuntimeError("Only the OpenAI provider is implemented in this version.")
        if not api_key:
            raise RuntimeError("An OpenAI API key is required. Pass --api-key or set OPENAI_API_KEY.")

        typer.echo("Processing audio...")
        processed_audio = process_audio(
            audio_path=audio_file,
            chunk_duration_minutes=int(audio_config.get("chunk_duration_minutes", 10)),
            max_file_size_mb=int(audio_config.get("max_file_size_mb", 25)),
        )

        typer.echo("Transcribing...")
        transcription = transcribe_processed_audio(
            processed_audio=processed_audio,
            model_size=str(whisper_config.get("model_size", "base")),
            language=str(whisper_config.get("language", "auto")),
            device=str(whisper_config.get("device", "cpu")),
        )

        speaker_segments = transcription.segments
        if diarization_config.get("enabled", True):
            typer.echo("Running diarization...")
            turns = run_diarization(
                audio_path=str(processed_audio.processed_path),
                model_name=str(diarization_config.get("model", "pyannote/speaker-diarization-3.1")),
                hf_token=hf_token,
                device=str(whisper_config.get("device", "cpu")),
                min_speakers=int(diarization_config.get("min_speakers", 2)),
                max_speakers=int(diarization_config.get("max_speakers", 10)),
            )
            speaker_segments = assign_speakers(transcription.segments, turns)

        transcript_text = build_transcript_text(speaker_segments)

        typer.echo("Generating report...")
        report_payload = analyze_transcript(
            transcript_text=transcript_text,
            transcript_segments=speaker_segments,
            api_key=api_key,
            model=str(llm_config.get("model", "gpt-4o")),
            temperature=float(llm_config.get("temperature", 0.1)),
            max_tokens=int(llm_config.get("max_tokens", 4000)),
        )
        report_markdown = render_markdown_report(
            report_payload=report_payload,
            template=str(report_config.get("default_template", "default")),
            include_transcript=bool(report_config.get("include_transcript", True)),
            transcript_text=transcript_text,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{Path(audio_file).stem}_report.md"
        output_path.write_text(report_markdown, encoding="utf-8")

        typer.echo(f"Done! Report saved to {output_path}")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)
    except Exception as exc:
        typer.echo(f"Unexpected error: {exc}", err=True)
        raise typer.Exit(code=1)


@config_app.command("show")
def config_show() -> None:
    """Display the merged configuration."""
    try:
        typer.echo(serialize_config(load_config()))
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)


@config_app.command("set")
def config_set(key: str, value: str) -> None:
    """Set a configuration key using dot notation."""
    try:
        set_config_value(key, value)
        typer.echo(f"Updated {key}")
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)
