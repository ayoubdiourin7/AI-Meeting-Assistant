"""Configuration loading and persistence."""

from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "default.yaml"
USER_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    if not path.exists():
        return {}

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read configuration files.") from exc

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")
    return data


def _dump_yaml(data: dict[str, Any]) -> str:
    """Serialize a dictionary to YAML."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to write configuration files.") from exc

    return yaml.safe_dump(data, sort_keys=False, allow_unicode=False)


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge two dictionaries."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config() -> dict[str, Any]:
    """Load merged default and user config."""
    default_config = _load_yaml(DEFAULT_CONFIG_PATH)
    user_config = _load_yaml(USER_CONFIG_PATH)
    return _merge_dicts(default_config, user_config)


def serialize_config(config: dict[str, Any]) -> str:
    """Serialize a config dict to YAML text."""
    return _dump_yaml(config).rstrip()


def set_config_value(key: str, raw_value: str) -> None:
    """Update a dot-notated key in the user config file."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to write configuration files.") from exc

    user_config = _load_yaml(USER_CONFIG_PATH)
    parsed_value = yaml.safe_load(raw_value)

    target: dict[str, Any] = user_config
    parts = key.split(".")
    if not all(parts):
        raise ValueError("Configuration key must use non-empty dot-separated parts.")

    for part in parts[:-1]:
        next_value = target.get(part)
        if next_value is None:
            next_value = {}
            target[part] = next_value
        if not isinstance(next_value, dict):
            raise ValueError(f"Cannot set nested key below non-mapping value: {part}")
        target = next_value

    target[parts[-1]] = parsed_value
    USER_CONFIG_PATH.write_text(_dump_yaml(user_config), encoding="utf-8")
