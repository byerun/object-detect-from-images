"""Load configuration; default AI models come from config file or built-in defaults."""

import json
from pathlib import Path

# Built-in defaults (used when no config file or key is missing)
DEFAULT_MODELS = {
    'openai': 'gpt-4o-mini',
    'anthropic': 'claude-3-5-sonnet-20241022',
    'gemini': 'gemini-3.1-flash-lite-preview',
}


def _config_path() -> Path | None:
    """Path to config.json: env OBJECT_DETECT_CONFIG, then cwd, then script dir."""
    import os
    env_path = os.environ.get('OBJECT_DETECT_CONFIG')
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        return None
    cwd = Path.cwd() / 'config.json'
    if cwd.is_file():
        return cwd
    script_dir = Path(__file__).resolve().parent / 'config.json'
    if script_dir.is_file():
        return script_dir
    return None


def _load_config() -> dict:
    """Load config from file or return empty dict."""
    path = _config_path()
    if path is None:
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def get_default_model(provider: str) -> str:
    """Return the default model id for the given provider."""
    provider = provider.lower()
    config = _load_config()
    models = config.get('default_models') or {}
    return models.get(provider) or DEFAULT_MODELS.get(provider, 'unknown')
