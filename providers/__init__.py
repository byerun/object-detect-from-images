"""Vision detection providers: OpenAI, Anthropic, Gemini."""

from providers.base import VisionDetector
from providers.openai_provider import OpenAIProvider
from providers.anthropic_provider import AnthropicProvider
from providers.gemini_provider import GeminiProvider

from config import get_default_model

_PROVIDERS = {
    'openai': OpenAIProvider,
    'anthropic': AnthropicProvider,
    'gemini': GeminiProvider,
}


def get_provider(name: str, model: str | None = None, **kwargs) -> VisionDetector:
    """Return a detector instance for the given provider name."""
    name = name.lower()
    if name not in _PROVIDERS:
        raise ValueError(f'Unknown provider: {name}. Choose from: {list(_PROVIDERS.keys())}')
    if model is None:
        model = get_default_model(name)
    return _PROVIDERS[name](model=model, **kwargs)


def list_providers():
    """Return list of registered provider names."""
    return list(_PROVIDERS.keys())
