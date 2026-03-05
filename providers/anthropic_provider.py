"""Anthropic vision provider (Claude)."""

import base64
import os
from pathlib import Path

from anthropic import Anthropic

from providers.base import (
    VisionDetector,
    get_system_prompt,
    image_to_base64,
    parse_detection_response,
)

DEFAULT_MODEL = 'claude-3-5-sonnet-20241022'


class AnthropicProvider(VisionDetector):
    """Detection using Anthropic Messages API with vision."""

    def __init__(self, model: str | None = None, **kwargs):
        api_key = os.environ.get('ANTHROPIC_API_KEY')
        if not api_key:
            raise ValueError('ANTHROPIC_API_KEY environment variable is not set')
        self.client = Anthropic(api_key=api_key)
        self.model = model or DEFAULT_MODEL

    def detect(self, image_path: Path, prompt: str) -> 'ImageResult':
        from models import ImageResult
        try:
            data, media_type = image_to_base64(image_path)
        except Exception as e:
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        b64 = base64.b64encode(data).decode('ascii')
        user_content = [
            {
                'type': 'image',
                'source': {
                    'type': 'base64',
                    'media_type': media_type,
                    'data': b64,
                },
            },
            {'type': 'text', 'text': f'User request: {prompt}'},
        ]
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=get_system_prompt(),
                messages=[{'role': 'user', 'content': user_content}],
            )
        except Exception as e:
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        text = ''
        if response.content:
            for block in response.content:
                if hasattr(block, 'text') and block.text:
                    text += block.text
        return parse_detection_response(text, str(image_path))
