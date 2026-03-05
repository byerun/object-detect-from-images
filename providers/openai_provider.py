"""OpenAI vision provider (GPT-4o / GPT-4o-mini)."""

import base64
import os
from pathlib import Path

from openai import OpenAI

from providers.base import (
    VisionDetector,
    get_system_prompt,
    image_to_base64,
    parse_detection_response,
)

DEFAULT_MODEL = 'gpt-4o-mini'


class OpenAIProvider(VisionDetector):
    """Detection using OpenAI Chat Completions with vision."""

    def __init__(self, model: str | None = None, **kwargs):
        api_key = os.environ.get('OPENAI_API_KEY')
        if not api_key:
            raise ValueError('OPENAI_API_KEY environment variable is not set')
        self.client = OpenAI(api_key=api_key)
        self.model = model or DEFAULT_MODEL

    def detect(self, image_path: Path, prompt: str) -> 'ImageResult':
        from models import ImageResult
        try:
            data, media_type = image_to_base64(image_path)
        except Exception as e:
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        b64 = base64.b64encode(data).decode('ascii')
        data_url = f'data:{media_type};base64,{b64}'
        system = get_system_prompt()
        user_content = [
            {'type': 'image_url', 'image_url': {'url': data_url}},
            {'type': 'text', 'text': f'User request: {prompt}'},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': user_content},
                ],
                max_tokens=2048,
            )
        except Exception as e:
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        if not response.choices:
            return ImageResult(file=str(image_path), error='Empty response', objects=[])
        text = response.choices[0].message.content or ''
        return parse_detection_response(text, str(image_path))
