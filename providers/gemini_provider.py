"""Google Gemini vision provider."""

import base64
import os
from pathlib import Path

import google.generativeai as genai

from providers.base import (
    VisionDetector,
    get_system_prompt,
    image_to_base64,
    parse_detection_response,
)

DEFAULT_MODEL = 'gemini-1.5-flash'


class GeminiProvider(VisionDetector):
    """Detection using Google Gemini with vision."""

    def __init__(self, model: str | None = None, **kwargs):
        api_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError(
                'GEMINI_API_KEY or GOOGLE_API_KEY environment variable is not set'
            )
        genai.configure(api_key=api_key)
        self.model_name = model or DEFAULT_MODEL
        self.model = genai.GenerativeModel(self.model_name)

    def detect(self, image_path: Path, prompt: str) -> 'ImageResult':
        from models import ImageResult
        try:
            data, media_type = image_to_base64(image_path)
        except Exception as e:
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        b64 = base64.b64encode(data).decode('ascii')
        system = get_system_prompt()
        full_prompt = f'{system}\n\nUser request: {prompt}'
        try:
            response = self.model.generate_content(
                [
                    {'inline_data': {'mime_type': media_type, 'data': b64}},
                    full_prompt,
                ],
            )
        except Exception as e:
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        if not response or not response.text:
            return ImageResult(file=str(image_path), error='Empty response', objects=[])
        return parse_detection_response(response.text, str(image_path))
