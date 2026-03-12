"""Google Gemini vision provider."""

import os
import sys
import time
from pathlib import Path

from google.genai import Client, types

from models import ImageResult
from providers.base import (
    VisionDetector,
    get_system_prompt,
    image_to_base64,
    parse_detection_response,
)

DEFAULT_MODEL = 'gemini-3.1-flash-lite-preview'


class GeminiProvider(VisionDetector):
    """Detection using Google Gemini with vision."""

    def __init__(self, model: str | None = None, **kwargs):
        api_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        if not api_key:
            raise ValueError(
                'GEMINI_API_KEY or GOOGLE_API_KEY environment variable is not set'
            )
        self.client = Client(api_key=api_key)
        self.model_name = model or DEFAULT_MODEL

    def detect(self, image_path: Path, prompt: str) -> ImageResult:
        try:
            data, media_type = image_to_base64(image_path)
        except Exception as e:
            print(str(e), file=sys.stderr)
            return ImageResult(file=str(image_path), error=str(e), objects=[])
        system = get_system_prompt()
        full_prompt = f'{system}\n\nUser request: {prompt}'
        contents = types.Content(
            role='user',
            parts=[
                types.Part.from_bytes(data=data, mime_type=media_type),
                types.Part.from_text(text=full_prompt),
            ],
        )
        harm_categories = [
            types.HarmCategory.HARM_CATEGORY_CIVIC_INTEGRITY,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        ]
        safety_settings = [
            types.SafetySetting(category=cat, threshold=types.HarmBlockThreshold.BLOCK_NONE)
            for cat in harm_categories
        ]
        config = types.GenerateContentConfig(
            temperature=1.0,
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            safety_settings=safety_settings,
            thinking_config=types.ThinkingConfig(thinking_level='high'),
        )
        while True:
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
                break
            except Exception as e:
                err_str = str(e)
                if '503' in err_str and 'UNAVAILABLE' in err_str:
                    print(
                        f'503 UNAVAILABLE, retrying in 15s: {image_path.name}',
                        file=sys.stderr,
                    )
                    time.sleep(15)
                    continue
                print(err_str, file=sys.stderr)
                return ImageResult(file=str(image_path), error=str(e), objects=[])
        if not response or not response.text:
            print('Empty response', file=sys.stderr)
            return ImageResult(file=str(image_path), error='Empty response', objects=[])
        return parse_detection_response(response.text, str(image_path))
