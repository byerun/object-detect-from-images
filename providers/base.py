"""Base provider interface and shared helpers for vision detection."""

import base64
import json
from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image

from models import ImageResult, parse_objects

# EXIF tag ids for date/time (prefer Original, fallback to DateTime)
EXIF_DATETIME_ORIGINAL = 36867  # when picture was taken
EXIF_DATETIME = 306  # when file was modified / fallback

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

# User-facing system prompt (role/instructions). Can be overridden via --system-prompt-file.
DEFAULT_SYSTEM_PROMPT = 'You are an image analysis assistant.'

# Technical instructions: model must return JSON only. Always appended to the system prompt.
JSON_INSTRUCTIONS = '''Analyze the image and respond with a JSON object only (no other text).

Required JSON shape:
{
  "objects": [
    {
      "label": "<what was identified>",
      "confidence": <number between 0 and 1, exclusive of 0>,
      "confidence_reason": "<brief reason for this confidence level>",
      "comment": "<comment about this finding>"
    }
  ],
  "no_findings_comment": "<if nothing matches, put a brief explanation here; otherwise omit or null>",
  "image_quality_note": "<if image quality limits interpretation (e.g. poor lighting, blur), note it here; otherwise omit or null>"
}

Rules:
- If you find one or more matching items, fill "objects" with each item; use confidence in (0, 1].
- If you find nothing matching the user request, set "objects" to [] and optionally set "no_findings_comment" to a brief reason.
- Respond with only the JSON object, no code fence or extra text.'''

_system_prompt_override = None


def set_system_prompt_override(text: str | None):
    """Set optional system prompt content (e.g. from a file). Pass None to use default."""
    global _system_prompt_override
    _system_prompt_override = text


def get_system_prompt() -> str:
    """Return the full system prompt: user-facing part plus JSON instructions."""
    prompt = (_system_prompt_override or DEFAULT_SYSTEM_PROMPT).strip()
    return f'{prompt}\n\n{JSON_INSTRUCTIONS}'


def image_to_base64(path: Path) -> tuple[bytes, str]:
    """Read image file and return (raw_bytes, media_type). media_type is e.g. image/jpeg."""
    data = path.read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f'Image too large: {path} ({len(data)} bytes, max {MAX_IMAGE_BYTES})')
    ext = path.suffix.lower()
    media_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
    }
    media_type = media_types.get(ext, 'application/octet-stream')
    return data, media_type


def get_image_taken_timestamp(path: Path) -> str | None:
    """Read EXIF date/time from image (DateTimeOriginal or DateTime); return ISO-8601 or None."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif is None:
                return None
            raw = exif.get(EXIF_DATETIME_ORIGINAL) or exif.get(EXIF_DATETIME)
            if not raw:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode('ascii', errors='replace').strip('\x00')
            if not isinstance(raw, str) or len(raw) < 10:
                return None
            # EXIF format is "YYYY:MM:DD HH:MM:SS"; normalize to ISO 8601
            normalized = raw.replace(':', '-', 2)
            if len(normalized) >= 19 and normalized[10] == ' ':
                normalized = normalized[:10] + 'T' + normalized[11:19]
            return normalized
    except Exception:
        return None


def discover_images(directory: Path) -> list[Path]:
    """Return list of image paths in directory (case-insensitive extension)."""
    if not directory.is_dir():
        return []
    paths = []
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(p)
    return sorted(paths)


def parse_detection_response(text: str, image_path: str) -> ImageResult:
    """
    Parse model response text into ImageResult.
    On parse failure or invalid JSON, returns ImageResult with error set and empty objects.
    """
    text = text.strip()
    if text.startswith('```'):
        lines = text.split('\n')
        if lines[0].startswith('```'):
            lines = lines[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        text = '\n'.join(lines)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return ImageResult(file=image_path, error=f'JSON parse error: {e}', objects=[])
    if not isinstance(data, dict):
        return ImageResult(file=image_path, error='Response is not a JSON object', objects=[])
    raw_objects = data.get('objects')
    if not isinstance(raw_objects, list):
        raw_objects = []
    objects = parse_objects(raw_objects)
    no_findings = data.get('no_findings_comment')
    if no_findings is not None and not isinstance(no_findings, str):
        no_findings = None
    quality_note = data.get('image_quality_note')
    if quality_note is not None and not isinstance(quality_note, str):
        quality_note = None
    return ImageResult(
        file=image_path,
        objects=objects,
        error=None,
        no_findings_comment=no_findings,
        image_quality_note=quality_note,
    )


class VisionDetector(ABC):
    """Abstract base for vision-capable AI providers."""

    @abstractmethod
    def detect(self, image_path: Path, prompt: str) -> ImageResult:
        """Run detection on one image; return ImageResult (with error set on failure)."""
        pass
