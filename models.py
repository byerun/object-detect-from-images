"""Data models for detection results and JSON serialization."""

from dataclasses import dataclass, field
from typing import Literal


CertaintyLevel = Literal['possible', 'probable', 'definite']


@dataclass
class DetectedObject:
    """A single detected object with confidence and optional certainty."""
    label: str
    confidence: float
    confidence_reason: str
    comment: str
    certainty: CertaintyLevel | None = None


@dataclass
class ImageResult:
    """Detection result for one image."""
    file: str
    objects: list[DetectedObject] = field(default_factory=list)
    error: str | None = None
    no_findings_comment: str | None = None
    image_quality_note: str | None = None
    taken_at: str | None = None


@dataclass
class RunMetadata:
    """Metadata about the detection run for reproducibility."""
    provider: str
    model: str
    prompt_version: str


@dataclass
class DetectionResults:
    """Full detection output: run metadata, prompt, and per-image results."""
    run: RunMetadata
    prompt: str
    images: list[ImageResult]


def certainty_from_confidence(confidence: float) -> CertaintyLevel:
    """Derive certainty level from numeric confidence (0 < c <= 1)."""
    if confidence < 0.7:
        return 'possible'
    if confidence < 0.9:
        return 'probable'
    return 'definite'


def parse_objects(raw_objects: list[dict]) -> list[DetectedObject]:
    """Parse raw API response objects into DetectedObject list; clamp confidence, derive certainty."""
    result = []
    valid_certainty = {'possible', 'probable', 'definite'}
    for o in raw_objects:
        if not isinstance(o, dict):
            continue
        label = o.get('label') or ''
        try:
            conf = float(o.get('confidence', 0))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        if conf <= 0:
            continue
        confidence_reason = o.get('confidence_reason') or ''
        comment = o.get('comment') or ''
        certainty = o.get('certainty')
        if certainty not in valid_certainty:
            certainty = certainty_from_confidence(conf)
        result.append(DetectedObject(
            label=label,
            confidence=conf,
            confidence_reason=confidence_reason,
            comment=comment,
            certainty=certainty,
        ))
    return result


def detected_object_to_dict(obj: DetectedObject) -> dict:
    """Serialize DetectedObject to JSON-schema shape."""
    d = {
        'label': obj.label,
        'confidence': obj.confidence,
        'confidence_reason': obj.confidence_reason,
        'comment': obj.comment,
    }
    if obj.certainty is not None:
        d['certainty'] = obj.certainty
    return d


def image_result_to_dict(result: ImageResult) -> dict:
    """Serialize ImageResult to JSON-schema shape."""
    d = {
        'file': result.file,
        'objects': [detected_object_to_dict(o) for o in result.objects],
        'error': result.error,
    }
    if result.no_findings_comment is not None:
        d['no_findings_comment'] = result.no_findings_comment
    if result.image_quality_note is not None:
        d['image_quality_note'] = result.image_quality_note
    if result.taken_at is not None:
        d['taken_at'] = result.taken_at
    return d


def detection_results_to_dict(results: DetectionResults) -> dict:
    """Serialize DetectionResults to full JSON output."""
    return {
        'run': {
            'provider': results.run.provider,
            'model': results.run.model,
            'prompt_version': results.run.prompt_version,
        },
        'prompt': results.prompt,
        'images': [image_result_to_dict(img) for img in results.images],
    }
