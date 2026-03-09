"""Data models for detection results and JSON serialization."""

from dataclasses import dataclass, field

from certainty import DEFAULT_DEFINITE_MIN, DEFAULT_PROBABLE_MIN


@dataclass
class CertaintyCriteria:
    """Thresholds for deriving certainty from confidence (possible/probable/definite)."""
    probable_min: float = DEFAULT_PROBABLE_MIN
    definite_min: float = DEFAULT_DEFINITE_MIN


@dataclass
class DetectedObject:
    """A single detected object with confidence."""
    label: str
    confidence: float
    confidence_reason: str
    comment: str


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
    timestamp: str | None = None
    duration_seconds: float | None = None


@dataclass
class DetectionResults:
    """Full detection output: run metadata, prompt, certainty criteria, and per-image results."""
    run: RunMetadata
    prompt: str
    certainty_criteria: CertaintyCriteria
    images: list[ImageResult]


def parse_objects(raw_objects: list[dict]) -> list[DetectedObject]:
    """Parse raw API response objects into DetectedObject list; clamp confidence."""
    result = []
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
        result.append(DetectedObject(
            label=label,
            confidence=conf,
            confidence_reason=confidence_reason,
            comment=comment,
        ))
    return result


def detected_object_to_dict(obj: DetectedObject) -> dict:
    """Serialize DetectedObject to JSON-schema shape."""
    return {
        'label': obj.label,
        'confidence': obj.confidence,
        'confidence_reason': obj.confidence_reason,
        'comment': obj.comment,
    }


def image_result_to_dict(result: ImageResult) -> dict:
    """Serialize ImageResult to JSON-schema shape."""
    d = {
        'file': result.file,
        'objects': [detected_object_to_dict(o) for o in result.objects],
        'error': result.error,
        'taken_at': result.taken_at,
    }
    if result.no_findings_comment is not None:
        d['no_findings_comment'] = result.no_findings_comment
    if result.image_quality_note is not None:
        d['image_quality_note'] = result.image_quality_note
    return d


def detection_results_to_dict(results: DetectionResults) -> dict:
    """Serialize DetectionResults to full JSON output."""
    c = results.certainty_criteria
    run_dict = {
        'provider': results.run.provider,
        'model': results.run.model,
    }
    if results.run.timestamp is not None:
        run_dict['timestamp'] = results.run.timestamp
    if results.run.duration_seconds is not None:
        run_dict['duration_seconds'] = results.run.duration_seconds
    return {
        'run': run_dict,
        'prompt': results.prompt,
        'certainty_criteria': {
            'probable_min': c.probable_min,
            'definite_min': c.definite_min,
        },
        'images': [image_result_to_dict(img) for img in results.images],
    }
