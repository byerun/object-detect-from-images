"""Compute certainty level from confidence using criteria (e.g. from detection JSON)."""

# Single source of truth for default thresholds (change here to affect all consumers).
DEFAULT_PROBABLE_MIN = 0.7
DEFAULT_DEFINITE_MIN = 0.9


def certainty_from_confidence(confidence: float, criteria: dict) -> str:
    """Derive certainty level from numeric confidence and criteria thresholds.

    criteria may have 'probable_min' and 'definite_min' (defaults from this module).
    Returns 'possible', 'probable', or 'definite'.
    """
    probable_min = criteria.get('probable_min', DEFAULT_PROBABLE_MIN)
    definite_min = criteria.get('definite_min', DEFAULT_DEFINITE_MIN)
    if confidence < probable_min:
        return 'possible'
    if confidence < definite_min:
        return 'probable'
    return 'definite'
