"""Test Gemini detection on test/alphanumeric-1/ and assert all objects have certainty definite."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from certainty import certainty_from_confidence


def test_alphanumeric_1_gemini_all_certainty_definite(tmp_path):
    """Run detection with Gemini on test/alphanumeric-1/; verify every object has certainty definite."""
    if not os.environ.get('GEMINI_API_KEY') and not os.environ.get('GOOGLE_API_KEY'):
        pytest.fail('GEMINI_API_KEY or GOOGLE_API_KEY required')

    project_root = Path(__file__).resolve().parent.parent
    image_dir = project_root / 'test' / 'alphanumeric-1'
    output_file = tmp_path / 'results.json'

    prompt_file = image_dir / 'prompt.txt'
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'detect_objects',
            str(image_dir),
            str(prompt_file),
            '--provider',
            'gemini',
            '-o',
            str(output_file),
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, (
        f'detect_objects failed: stderr={result.stderr!r} stdout={result.stdout!r}'
    )
    data = json.loads(output_file.read_text())
    assert 'certainty_criteria' in data, 'Output JSON must contain certainty_criteria'
    criteria = data['certainty_criteria']
    for image in data['images']:
        for obj in image['objects']:
            assert 'certainty' not in obj, (
                f'Objects must not have certainty field; got {obj!r} in image {image["file"]}'
            )
            computed = certainty_from_confidence(obj['confidence'], criteria)
            assert computed == 'definite', (
                f'Expected certainty "definite" for object {obj!r} in image {image["file"]}'
            )
