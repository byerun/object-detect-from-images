#!/usr/bin/env python3
"""CLI: run vision detection on images in a directory and write JSON results."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from models import (
    DetectionResults,
    ImageResult,
    RunMetadata,
    detection_results_to_dict,
)
from providers import get_provider, get_prompt_version
from providers.base import discover_images, get_image_taken_timestamp


def main():
    parser = argparse.ArgumentParser(
        description='Run AI vision detection on images in a directory and output JSON.'
    )
    parser.add_argument(
        'directory',
        type=Path,
        help='Directory containing images to analyze',
    )
    parser.add_argument(
        'prompt_file',
        type=Path,
        help='Path to a text file containing the detection prompt',
    )
    parser.add_argument(
        '--provider',
        '-p',
        choices=['openai', 'anthropic', 'gemini'],
        default='openai',
        help='AI provider to use (default: openai)',
    )
    parser.add_argument(
        '--model',
        '-m',
        type=str,
        default=None,
        help='Model name (overrides provider default)',
    )
    parser.add_argument(
        '--output',
        '-o',
        type=Path,
        default=None,
        help='Output JSON file path (default: stdout)',
    )
    args = parser.parse_args()

    if not args.directory.is_dir():
        print(f'Error: not a directory: {args.directory}', file=sys.stderr)
        sys.exit(1)

    if not args.prompt_file.is_file():
        print(f'Error: prompt file not found: {args.prompt_file}', file=sys.stderr)
        sys.exit(1)

    prompt = args.prompt_file.read_text().strip()

    try:
        detector = get_provider(args.provider, model=args.model)
    except ValueError as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)

    image_paths = discover_images(args.directory)
    if not image_paths:
        print(f'No images found in {args.directory}', file=sys.stderr)
        sys.exit(1)

    prompt_version = get_prompt_version()
    model_used = getattr(detector, 'model_name', None) or getattr(
        detector, 'model', None
    ) or _default_model(args.provider)
    if not isinstance(model_used, str):
        model_used = _default_model(args.provider)
    run_metadata = RunMetadata(
        provider=args.provider,
        model=model_used,
        prompt_version=prompt_version,
    )

    results: list[ImageResult] = []
    for path in image_paths:
        result = detector.detect(path, prompt)
        taken_at = get_image_taken_timestamp(path)
        if taken_at is not None:
            result = replace(result, taken_at=taken_at)
        results.append(result)

    detection_results = DetectionResults(
        run=run_metadata,
        prompt=prompt,
        images=results,
    )
    out = detection_results_to_dict(detection_results)

    if args.output:
        json_dir = args.output.resolve().parent
        for img in out['images']:
            file_path = img.get('file', '')
            if file_path:
                try:
                    abs_path = Path(file_path).resolve()
                    rel = abs_path.relative_to(json_dir)
                    img['file'] = str(rel)
                except (ValueError, TypeError):
                    pass
        args.output.write_text(json.dumps(out, indent=2))
        print(f'Scanned {len(image_paths)} image(s). Results written to {args.output}.')
    else:
        print(json.dumps(out, indent=2))


def _default_model(provider: str) -> str:
    if provider == 'openai':
        return 'gpt-4o-mini'
    if provider == 'anthropic':
        return 'claude-3-5-sonnet-20241022'
    if provider == 'gemini':
        return 'gemini-3.1-flash-lite-preview'
    return 'unknown'


if __name__ == '__main__':
    main()
