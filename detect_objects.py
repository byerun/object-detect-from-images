#!/usr/bin/env python3
"""CLI: run vision detection on images in a directory and write JSON results."""

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import time

from config import get_default_model
from models import (
    CertaintyCriteria,
    DetectionResults,
    ImageResult,
    RunMetadata,
    detection_results_to_dict,
)
from providers import get_provider
from providers.base import (
    discover_images,
    get_image_taken_timestamp,
    set_system_prompt_override,
)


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
    parser.add_argument(
        '--system-prompt-file',
        type=Path,
        default=None,
        metavar='FILE',
        help='Path to a file containing the system prompt (overrides default role/instructions)',
    )
    args = parser.parse_args()

    if args.system_prompt_file is not None:
        if not args.system_prompt_file.is_file():
            print(
                f'Error: system prompt file not found: {args.system_prompt_file}',
                file=sys.stderr,
            )
            sys.exit(1)
        set_system_prompt_override(args.system_prompt_file.read_text())
    else:
        set_system_prompt_override(None)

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

    model_used = getattr(detector, 'model_name', None) or getattr(
        detector, 'model', None
    )
    if not isinstance(model_used, str):
        model_used = get_default_model(args.provider)

    start_time = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    results: list[ImageResult] = []
    for path in image_paths:
        result = detector.detect(path, prompt)
        taken_at = get_image_taken_timestamp(path)
        if taken_at is not None:
            result = replace(result, taken_at=taken_at)
        results.append(result)
        count = len(result.objects or [])
        print(f'{path.name}: {count} object(s) detected')

    duration_seconds = time.perf_counter() - start_time
    run_metadata = RunMetadata(
        provider=args.provider,
        model=model_used,
        timestamp=started_at,
        duration_seconds=round(duration_seconds, 2),
    )

    detection_results = DetectionResults(
        run=run_metadata,
        prompt=prompt,
        certainty_criteria=CertaintyCriteria(),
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
        print(f'Results written to {args.output}.')


if __name__ == '__main__':
    main()
