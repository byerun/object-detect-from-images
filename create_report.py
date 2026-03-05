#!/usr/bin/env python3
"""CLI: read detection JSON and write a Markdown report."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description='Generate a Markdown report from detection results JSON.'
    )
    parser.add_argument(
        'input_json',
        type=Path,
        help='Path to the detection results JSON file',
    )
    parser.add_argument(
        '--output',
        '-o',
        type=Path,
        default=None,
        help='Output Markdown file (default: stdout)',
    )
    parser.add_argument(
        '--embed-images',
        action='store_true',
        help='Embed image links in report (relative path from JSON file)',
    )
    args = parser.parse_args()

    if not args.input_json.is_file():
        print(f'Error: file not found: {args.input_json}', file=sys.stderr)
        sys.exit(1)

    try:
        data = json.loads(args.input_json.read_text())
    except json.JSONDecodeError as e:
        print(f'Error: invalid JSON: {e}', file=sys.stderr)
        sys.exit(1)

    lines = []

    run = data.get('run', {})
    if run:
        lines.append('# Detection Report')
        lines.append('')
        lines.append('**Run metadata**')
        lines.append(f"- Provider: {run.get('provider', '—')}")
        lines.append(f"- Model: {run.get('model', '—')}")
        lines.append(f"- Prompt version: {run.get('prompt_version', '—')}")
        lines.append('')

    prompt = data.get('prompt', '')
    if prompt:
        lines.append(f'**Prompt:** {prompt}')
        lines.append('')
        lines.append('---')
        lines.append('')

    images = data.get('images', [])
    for img in images:
        file_path = img.get('file', '')
        lines.append(f'## {Path(file_path).name or file_path}')
        lines.append('')

        if args.embed_images and file_path:
            lines.append(f'![{Path(file_path).name}]({file_path})')
            lines.append('')

        image_quality_note = img.get('image_quality_note')
        if image_quality_note:
            lines.append(f'*Note: {image_quality_note}*')
            lines.append('')

        error = img.get('error')
        if error:
            lines.append(f'**Error:** {error}')
            lines.append('')
            continue

        no_findings = img.get('no_findings_comment')
        objects = img.get('objects', [])

        if not objects:
            if no_findings:
                lines.append(f'No findings. {no_findings}')
            else:
                lines.append('No objects detected.')
            lines.append('')
            continue

        lines.append('| Object | Confidence | Reason for confidence | Certainty | Comment |')
        lines.append('|--------|------------|------------------------|-----------|---------|')
        for obj in objects:
            label = _cell(obj.get('label', ''))
            conf = obj.get('confidence', 0)
            conf_str = f'{conf:.2f}' if isinstance(conf, (int, float)) else str(conf)
            reason = _cell(obj.get('confidence_reason', ''))
            certainty = _cell(obj.get('certainty', '-'))
            comment = _cell(obj.get('comment', ''))
            lines.append(f'| {label} | {conf_str} | {reason} | {certainty} | {comment} |')
        lines.append('')

    report = '\n'.join(lines)

    if args.output:
        args.output.write_text(report)
        print(f'Report written to {args.output}.')
    else:
        print(report)


def _cell(s: str) -> str:
    """Escape pipe and newline for Markdown table cell."""
    if s is None:
        return '-'
    s = str(s).replace('|', '\\|').replace('\n', ' ')
    return s


if __name__ == '__main__':
    main()
