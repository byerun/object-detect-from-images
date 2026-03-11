#!/usr/bin/env python3
"""CLI: read detection JSON and write an AsciiDoc report."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from certainty import (
    DEFAULT_DEFINITE_MIN,
    DEFAULT_PROBABLE_MIN,
    certainty_from_confidence,
)


def main():
    parser = argparse.ArgumentParser(
        description='Generate an AsciiDoc report from detection results JSON.'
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
        help='Output AsciiDoc file (default: report-all.adoc or report.adoc next to input when --exclude-no-detections)',
    )
    parser.add_argument(
        '--embed-images',
        action='store_true',
        help='Embed image links in report (relative path from JSON file)',
    )
    parser.add_argument(
        '--image-width',
        type=str,
        default='50%',
        help='Image scaled width for embedded images (e.g. 50%%, 400); default 50%%',
    )
    parser.add_argument(
        '--insert',
        type=Path,
        default=None,
        metavar='FILE',
        help='Path to AsciiDoc file to insert after the certainty section (e.g. disclaimer)',
    )
    parser.add_argument(
        '--exclude-no-detections',
        action='store_true',
        help='Exclude from the report any files for which no objects were detected',
    )
    args = parser.parse_args()

    # Default output filename depends on include/exclude mode
    if args.output is None:
        args.output = args.input_json.parent / (
            'report.adoc' if args.exclude_no_detections else 'report-all.adoc'
        )

    if not args.input_json.is_file():
        print(f'Error: file not found: {args.input_json}', file=sys.stderr)
        sys.exit(1)

    if args.insert is not None and not args.insert.is_file():
        print(f'Error: insert file not found: {args.insert}', file=sys.stderr)
        sys.exit(1)

    try:
        data = json.loads(args.input_json.read_text())
    except json.JSONDecodeError as e:
        print(f'Error: invalid JSON: {e}', file=sys.stderr)
        sys.exit(1)

    lines = []

    run = data.get('run', {})
    if run:
        lines.append('= AI Detection Report')
        lines.append('')
        lines.append(f"*LLM model used:* Provider: {run.get('provider', '—')}, Model: {run.get('model', '—')}")
        lines.append('')
        if run.get('timestamp'):
            lines.append(f"*Detection run:* {_format_timestamp(run.get('timestamp'))}")
            lines.append('')
        if run.get('duration_seconds') is not None:
            lines.append(f"*Duration:* {run.get('duration_seconds')} s")
            lines.append('')
        lines.append('')

    prompt = data.get('prompt', '')
    if prompt:
        lines.append(f'*Prompt:* {prompt}')
        lines.append('')

    criteria = data.get('certainty_criteria') or {}
    probable_min = criteria.get('probable_min', DEFAULT_PROBABLE_MIN)
    definite_min = criteria.get('definite_min', DEFAULT_DEFINITE_MIN)
    lines.append('*Certainty:* Derived from the confidence score using these thresholds: ')
    lines.append(f'possible (confidence < {probable_min}), ')
    lines.append(f'probable ({probable_min} ≤ confidence < {definite_min}), ')
    lines.append(f'definite (confidence ≥ {definite_min}).')
    lines.append('')

    if args.insert is not None:
        insert_content = args.insert.read_text().rstrip('\n')
        if insert_content:
            lines.append(insert_content)
            lines.append('')

    lines.append('---')
    lines.append('')

    images = data.get('images', [])
    with_objects = [img for img in images if img.get('objects')]
    without_objects = [img for img in images if not img.get('objects')]
    with_objects.sort(
        key=lambda img: -sum(
            obj.get('confidence', 0) for obj in img.get('objects', [])
            if isinstance(obj.get('confidence'), (int, float))
        )
    )
    without_objects.sort(
        key=lambda img: (img.get('taken_at') is None or img.get('taken_at') == '', img.get('taken_at') or '')
    )
    if args.exclude_no_detections:
        images = with_objects
    else:
        images = with_objects + without_objects

    for i, img in enumerate(images):
        lines.append('<<<')
        lines.append('')
        file_path = img.get('file', '')
        lines.append(f'== {Path(file_path).stem or file_path}')
        lines.append('')

        taken_at = img.get('taken_at')
        lines.append(f'*Taken:* {_format_timestamp(taken_at)}')
        lines.append('')

        if args.embed_images and file_path and args.output:
            json_dir = args.input_json.resolve().parent
            report_dir = args.output.resolve().parent
            try:
                image_abs = (json_dir / file_path).resolve()
                embed_path = image_abs.relative_to(report_dir)
                lines.append(_image_macro(str(embed_path), Path(file_path).name, args.image_width))
            except (ValueError, TypeError):
                lines.append(_image_macro(file_path, Path(file_path).name, args.image_width))
            lines.append('')
        elif args.embed_images and file_path:
            lines.append(_image_macro(file_path, Path(file_path).name, args.image_width))
            lines.append('')

        image_quality_note = img.get('image_quality_note')
        if image_quality_note:
            lines.append(f'_Note: {image_quality_note}_')
            lines.append('')

        error = img.get('error')
        if error:
            lines.append(f'*Error:* {error}')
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

        for obj in objects:
            label = obj.get('label', '')
            lines.append(f'=== Finding {label}')
            lines.append('')
            conf = obj.get('confidence', 0)
            conf_str = f'{conf:.2f}' if isinstance(conf, (int, float)) else str(conf)
            if criteria:
                certainty_val = certainty_from_confidence(
                    conf if isinstance(conf, (int, float)) else 0.0, criteria
                )
            else:
                certainty_val = obj.get('certainty')
                if certainty_val is None and isinstance(conf, (int, float)):
                    certainty_val = certainty_from_confidence(conf, {})
            certainty = _cell(certainty_val if certainty_val is not None else '—')
            lines.append('|===')
            lines.append('|Confidence |Certainty')
            lines.append(f'|{conf_str} |{certainty}')
            lines.append('|===')
            lines.append('')
            reason = obj.get('confidence_reason', '')
            if reason:
                lines.append(f'*Reason for confidence:* {reason}')
                lines.append('')
            comment = obj.get('comment', '')
            if comment:
                lines.append(f'*Comment:* {comment}')
                lines.append('')
            lines.append('')

    report = '\n'.join(lines)

    if args.output:
        args.output.write_text(report)
        print(f'Report written to {args.output}.')
    else:
        print(report)


def _format_timestamp(ts: str | None) -> str:
    """Format ISO-style timestamp as human-readable (e.g. 2025-12-12 01:10 PM), or return — if missing/invalid."""
    if not ts or not str(ts).strip():
        return '—'
    try:
        s = str(ts).strip().replace('Z', '+00:00')
        dt = datetime.fromisoformat(s)
        return dt.strftime('%Y-%m-%d %I:%M %p')
    except (ValueError, TypeError):
        return str(ts)


def _image_macro(path: str, alt: str, width: str) -> str:
    """Build AsciiDoc image macro with optional scaling (path may contain spaces/parens)."""
    if width.endswith('%'):
        opts = f'alt="{alt}", scaledwidth={width}'
    else:
        opts = f'alt="{alt}", width={width}'
    return f'image::{path}[{opts}]'


def _cell(s: str) -> str:
    """Escape pipe and newline for AsciiDoc table cell."""
    if s is None:
        return '—'
    s = str(s).replace('|', '\\|').replace('\n', ' ')
    return s


if __name__ == '__main__':
    main()
