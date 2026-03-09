# Object detection from images

Run vision-capable AI on a directory of images with a custom detection prompt and get structured JSON results. Generate an AsciiDoc report from the JSON.

## Setup

```bash
pip install -r requirements.txt
```

Set the API key for your chosen provider:

- **OpenAI:** `export OPENAI_API_KEY=sk-...`
- **Anthropic:** `export ANTHROPIC_API_KEY=sk-ant-...`
- **Gemini:** `export GEMINI_API_KEY=...` or `export GOOGLE_API_KEY=...`

## Usage

### Run detection

```bash
python detect_objects.py <directory> <prompt_file> [--provider openai|anthropic|gemini] [--model MODEL] [--output results.json] [--system-prompt-file FILE]
```

The prompt file is a text file whose contents are used as the detection prompt (e.g. what to look for in the images). Optionally, use `--system-prompt-file` to supply a file whose contents override the default system prompt (the role/instructions given to the model); the model is still instructed to respond with JSON in the expected shape.

Example:

```bash
python detect_objects.py ./photos prompt.txt --provider openai --output results.json
```

With a custom system prompt:

```bash
python detect_objects.py ./photos prompt.txt --system-prompt-file my-system-prompt.txt --output results.json
```

### Generate AsciiDoc report

```bash
python create_report.py results.json [--output FILE] [--embed-images] [--image-width 50%] [--insert FILE] [--exclude-no-detections]
```

If `--output` is omitted, the report is written next to the input JSON: `report-all.adoc` when all files are included (default), or `report.adoc` when `--exclude-no-detections` is used (only files with at least one detected object).

Example:

```bash
python create_report.py results.json --output report.adoc --embed-images
```

Use `--exclude-no-detections` to omit from the report any images for which no objects were detected (output defaults to `report.adoc`). Use `--insert FILE` to include custom AsciiDoc (e.g. a disclaimer) after the certainty section:

```bash
python create_report.py results.json --output report.adoc --insert disclaimer.adoc
```

## Output schema

Detection output is JSON with:

- **run:** provider, model
- **prompt:** the detection prompt used
- **certainty_criteria:** thresholds used to derive certainty from confidence (`probable_min`, `definite_min`). Certainty is computed when generating reports: possible (confidence &lt; probable_min), probable (probable_min ≤ confidence &lt; definite_min), definite (confidence ≥ definite_min).
- **images:** per-image results with `file`, `objects` (label, confidence, confidence_reason, comment; certainty is not stored per object—it is derived from confidence and `certainty_criteria` when generating reports), optional `no_findings_comment`, `image_quality_note`, and `error` on failure

See `detection-results.schema.json` for the full JSON Schema.

## Project layout

- `detect_objects.py` – CLI to run detection and write JSON
- `create_report.py` – CLI to turn JSON into an AsciiDoc report
- `certainty.py` – compute certainty level from confidence and criteria (used by report and tests)
- `models.py` – data models and serialization
- `detection-results.schema.json` – JSON Schema for the output format
- `providers/` – OpenAI, Anthropic, and Gemini vision providers
