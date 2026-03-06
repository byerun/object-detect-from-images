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
python detect_objects.py <directory> <prompt_file> [--provider openai|anthropic|gemini] [--model MODEL] [--output results.json]
```

The prompt file is a text file whose contents are used as the detection prompt (e.g. what to look for in the images).

Example:

```bash
python detect_objects.py ./photos prompt.txt --provider openai --output results.json
```

### Generate AsciiDoc report

```bash
python create_report.py results.json [--output report.adoc] [--embed-images] [--image-width 50%]
```

Example:

```bash
python create_report.py results.json --output report.adoc --embed-images
```

## Output schema

Detection output is JSON with:

- **run:** provider, model, prompt_version (for reproducibility)
- **prompt:** the detection prompt used
- **images:** per-image results with `file`, `objects` (label, confidence, confidence_reason, comment, certainty), optional `no_findings_comment`, `image_quality_note`, and `error` on failure

See `detection-results.schema.json` for the full JSON Schema.

## Project layout

- `detect_objects.py` – CLI to run detection and write JSON
- `create_report.py` – CLI to turn JSON into an AsciiDoc report
- `models.py` – data models and serialization
- `detection-results.schema.json` – JSON Schema for the output format
- `providers/` – OpenAI, Anthropic, and Gemini vision providers
