# Exploratory recognition: pipeline, evidence and limits

Everything this pipeline produces is **MACHINE-GENERATED / PROVISIONAL / UNVERIFIED**. It is a
draft for a person to correct, not a Tamil-Brahmi reading. No verified labels exist in the research
records today (`python -m src.exploratory status` prints the label status), so **no recognition
accuracy can be stated**. Agreement between two passes, two prompts or two processed views of the same
photograph shows consistency, not correctness.

## Stages

| Stage | Module | What it does | What it records |
|---|---|---|---|
| Stroke polarity | `src/exploratory/imaging.py` `stroke_polarity` | Compares top-hat (light strokes) and black-hat (dark strokes) responses, counting only elongated, stroke-like marks. Gives `light`, `dark` or `uncertain` (ratio below 1.5). | Both scores and the choice. Heuristic, unvalidated. |
| Region candidates | `src/exploratory/regions.py` `candidates` | Classical proposals in both polarities when uncertain. Each is tightened to stroke components, with marks along long edges (sherd outline, cracks, display borders) and outside the object mask excluded, then ranked and de-duplicated. | Per candidate: stroke-like marks, orientation spread, stroke-width variation, edge-aligned fraction, blob fraction, outside-object fraction and a heuristic quality value (not a probability). |
| Processed views | `imaging.assess_variants` | 13 processing chains (grayscale, CLAHE, AHE, gamma, local contrast, illumination flattening, Gaussian, bilateral, sharpen, morphological strokes, Otsu, adaptive, adaptive + closing), ranked without labels against their own consensus stroke mask: separation, fine-stroke retention, spurious marks, clipping. Binary views are scored but never the default model input, because they discard faint strokes. | Every chain's parameters and measurements; the kept views at full size; whether the choice was close (`uncertain_choice`). |
| Sign proposals | `src/workbench/segmentation.py` `refine_signs` | Several joining scales, texture specks filtered, stacked marks merged (vowel signs, dots), over-wide boxes split at ink-column minima, reading order proposed. | Every scale's boxes, a penalty per scale, the scale chosen, and the operations behind each box. |
| Model input | `imaging.for_model` | Sizes each image to the model's tier (high-resolution: 2,576 px / 4,784 visual tokens; standard: 1,568 / 1,568) with Anthropic's published resize rule. Each image block sets `"oversized_image": "error"`, so the API rejects rather than silently resizes. | Sent size, source size, scale, tier, tokens, bytes, format. |
| Recognition | `src/exploratory/recognise.py` `recognise` | Pass 1 sees the region and the chosen processed view together and reads the signs in context. Pass 2 sees each sign crop alone, on numbered sheets. Every answer is validated against its JSON schema. Disagreements become alternatives, and boxes with no stroke pixels become unreadable. | Raw answers, model requested and served, request id, stop reason, tokens, cost estimate, prompt version, OpenCV-box agreement, problems found. |
| Prompt comparison | `recognise.compare_prompts` | Variants: `contextual`, `describe_first`, `sign_by_sign`, `multi_hypothesis`, `uncertainty_first`. Reports sign counts, unreadable counts, crop-alone agreement and pairwise sequence agreement. The most complete-looking reading is **not** preferred. | Per-variant results. |
| Evaluation | `src/exploratory/evaluation.py` `evaluate` | Sign edit distance, CER, WER, sign P/R/F1, segmentation P/R with merges and splits, word-boundary P/R/F1, alternative recall, abstention coverage. | One label tier per run (mixing is refused), label provenance required, artifact-level split leakage refused. Verified-tier numbers are withheld below 10 artifacts / 100 signs. |

## Running it

```bash
PY=~/.venvs/early-tamil-pottery-ai-py313/bin/python
$PY -m src.exploratory status                       # credential KIND, model, label status; no API call
$PY -m src.exploratory live PHOTO --dry-run         # everything except the API calls
$PY -m src.exploratory live PHOTO --yes             # one recognition: 2 billable requests
$PY -m src.exploratory live PHOTO --compare contextual,describe_first --yes --max-usd 3
```

The runner loads the blind-review lock as the application does and refuses a locked photograph. If the
lock cannot be read it refuses to run at all. It prints an estimate (typical and maximum, from list
prices) and sends nothing without `--yes`. It writes only under `outputs/live_recognition/<image
id>/<UTC time>/`, which is git-ignored, and refuses any path under `data/`. Original photographs are
read, never changed.

Bundle contents: `run.json` (hash, record, settings, model, prompt version, request metadata, usage,
cost, timings), `regions.json` and its overlay, `region.png` (the selected crop), `views/` (processed
images and their parameters), `sign_proposals.json` and its overlay, `raw_responses.json`,
`result.json` (crops as files under `crops/`), `model_boxes.png` and `uncertainty_report.md`.

Credentials: run `ant auth login` (a Claude Console sign-in), or export `ANTHROPIC_API_KEY` in the shell
that starts the program. Only the kind of credential is ever reported, never its value.

## Safeguards in the API client

* Server-side fallback to another model is **off** by default; set `ETPAI_VISION_FALLBACK=default` to
  opt in. A safety refusal is reported with its category and never re-sent to another model.
* Invalid credentials (401), no permission (403), unknown model (404) and insufficient credit
  (400) are never retried. Rate limits, overload and connection errors get the SDK's two retries.
* An answer cut off at `max_tokens`, or of the wrong structure, is an error, not a reading.
* An HTTP 200 is not success: the stop reason, the schema, crop indexes (out of range, duplicated,
  missing) and stroke pixels are all checked, and problems appear on the page and in the report.
* Model self-assessments (`clear` / `uncertain`) are shown as the model's words, never as
  calibrated probabilities.

## Known limitations (seen on wmc_157308868, wmc_157308866 and wmc_157308858)

* 868: the top region candidate still includes part of the crack below the text line, and three
  sign proposals fall on the crack.
* 866: the first sign's upper loop is cut off by its proposed box.
* 858: polarity is `uncertain` at region level (the photograph-level choice, light, is used); one
  proposed box holds only surface texture.
* All thresholds above are heuristics chosen on these three photographs. None is calibrated.

## Toward a local model (Mac; not started)

Anthropic's API offers no customer-controlled fine-tuning of Claude, and none is attempted. The route to a
local recogniser already exists in `src/learning`:

* `datasets` builds versioned datasets of **verified items only**, partitioned by artifact, with a frozen
  gold test set.
* `ssl` provides self-supervised pre-training on unlabelled crops.
* `recognition` provides supervised sign recognition with top-k candidates and abstention.
* `gating` and `registry` handle validation and regression gates and an append-only, hash-chained model
  registry.

On a Mac, `device: mps` (in `configs/training.yaml`, or `--device mps`) now selects Apple Metal
explicitly. `auto` still means CUDA if present, else CPU, so earlier records stay reproducible.
Mixed precision stays CUDA-only.

Supervised training must not start until expert-verified sign labels exist, enough to pass the
dataset gates and the evaluation minimums above. Synthetic data and machine drafts, including this
pipeline's output, are never ground truth.
