# Architecture

Early Tamil Pottery AI is an **assistive research tool**. Its architecture exists to keep
four kinds of statement apart and traceable. It has no trained model yet (training is gated
on expert-labelled data), and every component works, and is tested, without one.

| Layer | Who asserts it | Can become a training label? |
|---|---|---|
| AI observation | a model or heuristic (classifier, detector, OCR, quality flags) | **never** |
| Project annotation | a project annotator | never directly (provisional only) |
| Expert annotation | a qualified expert, `expert_reviewed` | only through reviewed, reversible promotion |
| Verified evidence | a named human checked a publication (verification registry) | n/a (supports claims) |

## Packages

```
src/
  acquisition/    licence-gated download from approved sources (Wikimedia Commons) + provenance registry
  dataset/        record schema, validation (E*/R*), ingestion, audit, splits (+ near-duplicate leakage guard),
                  readiness gate (G1-G11)
  preprocessing/  guarded image loading (P1-P8), EXIF/colour, letterbox, technical quality metrics
  annotation/     append-only multi-annotator store (N1-N20), pilot, agreement, adjudication-aware resolution,
                  promotion (P0-P10), worksheets / queue / field-level disagreement report / export, UI helpers
  knowledge/      knowledge base (K1-K8), claim list, verification registry (V1-V10), software source
                  pre-checks (PC1-PC8; never verification), describe()
  reasoning/      deterministic evidence-based reasoning: script, reading, meaning, age, period, limitations
  dating/         signed-year arithmetic (no year 0), evidence-tiered age estimation, chronology positions
  translation/    translation / meaning: only what a human source established
  epigraphy/      the two-mode reading application (docs/READING_GUIDE.md): records (Inscription, Grapheme,
                  LexicalEntry, Translation) linked by stable ids; diplomatic transcription with explicit
                  [UNCLEAR ...] / [ALTERNATIVE ...] markers; licence-policed, reviewed lexicon; evidence-first
                  linguistic engine (supported / uncertain / unresolved); Image / Text Mode reader; grapheme
                  recognition + sequence assembly (promoted research model only); inscription review; scoring
  detection/      inscription regions (human / user / AI) + detector interface (NoDetector default)
  ocr/            enhancement (viewing aid), mark-analysis and OCR interfaces (null engines default)
  classification/ script classifier interface (NoModelClassifier default; CheckpointClassifier)
  inference/      analyze(image) -> InferenceResult; CLI; stdlib HTTP API
  training/       config, data loaders, model zoo, trainer (AMP, early stopping, resume), checkpoints
  evaluation/     metrics, calibration, OCR CER/WER, detection / OCR failure / error / robustness tasks,
                  shared photographic perturbations, reproducibility report; gated CLI (+ `synthetic` benchmark)
  synthetic/      SYNTHETIC engineering data and the synthetic AI demonstration (Milestones 9-10), kept apart:
                  generator, dataset/split/fingerprint, verify, training/evaluation/robustness, calibration
                  (temperature scaling), vision (RegionNet detector, GlyphCenterNet segmentation, GlyphNet),
                  interpretation (invented rule table), reasoning (synthetic chronology + evidence chain),
                  pipeline (8 timed stages), demo, benchmark; guards used by E6 / N17 / P0
  integrity.py    hash-chained ledgers for every append-only file
  workflow.py     the 11-stage data workflow, checked in order
  learning/       HYBRID SELF-LEARNING (2026-12): items, prediction / review ledgers (L1-L12), verified-label
                  view, versioned datasets + frozen gold test + replay, SSL (SimCLR), recogniser (top-k,
                  calibration, abstention), active learning, incremental training + gate, model registry
                  (promote / reject / rollback), synthetic experiments, CLI (python -m src.learning)
  preprocessing/variants.py   reproducible OpenCV variants (bilateral / gaussian / CLAHE / thresholds /
                  morphology / Canny) saved with config digests; never under data/raw
  detection/proposals.py      classical inscription-region proposals (ai_prediction) + geometry
                  correction (perspective rectification, deskew)
  console.py      UTF-8 console set-up for every CLI
app/
  main.py         Streamlit entry: top navigation over seven pages
  analyze.py      Analysis workstation with a DATA MODE switch: Real Research (2D / 2.5D stage, findings
                  panel, evidence chain; layers drawn apart) or Synthetic Demonstration (ui/synthetic_demo.py)
  views/learning.py  Learning dashboard, model evaluation, synthetic experiments (read-only)
  views/review.py    Active-learning review queue; records decisions through the validated review ledger
  annotate.py     Annotation lab (stage + form + provenance/revision history); widgets, keys, save logic unchanged
  views/          Overview (hero + WebGL illustrative sherd), Dataset (plinths + Artifact Inspector),
                  Evidence (claim trails), Workflow (journey), About
  ui/             presentation only: theme.css (design tokens), components.py (escaped HTML
                  building blocks, status badges), data.py (cached read-only loaders),
                  viewer.py (zoom / pan / fullscreen / graticule / overlays / compare),
                  scene3d.py (three.js hero scene, lazy, 2D fallback), inspect3d.py (2.5D derived view),
                  sherd3d.py (the shared sherd outline and CSS-3D layers), synthetic3d.py (synthetic pipeline
                  replay on the illustrative sherd: stage ring, Play/Pause/Skip/Replay/2D, aria-live),
                  synthetic_demo.py (the Synthetic Demonstration mode), chain.py (evidence chain: pure mapping of an
                  analysis result), inspector.py (artifact facts from records/store/eligibility),
                  palette.py (Ctrl+K palette + skip link), boot.py (Research/Presentation mode), theme_v3.css
  static/vendor/three/   three.js r170 + OrbitControls (MIT), served locally at /app/static
.streamlit/config.toml   theme (warm charcoal, terracotta accent; Geist / Fraunces / JetBrains Mono)
```

## Data flow

```
Wikimedia Commons ──(acquisition: licence A1-A9, host allow-list)──> data/raw + provenance registry
                                                                   └> data/metadata/records.jsonl (script_type = unknown)
records ──(dataset validation, strict, hashes)──> readiness gate G1-G11 ──X── training (BLOCKED)
photograph ──> annotate.py / worksheet import ──(N1-N20, ledger)──> annotations.jsonl ──> agreement / disagreements
                  ──> expert adjudication (N18) ──> promotion (P1-P10, dry run,
                                                                                   human-approved, reversible, logged)
                                                                                   └> records.jsonl labels ──> split ──> training
knowledge/*.yaml + verification registry (V1-V10, ledger) ──> effective reference status ──> reasoning
source_prechecks.json (software; PC1-PC8) ──> "where to check" for the human verifier ──X── status (never)
photograph ──> inference.analyze ──> quality │ regions │ classifier* │ OCR* │ reasoning(human evidence only) ──> result
                                              (* AI observation, reported, never evidence)

SYNTHETIC (separate roots: data/synthetic/, models/synthetic/; never read by the gate, store or promotion)
generator ──> data/synthetic (1,000 objects, 2,202 images, lock + split) ──> ResNet18 (+ temperature on VAL)
                                                                       └──> train-vision: RegionNet, GlyphCenterNet, GlyphNet
synthetic image ──(SHA-256 in the synthetic index)──> SyntheticPipeline: load → preprocess → classify → detect → segment
                 → OCR → interpret → reason ──> synthetic_analysis (dataset_type synthetic, warning synthetic_not_archaeological)
real / unregistered image ──X── synthetic pipeline (never applied)
```

## Invariants (each enforced in code and tested)

1. **Raw data is never modified.** Preprocessing refuses to write under `data/raw` (P8); inference writes nothing.
2. **Provenance is never blurred.** `provenance_type` is mandatory; AI output can only be `ai_prediction` (N15); experts cannot be overwritten (N11).
3. **Append-only is checkable.** Every append to the annotation store, verification registry and promotion log is chained in a ledger; tampering fails N16/V10 and blocks promotion.
4. **Human evidence attaches only to a registered photograph** (SHA-256 match) in `analyze`.
5. **No label without an expert.** Only `expert_label` status, P1-P10, a digest-matched human approval and a logged write produce a label; every promotion is reversible.
6. **No date without evidence**; no year 0; conflicting dates are never averaged; a site/caption date is never an object date.
7. **No translation without a source**; a personal name has none.
8. **Unverified references cap confidence**; placeholders (R3, R5) cannot be verified until identified (K8, V9).
9. **Training is gated** (G1-G11) and the gate takes no data paths or bypass flags.
10. **Safe deserialisation.** Checkpoints load with `weights_only=True`; weights are fingerprinted; YAML uses `safe_load`.
11. **Synthetic data stays synthetic.** It lives only under `data/synthetic/` and `models/synthetic/`; research validation (E6), annotation (N17) and promotion (P0) refuse it; every checkpoint, experiment and result carries `dataset_type`; a synthetic checkpoint is refused wherever a research model is expected.
12. **Modes never merge.** The synthetic pipeline runs only on images whose SHA-256 is in the synthetic dataset, only in Synthetic Demonstration mode (or the explicit synthetic API/CLI); a real or unregistered photograph never reaches a synthetic model, and Real Research mode never runs one.
13. **Software never verifies.** A pre-check records where a claim was found (`checked_by: software_agent`,
    `effect: none`); it is read by no status, reasoning or promotion code. Only `verify` / `verify-from-precheck`
    with a named human writes the registry.
14. **Adjudication keeps the disagreement.** An adjudication is a new expert record that names the annotations it
    resolves; they stay current. A later annotation makes it stale (status returns to `disputed`).
15. **No near-copy across splits.** A photograph within 6 dHash bits of another artifact's photograph blocks the
    split until a human merges or clears the pair.

16. **A model never labels its own output.** Predictions are `ai_prediction` in their own ledger; a review by a
    model, an `ai`/`model:`/`bot` id or role `ai_model` is refused (L2); nobody accepts a prediction of a model they
    trained, ran or approved (L13); only a registered expert's accept / correct (or an expert-reviewed expert
    annotation) makes an item training data. Disputed and unreadable items are never forced into a label.
17. **Reviewers are authorised by a registry, not by what they type** (Phase 10). Research decisions need a
    registered, active reviewer whose registered role holds the decision's permission (L15); registry changes are
    hash-chained events by a `manage_registry` holder. Supersession: own decisions, or a lower-authority reviewer's;
    never an equal or higher one's. One current decision per reviewer and item (L14). Every decision is kept.
    The registry authorises; it does not authenticate (no login), and qualifications are recorded, unverified
    statements. The first administrator comes only from a one-time, acknowledged, trust-on-first-use bootstrap that
    is refused once ANY research activity exists (models, predictions, snapshots, queues, evaluations, training
    runs, a trace of an earlier registry ...); a project with activity is started by a recorded two-step recovery
    procedure. A random project instance id in `project.jsonl` and in the bootstrap event makes a merge of two
    independently started clones detectable; while such a conflict exists, no research decision is accepted
    (`src/learning/project.py`, Phase 10.2). Every research decision carries its decision-time authorisation
    (registry chain head, role, permissions), so a later role change never alters an earlier decision's authority;
    a decision without it never makes training data, and snapshots record and re-verify it.
18. **Gold test data is cumulative and isolated.** The gold set is the union of all freezes (it never shrinks).
    A freeze judges exposure over each artifact's near-duplicate group (transitive) and refuses unknown artifacts,
    missing / altered photographs, groups used for training or validation or seen by a supervised model, links to
    gold, and missing or incomplete exposure manifests; SSL-only exposure needs an explicit, recorded
    acknowledgement, and acknowledged artifacts are never part of a clean gold result. Gold is excluded from SSL, from every active-learning input
    (pool, rarity, embeddings, predictions) and from model selection; gold metrics exclude what the model saw.
    **One exposure authority** (`src/learning/exposure.py`, Phase 10.2) answers every "is this clean?" question -
    gold freezing, gold scoring, SSL eligibility, training eligibility, promotion - over the same transitive
    near-duplicate graph. The graph is fingerprinted, versioned (`duplicate_graphs.jsonl`) and only ever grows; a
    late link appends `invalidated` events for evaluations made under an older graph, and no clean score is
    reported from them.
19. **Partitions are artifact-level and inherited.** Each snapshot records every artifact's partition and the next
    inherits it; a link across partitions or into gold is a `PartitionConflict` until a reviewed migration is recorded;
    snapshots are fingerprinted over entries, regions, assignments, settings, parent and migrations.
20. **Model updates are gated, fresh and reversible.** Candidates are gated on validation against their parent
    (old-class regression, calibration). Promotion needs a passed gate *against the model that is current now*
    (`regate` otherwise), complete evidence, a registered approver who did not operate the run, and (research) a
    `real_archaeological` model; the checks and the append are one atomic step under the registry lock; rollback is
    a named event. **A gate verdict passed in by a caller is not evidence** (Phase 10.2): promotion re-derives every
    reference of the pipeline's evaluation record (`evaluations.jsonl`: weights file + fingerprint, parent, snapshot,
    gold set, graph, exposure, configuration, evaluator), recomputes the gate from its metrics, and requires that the
    metrics were re-computed from the weights (`verify-evaluation`). These are SHA-256 fingerprints, not signatures:
    forgery by code that can write the ledgers is detectable (`audit-promotions`), not prevented.
21. **Data domain and exposure are recorded for every model and encoder.** Research training refuses synthetic,
    mixed, unknown or unregistered encoders, and encoders whose exposure is missing, incomplete, inconsistent with
    the weights file or unverifiable against its source, unless an approved experiment is named; such models are `mixed`, reported
    separately and never promotable. Exposure (images, artifacts, dataset version) is inherited and only ever added.
22. **Ledger writes are serialised and crash-safe, and recovery keeps the evidence.** A cross-process lock plus a
    write-ahead journal that records the bytes being appended: concurrent appends never interleave; readers that
    decide anything read under the same lock (`read_consistent`); an interrupted append is rolled back only after its
    trailing bytes are saved as a hashed recovery artifact and an incident is recorded in a separate ledger
    (`_recovery/incidents.jsonl`); bytes that are not the append's own, or a corrupt journal, put the file on a
    recovery hold until a named person decides; a hand-added line is still tampering. The lock is per machine:
    appends to network locations are refused by default, and divergent copies are compared and preserved side by
    side, never concatenated (Phase 10.2).
23. **Abstention is not open-set recognition.** The recogniser abstains below a validated max-probability threshold
    (`abstained_low_confidence`); it does not detect unknown classes, and says so in every prediction.
24. **Files outside the ledgers have manifests.** Every review queue is recorded (path, SHA-256, size, sources) in
    the hash-chained `queue_manifests.jsonl`; backups carry a `<backup>.manifest.json`; `integrity-check` reports
    missing, changed and additional files (Phase 10.2).
25. **A reading is never altered; uncertainty is never hidden.** Text is kept exactly (no Unicode or spelling
    normalisation); a normalised transliteration is separate and comes only from an approved scheme (Mahadevan 2003
    is the documented default; its sign table is pending until entered from an authorised copy of R1). Unclear
    letters / words and alternatives are explicit markers; an abstained grapheme becomes `[UNCLEAR LETTER]`; an
    incomplete word is never completed; a translation is bound to the SHA-256 of the exact reading (src/epigraphy).
26. **Translation is evidence-first.** Exact-form retrieval over approved lexicon entries (proposed by registered
    contributors, approved by a reviewer holding the default-withheld `approve_lexical_entry`) and published
    readings (at most uncertain); only supported words are translated, word by word; citation-only sources
    (Tamil Lexicon, Tamilex, Mahadevan 2003, references.yaml) can never be copied or bulk-ingested.
27. **Two modes, one result, clean separation.** Text Mode imports no image code; Image Mode uses only a promoted
    research recogniser (never a synthetic one) and labels its reading an AI draft; collaborative inscription review
    (proposals, comments, agree / disagree, authorised resolution, no self-resolution) is append-only and lives in
    Research & Review.

## Hybrid learning pipeline (src/learning, 2026-12)

```
ARTIFACT IMAGE ─► provenance (records + SHA-256) ─► quality (preprocessing.quality) ─► OpenCV variants
      │                                                                                     │
      │                       region proposals (detection.proposals, ai_prediction) ◄───────┘
      │                                 │            geometry: rectify_quad / deskew
      ▼                                 ▼
 SSL encoder (unlabelled patches) ─► embeddings ──┐        items (region | glyph) ◄── human annotations
                                                   ▼                     │
                     recogniser: top-k, calibrated or labelled raw, low-confidence abstention (not open-set)
                                                   │  (AI observation; reasoning / lexicon unchanged:
                                                   │   a lexicon never rewrites a visual reading)
                          confidence / uncertainty │
                    ┌──────────────────────────────┴──────────────────────┐
            high-confidence candidate                        uncertain / novel / rare
                    └──────────► ACTIVE-LEARNING QUEUE (reasons) ◄─────────┘
                                          │
                             EXPERT REVIEW (Review page, L1-L12)
                                          │
                         VERIFIED LABEL VIEW (labels.py) ─► DATASET VERSION (gold isolated)
                                          │
                       INCREMENTAL TRAINING (from_scratch | replay | naive)
                                          │
                      VALIDATION + REGRESSION GATE ─► PROMOTE (human) | REJECT
                                          │
                                NEW MODEL VERSION (registry; rollback)
```

Research and synthetic material live in separate roots (`LearningPaths`); synthetic "experts" are a
simulated oracle and every synthetic output carries the SYNTHETIC marker.

Integrity modules (Phase 10 - 10.2): `exposure.py` (the near-duplicate graph and the one exposure
authority), `evaluation.py` (evaluation evidence, verification, invalidation), `gating.py` (the gate,
torch-free, so the registry can recompute it), `registry.py` (promotion checks under the lock),
`reviewers.py` + `project.py` (authorisation, bootstrap, recovery, clone conflicts), `manifests.py`
(queue and backup manifests) and `src/integrity.py` (hash chains, locking, evidence-preserving
recovery, divergence comparison).

## Extension points

A trained model plugs in without touching the reasoning layer: implement `ScriptClassifier`
(`src.classification`), `RegionDetector` (`src.detection`), `MarkAnalyzer` / `Transcriber`
(`src.ocr`) and pass it to `analyze(...)`. Its output appears under *AI observation* only.
