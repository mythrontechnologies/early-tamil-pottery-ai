# Training Guide — hybrid self-learning

The learning loop, step by step, with exact commands. Everything runs from the repository root in
the project venv (`.venv\Scripts\python`). The older gated script classifier (`python -m
src.training`) is unchanged; see [`TRAINING_FRAMEWORK.md`](TRAINING_FRAMEWORK.md).

```text
photographs ─► preprocessing variants / quality ─► region proposals (classical) ─┐
            └► self-supervised encoder (unlabelled patches) ─► embeddings ────────┤
                                                                                   ▼
      current model predictions ─► active-learning queue (with reasons) ─► EXPERT REVIEW (Review page)
                                                                                   │
              versioned dataset (verified only, artifact-level, gold isolated) ◄───┘
                                     │
                 train (from_scratch | replay | naive) ─► validation + regression GATE
                                     │                                  │
                     registered candidate ── human approver ──► PROMOTED ── rollback if needed
```

**The model never reviews itself.** Predictions go to `predictions.jsonl` as `ai_prediction`; only a
person's decision in `reviews.jsonl` (a registered expert's, for training) creates a label.

## 0. Register the reviewers (once)

Research decisions are accepted only from reviewers in the reviewer registry
(`data/metadata/learning/reviewers.jsonl`; roles, permissions and the audit trail in
[`DATASET_GUIDE.md`](DATASET_GUIDE.md#reviewer-registry-and-authority)). The first registration is
the project lead's one-time bootstrap (trust-on-first-use: the app cannot authenticate anyone, and a
qualification is a recorded statement, not a verified credential):

```powershell
python -m src.learning project-status          # ordinary bootstrap only if the project has no research activity
python -m src.learning reviewer-bootstrap --id PI --qualification "..." --reference "charter" --reason "project lead" --i-understand-unauthenticated --commit
python -m src.learning reviewer-add --id AB --role expert --qualification "PhD epigraphy, ..." --granted-by PI --reference "letter" --by PI --reason "epigraphist" --commit
```

**This repository already has research activity** (an SSL encoder, 70 region predictions, 3 queues),
so the ordinary bootstrap is refused; use the recorded recovery procedure
(`bootstrap-recovery-request`, then `reviewer-bootstrap --recovery-request ...`; see
[`DATASET_GUIDE.md`](DATASET_GUIDE.md#reviewer-registry-and-authority)).

## 1. Image preparation (no training)

```powershell
python -m src.learning variants data\raw\...\photo.jpg     # gray, gaussian, bilateral, CLAHE, black-hat, Otsu,
                                                          # adaptive, morphology, Canny -> data/interim/variants/<sha12>/
python -m src.learning propose --operator <your id>       # classical region proposals for every research photo
                                                          # (the operator may not accept them: rule L13)
```

Variants are saved with a configuration digest in each file name and a manifest; the original is only
read and nothing is written under `data/raw` (P8). Proposals are heuristic (`score_kind:
heuristic_score`, not a probability). Image quality metrics come from the existing
`src.preprocessing.quality`.

## 2. Self-supervised learning (unlabelled)

```powershell
python -m src.learning ssl --domain research --epochs 20 --steps 40 --batch 128        # ~3 min on an RTX 4050
python -m src.learning ssl --domain research --include-supporting                       # also out-of-region images (flagged)
python -m src.learning ssl --domain synthetic                                           # synthetic glyph crops
```

* **Method:** SimCLR (NT-Xent, temperature 0.2), AdamW + cosine schedule, fp16 autocast on CUDA,
  `last.pt` every epoch, peak GPU memory per epoch in `run.json`.
* **Resume:** every run gets its own directory `models/learning/ssl/ssl_<UTC stamp>/`; re-running the
  command starts a NEW run. To continue an interrupted one, name its directory with the same options:
  `python -m src.learning ssl --domain research --resume models/learning/ssl/ssl_<stamp>`. It restarts
  after the last completed epoch (same weights, optimiser, schedule and random state, so the result
  matches an uninterrupted run - tested); a finished run or different options are refused.
* **Provenance:** the encoder records its `data_domain` and its `exposure` (every image and artifact
  its patches came from) in its metadata and its registry entry.
* **Encoder:** `small_cnn` (≈ 1.2 M parameters, 64 px grayscale) by default; `--arch resnet18 --init imagenet`
  uses the locally cached ImageNet weights (general photographs, not archaeological data) and records
  if they were unavailable.
* **Augmentations are conservative** (`src/learning/augment.py`): crop keeping ≥ 55 % of the patch,
  ±8° rotation, brightness / contrast / gamma, mild blur and noise. **No flips** (mirroring changes a
  sign) and **no random erasing** (it can delete a stroke) — the config refuses both.
* **Eligible images** (research): research-usable licence, file matching its SHA-256, artifact not in
  any gold set; supporting images only with `--include-supporting`. The full eligibility manifest
  (every file, included or not, and why) is written into the run.
* Patches: half are centred on stroke-like pixels (black-hat map) so incised areas are represented.
* The encoder is registered (`kind: ssl_encoder`) and used for (a) initialising recognisers and
  (b) novelty / diversity in active learning (research queues use only `real_archaeological`
  encoders). **It encodes no sign, reading or meaning.**

## 3. Active learning and expert review

```powershell
python -m src.learning queue --task region                    # rank unreviewed items, explain each
python -m src.learning queue --task glyph --strategy random   # the comparison baseline
streamlit run app/main.py                                     # -> Review page
```

Signals (each rank-normalised within the pool; unavailable signals get weight 0 and are reported as
unavailable): uncertainty (1 − top-two margin + entropy, or proposal score near 0.5), MC-dropout
disagreement (BALD), novelty (embedding distance to the nearest verified item), rarity (few
verified examples of the predicted sign). A k-center pass keeps the batch diverse. Gold items (and
artifacts linked to them by near-duplicate photographs) are removed from **every** input before
scoring — pool, rarity counts, embeddings, predictions — and already-reviewed items are never queued.

**Expert workflow (Review page):** choose yourself from the registered reviewers in the sidebar (role
and qualification come from the registry) → pick an item → look at the outlined region, the enlarged
crop, *why it was chosen*, the model's top-k (shown as AI observation with its score kind), the
current decisions and the full history → choose:

| Decision | When |
|---|---|
| Accept | the top candidate (or the proposed box) is right |
| Correct | give the right sign reading / a corrected box `x,y,width,height` (four numbers, fractions of the oriented image, top-left origin; anything else is refused with the reason) |
| Reject | there is no sign / no inscription there |
| Disputed | record ≥ 2 competing readings (confidence, source) — nothing is forced |
| Unreadable | something is there but cannot be read |

Add evidence (type + what you saw / a reference id) and notes on unresolved uncertainty. Time spent
is recorded (for performance-per-annotation-hour). Deciding the same item again records a versioned
correction that supersedes your earlier decision; an expert may also supersede a project
annotator's decision. The same is possible on the command line (dry run unless `--commit`):

```powershell
python -m src.learning review --item itm_... --decision corrected --label ka --reviewer AB `
    --prediction prd_... --evidence "palaeography:closed loop at top" --commit
python -m src.learning review --item itm_... --decision unreadable --reviewer AB --supersedes rev_... --commit
```

## 4. Dataset version → training → gate → promotion

```powershell
python -m src.learning gold-freeze --task glyph --artifacts <ids> --by <id> --reason "..." --commit   # first; may add more later
python -m src.learning dataset --task glyph --commit                       # version N of the verified items
python -m src.learning train --task glyph --operator <id>                  # first model: from_scratch
python -m src.learning train --task glyph --operator <id> --ssl-encoder models\learning\ssl\ssl_...\encoder.pt
python -m src.learning train --task glyph --operator <id> --strategy replay   # later versions: new items + replay
python -m src.learning status                                              # see the gate verdict
python -m src.learning regate --version recognizer-glyph-v003              # if another model became current since
python -m src.learning verify-evaluation --version recognizer-glyph-v002 --by <id>   # re-compute from the weights
python -m src.learning promote --version recognizer-glyph-v002 --approver <id>   # not the operator; verifies first
python -m src.learning rollback --task glyph --to recognizer-glyph-v001 --by <id> --reason "..."
python -m src.learning audit-promotions --task glyph                       # re-verify every promotion (read-only)
```

* **Research today exits 3 with `AWAITING DATA`**: there are no verified signs. Nothing is trained,
  nothing is written.
* **Strategies:** `from_scratch` (all verified train items), `replay` (items new since the parent's
  dataset version + a class-balanced, artifact-capped replay buffer of earlier verified items —
  the default for updates), `naive` (new items only; kept as the comparison that shows forgetting).
* **Recogniser:** encoder + linear head over the classes the experts verified (no inventory is
  assumed). Class-balanced sampling, best epoch chosen on **validation** macro-F1, temperature fitted
  on validation (only with ≥ 30 validation items; otherwise scores are labelled
  `uncalibrated_softmax`), abstention threshold chosen on validation for ≤ 5 % selective risk
  (output `abstained_low_confidence` below it). Top-k, entropy, margin and BALD are reported per item.
* **Abstention is not open-set recognition.** The threshold is a max-probability cut chosen on
  validation items of the KNOWN classes; a sign of a class the model never saw can still get a
  confident known-class answer. Every prediction says `rejection_method: low_confidence_abstention`
  and `open_set_rejection: false`. Unknown-class detection is not implemented or evaluated.
* **SSL encoders and domains:** a research run accepts only an encoder that is REGISTERED, whose data
  domain is `real_archaeological`, and whose exposure manifest is complete, consistent and verifiable:
  the registry's domain and exposure must agree with the weights file's own metadata, and a migrated
  `provenance_recorded` exposure must still match its source manifest (present, same SHA-256, same
  images and artifacts). Anything else needs an approved experiment (`--experiment-approved-by <id>
  --experiment-reason "..."`); the model is then marked as an experiment, reported separately, never
  promoted, and never given a clean gold result. `--ssl-encoder` with `replay` / `naive` is refused
  (those fine-tune the parent and would ignore it).
* **Exposure:** each candidate records what it has seen (its train + validation items plus its
  parent's / encoder's exposure). Its gold-test report excludes any gold artifact whose
  near-duplicate group intersects that exposure, and any acknowledged-contamination artifact, using
  the shared exposure authority and the current near-duplicate graph (`clean_unseen_artifacts`,
  `excluded_exposed_items`, `graph_fingerprint`). Training refuses a dataset version whose train /
  validation items are gold or near-duplicates of gold under the CURRENT graph, and one whose label
  provenance does not verify against the reviewer registry's history.
* **Gate (validation only):** ≥ 20 validation items; a first model must beat the majority class;
  against the parent: top-1 drop ≤ 0.02, no old class's recall drop > 0.10, old-class accuracy drop
  ≤ 0.03, ECE increase ≤ 0.05. Per-site accuracy changes are reported. A failed gate cannot be
  promoted. Gold-test metrics are computed and stored but never read by the gate. These defaults are
  the research **policy** (`gating.POLICY`): a research promotion is refused if the evaluation used a
  looser configuration. Gate metrics are computed on the CPU so they can be re-computed exactly.
* **Evaluation evidence (Phase 10.2).** Every train / re-gate appends an evaluation record to
  `evaluations.jsonl` binding the candidate's weights (fingerprint + file SHA-256), parent, dataset
  snapshot, gold set, near-duplicate graph, exposure manifest, configuration and evaluator version to
  the metrics and verdict. `verify-evaluation` re-computes the metrics from the weights and records
  `verified` or `verification_failed`. The gate verdict stored in the registry is not trusted:
  promotion re-checks every reference, recomputes the gate from the recorded metrics and requires a
  reproducing verification. These are SHA-256 fingerprints, not signatures.
* **Promotion and rollback** are named human decisions (a registered reviewer with `approve_model`,
  not the run's operator) in the hash-chained registry. The checks and the append happen under the
  registry's cross-process lock, so two candidates gated against the same parent can never both be
  promoted. Promotion is refused if the candidate was
  gated against a model that is no longer current (another promotion or a rollback since): run
  `regate`, which evaluates it against the current model and records the new verdict and fresh
  evidence. Missing, altered, stale or unverified evaluation evidence also blocks promotion, as does a
  change of the gold set or the near-duplicate graph since the evaluation. Promotions and rollbacks
  record which candidates they made stale. Weights are fingerprinted and re-checked on load
  (`weights_only=True`).

## 5. Synthetic experiments (engineering validation)

```powershell
python -m src.learning experiments           # full: ~17 min on an RTX 4050 (A, B, C; B and C exploratory, one seed)
python -m src.learning experiments --quick   # smoke run (~1 min); numbers meaningless
```

SYNTHETIC — NOT ARCHAEOLOGICAL EVIDENCE: the "expert" is a simulated oracle reading the generator's
ground truth. Results: [`EVALUATION_GUIDE.md`](EVALUATION_GUIDE.md).

## Hardware notes (ASUS TUF A16, RTX 4050 6 GB, 16 GB RAM, Windows 11)

* Measured: recogniser on 1,990 synthetic glyph crops, 8 epochs: 12.9 s, **454 MiB** peak GPU;
  SSL (`small_cnn`, 64 px): 1,308 MiB peak at batch 256 (synthetic, 381 s for 25 × 40 steps) and 671 MiB
  at batch 128 (research photo patches, ~8 s per 40-step epoch). The 6 GB card is not the limit. `resnet18` costs ~10× the parameters.
* Augmentation runs on the CPU in the training process (no DataLoader workers: Windows process
  spawning costs more than it saves at these sizes). It is the bottleneck, not the GPU.
* `--device cpu` (or no CUDA) works for everything; AMP is enabled only on CUDA.
* The venv is **Python 3.13.7** with torch 2.14 + cu126 (the code targets ≥ 3.10).
