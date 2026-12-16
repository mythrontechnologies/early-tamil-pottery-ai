# Evaluation Guide — hybrid learning benchmarks

What is measured, how, where the numbers come from, and what they do **not** mean. The older
classification / detection / OCR evaluation (gated on real data) is in [`EVALUATION.md`](EVALUATION.md).

## Status of real (archaeological) benchmarks: NOT YET AVAILABLE

There are **0 expert-verified signs and 0 verified inscription regions**, so no real recognition,
detection or sequence benchmark exists, and none is reported anywhere. `python -m src.learning train`
exits 3 (`AWAITING DATA`) on the research domain. Every number below is **SYNTHETIC — NOT
ARCHAEOLOGICAL EVIDENCE** and measures the software, not Tamil-Brahmi recognition.

## Metrics implemented (`src/learning/metrics.py`, reusing `src/evaluation`)

| Component | Metrics | Where |
|---|---|---|
| Region proposals | precision, recall, F1 at IoU 0.3 / 0.5, mean matched IoU | `detection.proposals.evaluate_on_synthetic` |
| Sign recognition | top-1, top-3, macro-F1, per-class P/R/F1, confusion matrix | `recognition_report` (→ `evaluation.metrics.compute_metrics`) |
| Calibration | ECE, Brier, reliability bins; temperature fitted on validation only | `evaluation.calibration`, `recognition.fit_temperature` |
| Reliability | coverage, low-confidence abstention rate, selective risk at the validated threshold; risk-coverage curve (closed-set: known classes only) | `selective`, `risk_coverage_curve` |
| Sequences | CER, WER, exact match, abstention (needs expert readings of whole inscriptions) | `sequence_report` (→ `evaluation.ocr`) |
| Lexicon ranking | top-k accuracy, MRR | `ranking_report` |
| Continual learning | old-class recall change, old-class accuracy change, per-site accuracy | `regression_report`, `incremental.gate` |
| Active learning | accuracy vs number of verified labels; vs annotation hours once real reviews record `seconds_spent` | `simulate.experiment_active` |

Rules: model selection, temperature and abstention threshold use **validation** only; the gold test
set is reported, never used for a decision (`used_for_selection: false`), and computed only on gold
artifacts the model has not seen (`clean_unseen_artifacts`; exposed ones are excluded and counted);
gold artifacts frozen with an acknowledged encoder exposure are excluded from every model's clean
result and reported only as `acknowledged_exposure_subset` (`clean: false`); an experiment-mode model
never gets a clean result;
synthetic results are never shown next to research results without the SYNTHETIC marker; a raw
softmax is labelled `uncalibrated_softmax` and never called a probability; single-seed comparisons
are labelled exploratory.

**Abstention is not unknown-class recognition.** The recogniser abstains
(`abstained_low_confidence`) when its top score is below a threshold chosen on validation items of
the KNOWN classes. That controls error among answered items of known classes; it does not detect a
sign from a class the model never saw, which can receive a confident known-class answer. No
open-set method is implemented or evaluated (`open_set_rejection: false` in every prediction).

## Synthetic benchmark results (2026-12-15, Phase 10 re-run)

Run: `python -m src.learning experiments` →
`models/synthetic/learning/experiments/exp_20261215T151655Z/report.json` (RTX 4050 Laptop GPU,
torch 2.14 + cu126, 990 s ≈ 16.5 min: A 634 s, B 247 s, C 102 s). It supersedes the first run
(`exp_20261215T101951Z`, kept unchanged for the record), whose experiment B was affected by the
gold-isolation defect described below. Data: the synthetic dataset's 2,823 glyph crops in 16
invented sign classes; the **gold test** is the synthetic split's test partition (148 artifacts,
423 signs), frozen through the same validated, cumulative gold freeze as research data and
oracle-labelled before anything was trained; partitions are artifact-level from the verified
synthetic split manifest. The "expert" is a simulated oracle. Every report now carries a
`disclosure` per experiment and `exploratory: true` for B and C; the Learning page shows them.

### A. Self-supervised initialisation vs random initialisation

SimCLR encoder (`small_cnn`, 25 epochs × 40 steps, batch 256; 1,308 MiB peak GPU) trained on the
2,400 unlabelled train+val crops (labels never read); recognisers trained with k labelled signs per
class; gold-test top-1, mean ± std over 3 seeds:

| labelled TRAINING signs / class | random init | SSL init |
|---|---|---|
| 1 | 0.381 ± 0.042 | **0.495 ± 0.021** |
| 3 | 0.871 ± 0.018 | **0.905 ± 0.004** |
| 10 | **0.973 ± 0.006** | 0.969 ± 0.002 |

**Disclosure — this is not an independent few-label result.** "k labels per class" counts training
labels only. Every arm also uses the full labelled synthetic VALIDATION split (410 items) for
checkpoint selection (best epoch by macro-F1), temperature fitting and the abstention threshold.
The gold-test numbers are measured once on the held-out test split, but model selection depended
on 410 labelled validation items, which a real project with one label per class would not have.
What the table supports: with the same (generous) validation data, SSL initialisation helped at 1
and 3 training labels per class and made no difference at 10. Three seeds is a small sample; the
10-per-class difference is within noise.

### B. Active learning vs random selection — EXPLORATORY (one run per strategy)

The full loop through the real ledgers: oracle review → dataset version → train → register → predict
the pool → queue → review. 16 seed labels (one per class), then 6 rounds of 32. Both strategies
receive identical inputs with every gold item removed (pool, rarity counts, embeddings, predictions,
including the same MC-dropout predictions); only the selection rule differs. Validation items count
toward the label budget. Gold-test top-1:

| verified labels | 16 | 48 | 80 | 112 | 144 | 176 | 208 |
|---|---|---|---|---|---|---|---|
| active | 0.151 | **0.801** | **0.960** | **0.967** | 0.950 | **0.965** | **0.976** |
| random | 0.151 | 0.648 | 0.924 | 0.939 | **0.967** | 0.950 | 0.972 |

Active selection was ahead at 5 of the 6 budgets after the seed round and behind at 144; the clear
gap is at 48 labels (+0.15), later gaps are 0.005-0.035. **One run per strategy, no variance
estimate: these differences may be within run-to-run noise and must not be generalised** without
repeated-seed runs. Performance versus annotation hours cannot be measured on a simulation (the
oracle takes no time); real reviews record `seconds_spent` for that.

*Correction.* The first run reported active ahead at every budget (e.g. 0.846 at 48 and 0.972 at
144). That run let the 423 oracle-labelled gold items into the active arm's rarity counts (gold
labels leaking into selection), and only the active arm received MC-dropout predictions. Both are
fixed; the change at 144 labels shows the earlier "every budget" claim did not hold. With one run
each, the two causes cannot be separated.

### C. Incremental learning (six new classes added to a ten-class model) — EXPLORATORY (one seed)

Phase 1: 40 oracle-verified signs per class for 10 classes → v1 (gold old-class accuracy **0.972**),
promoted. Phase 2: 40 per class for 6 new classes → v2 trained three ways, gated on validation:

| strategy | training items | gate | gold old-class acc. | gold new-class acc. |
|---|---|---|---|---|
| naive (new only) | 201 new | **rejected**: val top-1 −0.097; old class SG02 recall −1.00 (forgetting); old-class accuracy −0.097 | 0.794 | 0.000 |
| replay | 201 new + 201 replay | promoted | 0.984 | 0.983 |
| from scratch | all 527 | promoted | 0.964 | 0.977 |

Reading the naive row: from epoch 4 onwards its validation top-1 is exactly the new-class share
(39 / 113): it predicts only new classes — complete forgetting. Validation-based checkpoint
selection therefore keeps epoch 1, which has not yet learned the new classes. No naive epoch is good
on both, and the gate rejects it. What one seed supports: naive fine-tuning forgot and was rejected;
replay and from-scratch both retained the old classes. **Whether replay is better than retraining
from scratch is not established** (one seed; the 0.02 difference is not tested for noise). Each
promoted arm then passed a **rollback drill** (current model restored to v1). The numbers equal
the first run's (the same seeds; C was not affected by the gold-isolation defect).

### Region proposals (classical, no learning)

Configuration chosen on the synthetic validation split (`merge_frac = 0.07`), measured once on the
322 synthetic test images: recall **0.566**, precision 0.234, F1 0.331 at IoU 0.3; recall 0.413,
precision 0.171, F1 0.241 at IoU 0.5; mean matched IoU 0.467
(`models/synthetic/learning/reports/proposals_test.json`). Low precision is expected: the generator
draws cracks, motifs and wear deliberately. Proposals are review suggestions, not detections.

### Earlier synthetic benchmarks (unchanged)

Sequence-level CER / WER, detector and segmentation results of the Milestone 10 synthetic pipeline
are in [`SYNTHETIC_END_TO_END.md`](SYNTHETIC_END_TO_END.md) and `models/synthetic/reports/`.

## When is a gold-test result "clean"? (Phase 10.2)

A gold-test number is reported as a clean unseen-artifact result only when ALL of these hold; the
checks live in one place (`src/learning/exposure.py`) and every operation uses them:

* the model's exposure manifest is complete (missing / malformed / incomplete = unknown = nothing is
  clean);
* the gold artifact's **near-duplicate group** (transitive: any number of hops, cycles, several paths)
  does not intersect what the model saw - supervised, self-supervised or inherited (mixed) exposure
  alike;
* no member of that group was frozen with an **acknowledged** encoder exposure (acknowledged
  contamination is never clean for any model, whichever encoder it used);
* the evaluation was made under the **current** near-duplicate graph. Each gold report records the
  graph fingerprint and its clean artifacts; when a link is discovered later, an `invalidated` event
  is appended for the older evaluation (the original is kept) and a fresh evaluation is required.
  An evaluation with exposure is never presented as independent.

Experiment-mode (mixed-domain) models never get a clean result. Gold metrics are never read by the
gate or by active learning.

## Evaluation evidence and promotion (Phase 10.2)

Each evaluation that a promotion can rely on is a record in `evaluations.jsonl` that binds the
candidate (weights fingerprint and file SHA-256), its parent, the dataset snapshot, the gold-set
fingerprint, the near-duplicate graph fingerprint, the exposure-manifest fingerprint, the gate and
evaluation configuration, the evaluator version, the metrics the gate read and its verdict, with an
evidence fingerprint over everything. Promotion re-derives each reference and recomputes the gate;
`verify-evaluation` re-computes the metrics from the weights (CPU, deterministic, tolerance 1e-3) and
promotion requires that it reproduced them. `audit-promotions` re-runs that check for every past
promotion. **These are ordinary SHA-256 fingerprints, not cryptographic signatures**: they make an
altered or inconsistent record detectable; they cannot prove who produced a record.

## Real data: what has been run

* 70 classical region proposals on the 34 research photographs (`ai_prediction`), queued for review.
* A self-supervised encoder on patches of the 34 eligible photographs (20 epochs, final NT-Xent loss
  1.668 against a chance level of ln 255 ≈ 5.54; 671 MiB peak GPU). A falling contrastive loss shows the
  encoder separates patches; it is not an accuracy and says nothing about signs.

## Reproduce

```powershell
python -m src.learning experiments                 # A-C; writes report.json (seeds fixed)
python -m src.learning status --domain synthetic   # not used by experiments (each arm has its own root)
streamlit run app/main.py                          # Learning page -> "Synthetic experiments" tab
```

GPU kernels are not bit-for-bit deterministic; expect small run-to-run differences.
