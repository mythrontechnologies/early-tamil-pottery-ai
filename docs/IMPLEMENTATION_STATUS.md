# Implementation Status — hybrid self-learning upgrade (2026-12-15)

Legend: **done** = implemented, tested and run · **done (awaiting data)** = implemented and tested; it
refuses to produce a result until expert-verified data exists · **not done** = not implemented.
The pre-upgrade system (Milestones 1-11) is described in [`FINAL_ENGINEERING_STATUS.md`](FINAL_ENGINEERING_STATUS.md);
none of it was removed or weakened.

## Audit of the original system (Phase 1)

| Area | Found | Gap the upgrade addressed |
|---|---|---|
| Data | 34 research photographs / 21 artifacts (the brief's "~30 / 17" was outdated), 15 supporting images; SHA-256 + licence provenance for all 49 | no item-level (region / sign) records |
| Annotation | append-only, hash-chained store; schema 1.2.0 with sign (`character`) regions; adjudication; gated, reversible promotion | no review of **model predictions**; no accept / correct / reject / unreadable states; no reviewer time |
| CV | guarded loader, quality metrics, CLAHE viewing aid; `NoDetector` | no reusable OpenCV variant pipeline, no real-image region proposals, no geometry correction |
| ML | gated ResNet18 script classifier (blocked); SYNTHETIC RegionNet / GlyphCenterNet / GlyphNet; temperature scaling | no SSL, active learning, dataset versioning, model registry, replay, regression gate or rollback |
| Evaluation | top-k, macro-F1, ECE, CER / WER, detection P/R/F1 (gated) | no selective risk / abstention, regression, ranking (MRR) |
| App | Streamlit, 7 pages, Research / Presentation modes | no learning dashboard or review queue |
| Tests | **1,093 passed**, 5 browser tests deselected (opt-in), 1 expected warning; ruff and mypy clean | — |
| Environment | venv **Python 3.13.7** (not 3.10.9), torch 2.14 + cu126, RTX 4050 Laptop 6 GB detected, ImageNet ResNet18 weights cached | — |

## Feature status

| # | Feature | Status | Where |
|---|---|---|---|
| 2 | Item records (region / sign), deterministic ids, crops that never touch originals | done | `learning/items.py` |
| 2 | Prediction ledger (`ai_prediction`, never evidence) and review ledger (L1-L12), hash-chained | done | `learning/ledger.py` |
| 2 | States unreviewed / accepted / corrected / rejected / disputed / unreadable (+ expert_annotated); multiple readings; reviewer identity, evidence, time | done | `learning/labels.py` |
| 2 | Model can never review its own output (L2) | done | tested |
| 2 | Versioned, fingerprinted dataset snapshots of verified items only | done (awaiting data on research) | `learning/datasets.py` |
| 2 | Artifact-level, stable partitions; near-duplicate grouping; site-level option | done | `datasets.assign_partitions` |
| 2 | Frozen gold test set, isolated from training, AL, SSL and selection (cumulative and validated since Phase 10) | done | `datasets.freeze_gold_test` |
| 3 | OpenCV variants (gray, gaussian, bilateral, CLAHE, black-hat, Otsu, adaptive, morphology, Canny) with config digests | done | `preprocessing/variants.py` |
| 3 | Gaussian vs bilateral comparison | done | `variants.compare_smoothing` |
| 3 | Classical inscription-region proposals (connected components / contours) | done; run on 34 photographs → 70 proposals | `detection/proposals.py` |
| 3 | Geometry correction: perspective rectification, deskew | done | `proposals.rectify_quad`, `deskew` |
| 3 | Learned inscription-region detector on real photographs | not done (no verified regions) | — |
| 4 | SSL (SimCLR) with conservative augmentation, AMP, checkpoint, `--resume <run dir>` (Phase 10; before it, the CLI never resumed), GPU memory log, CPU fallback | done; run on real photographs and synthetic crops | `learning/ssl.py`, `augment.py`, `encoder.py` |
| 4 | Eligibility manifest (licence, checksum, gold exclusion, supporting opt-in) | done | `ssl.eligibility_manifest` |
| 4 | Embedding extraction and storage | done | `ssl.embed`, `save_embeddings` |
| 5 | Recogniser: top-1 / top-k, temperature calibration on validation, low-confidence abstention → `abstained_low_confidence` (closed-set; not open-set recognition), entropy / margin / BALD | done | `learning/recognition.py` |
| 5 | Real Tamil-Brahmi recognition model | **not done — awaiting expert-verified signs (0 exist)**; `train` exits 3 | — |
| 5 | Sequence (CTC-style) recogniser | not done (sign-level first; needs expert readings) | — |
| 6 | Active learning: uncertainty, disagreement, novelty, rarity, diversity; reasons per item; random baseline | done; real region queue built | `learning/active.py` |
| 6 | Review page and CLI (accept / correct / reject / disputed / unreadable) | done | `app/views/review.py`, `src.learning review` |
| 7 | Replay buffer (class-balanced, artifact-capped); naive and from-scratch comparisons | done | `datasets.replay_buffer`, `incremental.py` |
| 7 | Validation + regression gate (old-class recall / accuracy, ECE, per-site) | done | `incremental.gate` |
| 7 | Model registry: register / promote (named approver) / reject / rollback | done | `learning/registry.py` |
| 7 | Pseudo-labelling | not done, deliberately (snapshots read verified statuses only) | — |
| 8 | Learning dashboard, model evaluation, synthetic experiments | done (real records only) | `app/views/learning.py` |
| 8 | Evidence & interpretation view | existing (Analysis + Evidence pages; unchanged) | `app/analyze.py`, `app/views/evidence.py` |
| 9 | Synthetic experiments A (SSL), B (active vs random), C (replay vs naive vs scratch) | done; see `EVALUATION_GUIDE.md` | `learning/simulate.py` |

## Phase 10 — research integrity and model safety (2026-12-15)

A read-only review of the nine-phase upgrade found that several documented guarantees were not
enforced. Phase 10 enforced them and added a test that tries to break each one. Nothing was
committed; the learning metadata was backed up first (`outputs/backups/learning_metadata_20261215T145331Z/`,
hash-verified).

| # | Guarantee | Enforced by | Tested by (`tests/test_learning_integrity.py` unless noted) |
|---|---|---|---|
| 1 | Reviewer authorisation: registered, active reviewers; role and qualification from the registry; per-decision permissions; registry changes are audited events by a registry admin | `learning/reviewers.py`, rule L15 | `TestReviewerRegistry` (bootstrap, admin, unregistered, inactive, role mismatch, restricted expert, forged flag, tamper) |
| 1 | Only permitted experts make training labels; annotators contribute observations | `labels._authoritative` (`verifies_training_labels` checked against the registry) | `test_only_permitted_experts_make_training_labels` |
| 1 | No self-approval of one's own model's predictions | L13 + model `operators`; promotion approver ≠ operator | `test_no_self_approval_of_own_model_predictions`, `TestPromotion` |
| 2 | Cumulative gold set: never shrinks, original freeze records unchanged | `gold_artifacts` = union; entries carry cumulative list + previous fingerprint | `test_refreeze_never_shrinks_and_keeps_records` |
| 2 | Freeze validation: unknown ids, missing / altered photographs, train **and validation** artifacts, near-duplicate links (to used, exposed or gold artifacts), supervised exposure, unknown exposure, freezer permission | `freeze_gold_test` | `test_unknown_missing_and_altered_artifacts_refused`, `test_validation_and_linked_artifacts_cannot_enter_gold`, `test_exposed_artifacts_cannot_be_declared_unseen` |
| 2 | Data-exposure manifests for every model and encoder; exposure inherited, only ever added; gold metrics exclude exposed artifacts | registry `exposure`, `provenance_recorded`; `incremental._exposure`, `evaluate_gold` | `test_exposed_artifacts_cannot_be_declared_unseen`, `test_gold_report_excludes_what_the_model_saw` |
| 3 | Active learning never reads gold: pool, rarity counts, embeddings (novelty, diversity), predictions; near-duplicate closure; both synthetic arms get identical inputs | `active.gold_closure`, `build_queue`, `service.refresh_queue`, `simulate.experiment_active` | `TestActiveLearningIsolation` (queues identical with and without gold labels; poisoned gold embeddings change nothing) |
| 4 | Partitions inherited from the parent snapshot; link conflicts raise `PartitionConflict`; moves only by a reviewed migration; snapshot records parent, seed, settings, all assignments | `datasets.assign_partitions`, `build_snapshot`, `record_partition_migration` | `TestPartitions` |
| 5 | No stale promotion: gate must be against the current model (`regate` otherwise); evidence required | `Registry.promotion_problems`, `incremental.regate_version` | `test_stale_candidates_are_refused_until_regated`, `test_missing_evidence_experiments_and_authority` |
| 6 | Encoder data domain; research refuses synthetic / mixed / unknown / unregistered encoders unless an approved experiment, which is `mixed`, separate and unpromotable | `incremental.check_encoder_domain`, registry `data_domain` | `TestEncoderDomain`, `test_missing_evidence_experiments_and_authority` |
| 7 | Region validation: exactly four finite numbers, positive size, inside the image, one convention; clear UI errors | `items.region_problems`, `parse_region_text`, rule L5 | `TestRegions`; `test_learning_ui.py::test_review_page_records_a_validated_decision` |
| 8 | Versioned self-correction; no supersession of equal / higher authority; history kept | rules L11, L14; `ReviewLedger.history` | `TestSupersession`; UI test |
| 9 | Concurrent appends serialised; interrupted appends rolled back; hand edits still tampering | `integrity.locked`, journal + `_recover` | `TestLedgerWrites` (4 processes × 25 appends; crash after the record; partial record; forged line) |
| 10 | Benchmark disclosures (A: validation used for selection / calibration / threshold; B, C exploratory single seed) | `simulate.DISCLOSURE_*` in every report; Learning page | report fields; UI |
| 11 | Abstention is low-confidence, closed-set; no open-set claim | `recognition.ABSTAINED`, `REJECTION_METHOD`, `open_set_rejection: false` | `TestAbstentionIsClosedSet` |
| 12 | Genuine SSL resume (`--resume <run dir>`), identical to an uninterrupted run; refuses finished / other-config / foreign runs | `ssl.resume_run_dir`, `train_ssl` | `TestSSLResume` |

Three of these tests were checked by mutation: removing the rarity filter, the write lock or the
stale-parent check each makes its test fail.

**Migration (research metadata).** One event was appended to `model_registry.jsonl`:
`provenance_recorded` for `ssl_encoder-region-v001` — data domain `real_archaeological`, exposure
34 photographs of 21 artifacts, derived from the run's own `run.json` (its SHA-256 is recorded). No
record was edited or removed. Consequence: every current research artifact has been seen by that
encoder, so it can enter the gold set only with `--acknowledge-encoder-exposure` (recorded), and
models initialised from that encoder get no clean gold result on it. No reviewer is registered yet:
that is the project lead's first step (`reviewer-bootstrap ... --i-understand-unauthenticated --commit`).

## Phase 10.1 — fixes from the independent preliminary review (2026-12-15)

Four findings, fixed with targeted changes; nothing committed; learning metadata backed up first
(`outputs/backups/learning_metadata_phase10_1_20261215T160314Z/`) and left byte-identical.

| Finding | Root cause | Fix | Regression tests |
|---|---|---|---|
| 1. SSL exposure through near-duplicate links | `freeze_gold_test` judged SSL exposure on the artifact alone; a near-duplicate of an encoder-seen artifact froze as clean, unacknowledged and unrecorded. Acknowledged artifacts could still count as clean for models outside the encoder's lineage | exposure judged over the artifact's transitive near-duplicate group for training use, supervised and SSL exposure alike; acknowledgement records the encoders and the linked artifacts (`encoder_exposure_via`); acknowledged artifacts are excluded from EVERY model's clean gold result (`acknowledged_exposure_subset`, `clean: false`); missing / malformed / incomplete exposure manifests count as unknown (`registry.exposure_problems`) | `test_learning_integrity_10_1.py::TestLinkedExposure` (1-, 2-, 3-hop SSL links; 0-2-hop supervised links refused even when acknowledged; transitive link to a training artifact; 6 missing / incomplete manifests; acknowledged never clean) |
| 2. Atomic model promotion | the stale-parent check and the `promoted` append were separate steps; two processes could both pass the check | every registry decision (register, re-gate, promote, reject, rollback, provenance) re-reads the ledger and appends under its cross-process lock; the lock (`integrity.locked`) became re-entrant within a thread and stays exclusive across threads and processes | `TestAtomicPromotion` (two processes race two candidates of one parent with a widened check window: exactly one promotes; promotion by another process after another promotion and after a rollback is refused; re-gate then promote works) |
| 3. Complete encoder provenance | `check_encoder_domain` accepted any registered encoder whose registry domain was `real_archaeological`, without checking that its exposure manifest existed, was complete, matched the weights file, or still matched a migrated source; `--ssl-encoder` was silently ignored for replay / naive | research training requires: registered; `real_archaeological`; complete exposure; registry and weights metadata consistent (domain, images, artifacts); corroboration by the weights file or by a `provenance_recorded` event whose source manifest still exists, still has its SHA-256 and re-derives the same exposure. The experiment override is kept; such models are marked, unpromotable and never given a clean gold result; an unverified encoder's exposure makes the model's exposure unknown; `--ssl-encoder` with replay / naive is refused | `TestEncoderProvenance` (unregistered; synthetic / mixed / unknown domain; missing, 4 incomplete, inconsistent-domain, inconsistent-exposure, unverifiable; migrated source changed, missing, misstated; override preserved; experiment never clean; the project's real migrated encoder verifies) |
| 4. Reviewer bootstrap and qualification | an empty registry let anyone register themself as `senior_expert` through the ordinary `register`; deleting the registry on a working project would reopen this; qualification text carried no unverified marker | `bootstrap()` is the only way to create the first administrator: once ever, only while no research decision exists (reviews, gold freezes, partition migrations, promotions / rollbacks), only with `acknowledge_unauthenticated=True` (`reviewer-bootstrap --i-understand-unauthenticated`), recorded as `trust_on_first_use_unauthenticated` with the statement; `register` refuses an empty registry and self-registration; self-reactivation refused; every registry change is checked and appended under the lock; qualifications are recorded as `self_declared_unverified`; the Review page and CLI say identity and qualifications are not verified | `test_learning_integrity.py::TestBootstrapAndEscalation` and `::TestReviewerRegistry::test_bootstrap_and_admin_rules` (bootstrap once; not reopened by 4 kinds of existing decision; no self-registration; no escalation by experts / annotators / self / deactivated admins; no permissions beyond the role) |

Each fix was also checked by mutation (the fix removed, the test run, the file restored by hash):
finding 1 → 7 tests fail, finding 2 → 1, finding 3 → 10, finding 4 → 4.

**Remaining limitations of these fixes.** (1) Near-duplicate links are dHash-based and computed at
freeze time; a link discovered after a freeze is caught for train / validation by `PartitionConflict`,
but a gold artifact newly linked to an encoder-seen artifact is not re-classified retroactively
(**addressed in Phase 10.2**: versioned graph + invalidation events). (2) The lock is per machine; a ledger on a network share written from several machines is not
protected. (3) The bootstrap is trust-on-first-use: whoever first runs it with write access to the
project becomes administrator; identity is still not authenticated and qualifications are not
verified; a person who can rewrite ledgers and their `.ledger` files consistently is detected only
through git history.

## Phase 10.2 — final research-integrity hardening (2026-12-16)

Six findings (A-F) of the second independent audit, fixed with targeted changes. Nothing was
committed; **no research metadata or model file was changed** (hashes compared before / after: see
Tests). New regression tests: `tests/test_learning_integrity_10_2.py`.

| Finding | Root cause | Fix | Regression tests (`test_learning_integrity_10_2.py`) |
|---|---|---|---|
| A. Unified transitive exposure | gold freezing followed transitive near-duplicate links but gold scoring checked direct exposure only; SSL eligibility ignored near-duplicates of gold; each operation had its own graph code; a link found after a freeze changed nothing already recorded | one authority, `src/learning/exposure.py` (`DuplicateGraph`, `ExposureResolver`), used by gold freezing, gold scoring, SSL eligibility, recogniser / incremental training and (through the evidence check) promotion. The near-duplicate graph is **fingerprinted and versioned** in the hash-chained `duplicate_graphs.jsonl` and **monotonic** (a recorded link is never dropped by a later computation or a caller's `links=`). Every gold report and evaluation records the graph fingerprint; when the graph changes, every evaluation made under an older graph gets a new `invalidated` event listing the gold artifacts that are no longer clean (original records untouched) and no clean score is reported until it is evaluated again. Unknown / incomplete exposure and acknowledged contamination are never clean, for any model | `TestUnifiedExposure` (direct; 1-, 2-, 3-hop; cycles; several paths; 4 missing / incomplete manifests; acknowledged never clean; training eligibility under a late link), `TestSSLEligibility` (near-duplicates of gold excluded from SSL), `TestLateLinkInvalidation` (late link invalidates without rewriting; idempotent; unknown exposure invalidates everything), `TestGraphMonotonic`, `test_graph_ledger_is_hash_chained` |
| B. Verifiable evaluation evidence | the registry trusted the caller's `gate: {"passed": true}` and metrics; only the CLI recomputed anything | the pipeline (`train_version`, `regate_version`) appends an evaluation record to `evaluations.jsonl` binding candidate weights (state fingerprint **and** file SHA-256), parent + its fingerprint, dataset snapshot, gold-set fingerprint, graph fingerprint, exposure-manifest fingerprint, gate + evaluation configuration, evaluator version, metrics, gate verdict, provenance, and an evidence fingerprint over all of it. `Registry.promote` (under the registry lock, in the same step as the append) re-derives every reference and compares it, **recomputes the gate** from the recorded metrics (configuration no looser than the policy), and requires a `verified` event in which `verify_evaluation` re-computed the metrics from the weights on the CPU (gate metrics are always computed on the CPU, so this is deterministic). The CLI `promote` runs that verification first. Promotions and rollbacks record which candidates they made stale; `regate` writes fresh evidence tied to the current parent; `audit-promotions` re-verifies every promotion from the weights | `TestVerifiableEvidence` (fabricated passing gate; altered metrics in the ledger; verdict not following from metrics; looser gate policy; wrong candidate, weights file, parent, dataset snapshot, gold set, graph, exposure, evaluator; replaced / missing weights; changed graph and gold after evaluation; failed verification; reused stale evidence and promotion after rollback; stale candidates recorded), `TestRealEvaluationVerification` (a really trained model: fabricated metrics fail re-computation and block promotion; honest re-gated evidence promotes; audit passes); the 10.1 multi-process promotion races now run through the evidence check |
| C. Project initialisation and bootstrap | bootstrap checked only reviews, gold freezes, migrations and promotions; a project with models, predictions, snapshots or queues could still be bootstrapped; two clones could each create an administrator unnoticed | `src/learning/project.py`: an explicit initialisation record (`project.jsonl`, hash-chained) with a random project instance id that is also written into the registry's bootstrap event. Ordinary bootstrap is refused if **any** research activity exists: registered models / encoders, predictions, reviews, snapshots, gold freezes, migrations, evaluations, recorded graphs, queues and queue manifests, training-run files, any trace of a reviewer registry or an earlier project record. A project with activity is started only by the recorded **two-step recovery procedure** (`bootstrap-recovery-request` records the activity inventory and its fingerprint; `reviewer-bootstrap --recovery-request` must cite it unchanged and name a second reviewer and a written reference). Conflicts (two initialisations, two bootstrap events, a registry from another clone, a project record without its registry) refuse every research decision until reconciled. The Review page shows *selected identity*, *authorised role* and *authenticated identity: none* separately | `TestBootstrapTrustBoundary` (refused after a registered model, predictions, a snapshot, a queue, a training run, an evaluation, a gold freeze; deleted registry; duplicate bootstrap events; two independent clones merged two ways; recovery authorisation: wrong fingerprint, self-review, unknown request, no reference, activity changed since the request, success, reuse; the real project needs recovery), `test_concurrent_bootstrap_attempts` (3 processes: exactly one bootstraps) |
| D. Ledger recovery without silent loss | recovery truncated the bytes beyond the journalled sizes without recording them | the journal (format 2) records the exact bytes being appended. Before anything is truncated, the trailing bytes and the journal are copied to a verified recovery artifact (`<dir>/_recovery/<file>/<incident>/`) and an incident is appended to `_recovery/incidents.jsonl` (a different ledger) with SHA-256 hashes, original sizes, the journal reference, time, action and status (`preserved` / `rejected` / `restored`). Bytes that are not the interrupted append's own, a corrupt journal, a legacy journal with trailing bytes, or files shorter than the journal are **not** truncated: the file goes on a **recovery hold** that refuses appends and consistent reads until `resolve_recovery_hold` records a named decision (`roll_back` / `keep`). Recovery is idempotent (deterministic incident ids; nothing recorded twice; a crash during recovery loses nothing). The model registry, reviewer registry, review / prediction ledgers and the gold / migration ledgers now all read under the ledger lock (`read_consistent`) | `TestRecoveryEvidence` (interrupted append; hash of the artifact; `before + preserved == at crash`; recovery twice and a crash during recovery; interrupted journal creation; unexpected trailing bytes held, appends and reads refused, named resolution; corrupt journal; legacy journal), `test_reader_during_concurrent_append_never_sees_a_partial_state`; the 10.1 test of 4 processes × 25 appends still passes |
| E. Reviewer-registry provenance | dataset snapshots did not record which registry state authorised their labels; a later role change was invisible | the review ledger stamps every research decision with its **decision-time authorisation** (registry chain head and event count, the reviewer's registry event numbers, role, permissions, active, `identity: selected_unauthenticated`, `qualification_status: self_declared_unverified`) from the same registry read it is checked against - a caller-supplied `authorization` is discarded. A research decision without it never verifies a training label. Snapshots (format `learning-dataset-1.2.0`) record the registry fingerprint and every label decision's authorisation inside their fingerprint; `verify_reviewer_provenance` replays the registry to each decision's point and confirms the recorded role and permissions; research training refuses a snapshot whose provenance does not verify (or that predates it) | `TestReviewerProvenance` (every review stamped; caller cannot supply its own authority; role changed after annotation; deactivated after annotation; registry changed after the snapshot; stripping provenance breaks the fingerprint; missing provenance blocks eligibility; forged decision-time authority caught by replay and refused for training) |
| F. Cross-machine writes, queues and backups | no merge procedure; queues and backups had no integrity record | appends to a network location (UNC path, network drive, network file system) are **refused** unless `TAMIL_POTTERY_ALLOW_SHARED_LEDGER=1` declares single-writer use; every ledger entry records a non-identifying writer id; `compare_ledgers` classifies two copies (identical / one extends the other / divergent / invalid) and `preserve_divergence` copies both histories side by side with a SHA-256 manifest - nothing is concatenated or merged automatically. Queues: every `save_queue` appends a manifest (path, SHA-256, size, time, queue format, prediction + review ledger heads) to the hash-chained `queue_manifests.jsonl`; `verify_queues` reports missing, changed and unmanifested files; `adopt-queues` manifests older queues as a recorded decision. Backups: `make_backup` writes `<backup>.manifest.json` at creation; `backup-manifest` adopts an older backup without touching it; `integrity-check` verifies ledgers, holds, incidents, project consistency, queues and backups | `TestCrossMachine` (shared locations refused unless accepted; UNC; divergent histories detected, preserved, inputs untouched, naive concatenation invalid), `TestQueueAndBackupManifests` (changed, missing, additional queue files; adoption; backup changed / missing / additional; older backup untouched by adoption; write-once) |

**Mutation checks** (each fix removed, the targeted tests run, the file restored and its hash
re-checked): see the Tests table.

**What changed in behaviour for this repository.**

* **The project lead can no longer use the ordinary `reviewer-bootstrap`**: the research ledgers already
  hold activity (the registered SSL encoder, 70 region predictions, 3 queues). Start the registry with
  the recovery procedure: `python -m src.learning bootstrap-recovery-request --by <lead> --reason
  "..." --commit`, have a second person review the printed inventory, then `reviewer-bootstrap ...
  --i-understand-unauthenticated --recovery-request <id> --inventory-fingerprint <fp> --reviewed-by
  <second person> --recovery-reference <minute / letter> --commit`.
* The 3 existing queues have no manifest (they predate manifests): `integrity-check` lists them as
  unmanifested until `adopt-queues --by ... --reason ... --commit` (a recorded decision, not done
  here). The 3 backups under `outputs/backups/` have no manifest either (the oldest has a legacy
  `.sha256` list, which verifies); `backup-manifest --backup DIR ...` adopts one without touching it.
* Research promotion now needs `verify-evaluation` (the CLI `promote` does it) and a gate
  configuration at least as strict as the policy (`gating.POLICY`).
* Dataset versions built before 10.2 (format 1.1.0) still verify but cannot be trained on in research;
  build a new version. (None exists in this repository.)

**Remaining limitations (honest).**

1. **Hashes, not signatures.** Evidence, manifests and ledgers use SHA-256 fingerprints and hash chains.
   Code that can write the ledgers can still forge a *consistent* set of records (an evaluation and a
   matching verification); that is detectable after the fact by `audit-promotions` (which re-computes
   from the weights) and by version control, not prevented.
2. **No authenticated identity, no verified credentials.** The registry enforces *authorisation*;
   anyone at the keyboard can choose a registered id. Qualifications stay `self_declared_unverified`.
   The recovery procedure's `requested_by` / `reviewed_by` are typed names. A central identity service
   would be needed to prevent two clones from each starting a registry; here the conflict is only
   **detected** when their ledgers meet, and two clones that never merge are never compared.
3. **Deleting every learning ledger** (or the whole `data/metadata/learning/` directory) leaves nothing
   to detect locally; git history is then the only record.
4. **No cross-machine locking.** Writes to network locations are refused by default; a folder synced by
   a sync client on a local disk (e.g. a cloud-drive folder) looks local and is not detected.
   Divergent histories are preserved and must be reconciled by hand (re-append the unique records
   through the API); there is no automatic merge.
5. **Removing a near-duplicate link** has no API (the graph only grows); a wrongly detected link can
   only be lived with or handled by a future reviewed procedure.
6. Near-duplicate detection is still dHash-based (re-photographed or re-cropped sherds can escape it).
7. Multi-ledger operations are not one transaction (e.g. an evaluation record and the registry event
   it refers to); each check re-derives what it needs, and incomplete sequences are refused, not
   repaired.

## Tamil-Brahmi reading application — T1–T7 (2026-12-16)

Built to the refined specification after Phase 10.2, following the approved plan
(`outputs/tamil_brahmi_spec_audit_and_plan.md`) and the project lead's decisions on navigation,
lexical sources and transliteration. Nothing committed; no existing record rewritten. User guide:
[`READING_GUIDE.md`](READING_GUIDE.md).

| Phase | What was added | Tests |
|---|---|---|
| T1 data model | `src/epigraphy/model.py` (Inscription, Grapheme, LexicalEntry, Translation + validators; stable `ins_<artifact>_NN` ids; exact text kept, normalisation separate; predictions never verified; translations bound to the reading's SHA-256), `sources.py` (licence policy: Tamil Lexicon, Tamilex, Mahadevan 2003 and every references.yaml work citation-only, no verbatim copying, no bulk import), `lexicon.py` (append-only reviewed lexicon: propose → approve / reject / withdraw, no self-review, decision-time authority), `inscriptions.py` (read-only inscription views from the research records); reviewer permissions `propose_lexical_entry` and `approve_lexical_entry` (the latter withheld by default) | `test_epigraphy_model.py` 18 |
| T2 reading format | `transcription.py`: exact-text tokeniser; `[UNCLEAR LETTER]`, `[UNCLEAR WORD]`, `[ALTERNATIVE: a / b]`; editorial notation preserved and flagged, never interpreted; Brahmi signs identified by Unicode names; TB system only when stated; normalisation only from an approved scheme; abstained graphemes → `[UNCLEAR LETTER]`. `knowledge/transliteration/mahadevan_2003.yaml`: the default scheme as a KB document with an **empty, pending** sign table (R1 not yet consulted) | `test_epigraphy_transcription.py` 27 (+2 mutations caught) |
| T3 linguistic engine | `linguistic.py`: exact-form retrieval over approved entries + published readings; supported / uncertain / unresolved per word; alternatives never chosen; incomplete words never completed; names not translated; Tamil + English assembled only from approved meanings, word by word, with explicit markers for the rest | `test_epigraphy_linguistic.py` 13 (+3 mutations caught) |
| T4 two-mode UI | `reader.py` (one `ReadingResult` for both modes; Text Mode imports no image code; Image Mode labels extractions AI drafts), `app/views/image_mode.py`, `text_mode.py`, `app/ui/reading_result.py` (sections A–D + per-word evidence); `app/main.py`: Image Mode (default) and Text Mode first, the nine existing pages unchanged under **Research & Review** | `test_reading_modes.py` 11; existing UI tests adapted (default page) |
| T5 collaborative review | `review.py` + `app/views/inscription_review.py`: proposals (exact), grapheme corrections, comments with references, agree / disagree (latest counts, all kept), authorised resolution (no self-resolution; equal or higher authority to replace; "remains unresolved" allowed); hash-chained, decision-time authority | `test_epigraphy_review.py` 11 |
| T6 sequence assembly | `segmentation.py` / `recognition.py`: human-marked character regions of a registered photograph → crops → the PROMOTED research recogniser (never synthetic) → candidates kept → assembled reading (abstention → unclear, close candidates → alternative, order assumed left to right and flagged); `scoring.py`: CER / WER against expert-resolved readings of frozen gold artifacts only, markers = one unread position | `test_epigraphy_sequence.py` 8 (incl. an end-to-end run with a trained, promoted test recogniser) |

**Limits (honest).** There are 0 expert-verified signs, so no recogniser can be promoted and Image Mode
extracts nothing from real photographs; no validated automatic grapheme segmenter exists. The reviewed
lexicon is empty and the four published readings are unverified, so Text Mode answers Unresolved (or
Uncertain for a published reading) for nearly everything. Translations are word-by-word glosses, not
grammatical compositions. The Mahadevan 2003 sign table must be entered from an authorised copy and
approved before any normalised transliteration is produced. The Tamil UI label "பெயர்" (name) and any
Tamil interface text should be checked by a Tamil speaker. Identity is selected, not authenticated.

## Tests

| Suite | Result |
|---|---|
| Baseline before changes | 1,093 passed, 5 deselected, 1 expected warning (5 min 26 s) |
| New: `test_learning_data.py` (items, ledgers, rules, states, datasets, gold, replay, registry) | 47 passed |
| New: `test_learning_vision.py` (variants, raw-write refusal, proposals, geometry) | 12 passed |
| New: `test_learning_models.py` (augmentation, encoders, SSL, recognition, metrics, active learning, incremental + gate, CLI, quick synthetic harness) | 29 passed |
| New: `test_learning_ui.py` (Learning and Review pages, decision recorded through the form, L2 refusal in the UI) | 9 passed |
| Full suite after the upgrade | **1,190 passed** (1,093 original + 97 new), 5 browser tests deselected, 1 expected warning (6 min 34 s) |
| ruff (`src app scripts tests`) / mypy (152 files) | clean / clean |
| **Phase 10** — new `test_learning_integrity.py` (registry, supersession, regions, cumulative gold, exposure, AL isolation, partitions, promotion, encoder domains, concurrent / interrupted writes, SSL resume, closed-set abstention) | 41 passed (3 checked by mutation) |
| Phase 10 — full suite | **1,231 passed** (1,190 + 41), 5 browser tests deselected, 1 expected warning (7 min 57 s); the run left every metadata and model file byte-identical |
| Phase 10 — browser (opt-in, `-m browser`): every page incl. Learning and Review at 390 / 768 / 1280 px, text 100-200 %; in-app navigation in both modes | 2 passed (20 min 46 s) |
| Phase 10 — ruff / mypy (153 files) | clean / clean |
| **Phase 10.1** — targeted: `test_learning_integrity.py` + new `test_learning_integrity_10_1.py` | 83 passed |
| Phase 10.1 — full suite | **1,273 passed** (1,231 + 42), 5 browser tests deselected, 1 expected warning (8 min 49 s); metadata and model files byte-identical before / after |
| Phase 10.1 — ruff / mypy | clean / clean (153 files) |
| Phase 10.1 — browser (opt-in, all 5 tests incl. Learning and Review) | 5 passed (26 min 27 s); metadata unchanged |
| **Phase 10.2** — targeted: new `test_learning_integrity_10_2.py` (findings A-F) | **73 passed** (1 min 4 s) |
| Phase 10.2 — regression removal (each fix removed, its tests run, file restored, SHA-256 re-checked) | A transitive exposure filter → 9 of 18 fail; B promotion evidence check → 15 of 19; C bootstrap activity check → 9 of 13; D recovery evidence preservation → 4 of 6; E reviewer-provenance requirement → 1 of 8 (the forged-authority test is also caught by the separate replay check); every file restored byte-identical |
| Phase 10.2 — full suite (final run, after the last change) | **1,345 passed, 1 failed**, 1 expected warning (9 min 1 s). The failure is `test_inference.py::TestInterfaces::test_http_api` (`ConnectionAbortedError`): a pre-existing timing race — the server refuses an oversized body unread by design and closes the connection while the client is still sending; neither file changed in Phase 10.2 (last change `42b321c`); 5 of 5 isolated re-runs pass, and the previous full run (before the last display-only change) passed 1,345 of 1,345 |
| Phase 10.2 — browser (opt-in, all 5 tests) | 5 passed (25 min 15 s) |
| Phase 10.2 — ruff / mypy | clean / clean (158 files) |
| Phase 10.2 — metadata and model files | 247 of 247 byte-identical to the session-start baseline; one new empty, git-ignored `predictions.jsonl.lock` (a locked read) |
| Phase 10.2 — `validate` / `integrity-check` | ledgers intact; no holds; 0 incidents; project consistent (not initialised); 3 queues unmanifested and 3 backups without manifests (predate 10.2; adoption left to a recorded decision) |

## Known limitations and unresolved research-integrity risks (after Phase 10)

* **No real recognition model and no real benchmark.** 0 verified signs, 0 verified regions. All
  measured learning results are synthetic (16 invented sign classes that are far easier than incised
  Tamil-Brahmi on curved, worn ceramic).
* **Identity is not authenticated.** The reviewer registry enforces *authorisation* (which registered
  id may do what, with an audited history); the app has no login, so anyone at the keyboard can choose
  a registered id on the Review page or pass `--reviewer` on the CLI. The hash chain detects edits
  after the fact but has no key: someone who rewrites a ledger AND its `.ledger` file consistently is
  detected only through git history. The first administrator is trust-on-first-use (a one-time,
  acknowledged bootstrap, refused once any research activity exists; recovery is a recorded two-step
  procedure). Qualifications are recorded statements, never verified. See Phase 10.2.
* **Benchmark A uses labelled validation data** (410 items) for checkpoint selection, calibration and
  the abstention threshold at every label budget; it is not an independent few-label result.
* **B and C are single-seed, exploratory.** No variance estimate; repeated-seed runs are needed before
  any claim that active selection beats random or that replay beats retraining.
* **Abstention is closed-set.** No open-set / unknown-class rejection is implemented or evaluated.
* **Exposure of the existing research encoder.** `ssl_encoder-region-v001` saw all 21 research
  artifacts; any of them entering the gold set needs an acknowledged, recorded exception, and models
  initialised from that encoder get no clean gold result on them.
* **The 70 existing region proposals predate operator recording**, so L13 (no self-approval) cannot
  apply to them; new proposals record `--operator`.
* **Near-duplicate detection is dHash-based**: different photographs of one sherd, or a re-cropped
  image, can escape it; artifact ids remain the primary grouping.
* **Lock scope.** The ledger lock is per file and per machine (`msvcrt` / `fcntl`); cross-machine
  locking is NOT supported. Since Phase 10.2 appends to network locations are refused by default and
  divergent copies are detected and preserved, never merged. Multi-ledger operations are not one
  transaction.
* The classical proposer is weak (synthetic test F1 0.33 at IoU 0.3) and flags cracks and decoration;
  its `merge_frac = 0.07` was chosen on the synthetic validation split, but that sweep was not saved.
* Calibration needs ≥ 30 validation items; the abstention threshold is chosen on whatever validation
  data exists, which is noisy for small sets.
* Site-level evaluation is supported but not meaningful yet (18 of 34 photographs have no site).
* Gold-test metrics are visible on the dashboard; the gate never reads them, but a human approver can
  see them. Approvers should decide on validation evidence.

## Next milestones

1. The project lead starts the registry through the recorded recovery procedure (Phase 10.2: research
   activity already exists, so the ordinary `reviewer-bootstrap` is refused) and registers the
   reviewers (`reviewer-add`); experts review
   the 20-item region queue (Review page) and freeze a region gold set (with
   `--acknowledge-encoder-exposure`, or from newly acquired artifacts).
2. Mark sign (`character`) regions with readings on the pilot sherds (Annotation page) → first glyph items.
3. `dataset --commit` → first research dataset version; first region scorer when ≥ 20 validation items exist.
4. A sequence recogniser (CTC) once expert readings of whole inscriptions exist; CER / WER on real data.
5. Repeated-seed runs of experiments B and C with variance; an independent few-label protocol for A
   (validation budget counted); authenticated reviewer identity if the app is ever served to others.
