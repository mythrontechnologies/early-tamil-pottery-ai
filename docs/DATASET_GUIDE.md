# Dataset Guide — the learning data model

How the hybrid learning system (`src/learning/`) records items, predictions, human decisions,
dataset versions, the gold test set and models. It sits **on top of** the existing research dataset
(`data/metadata/records.jsonl`, [`DATASET_POLICY.md`](DATASET_POLICY.md)) and annotation store
([`ANNOTATION_GUIDE.md`](ANNOTATION_GUIDE.md)); it never edits either.

## Entities and relationships

```text
ARTIFACT (artifact_id, records.jsonl)
  └─ PHOTOGRAPH (image_id, image_sha256, licence, provenance — records.jsonl + acquisition/provenance.jsonl)
       └─ ITEM (item_id = sha256(domain, task, image_sha256, rounded region))      src/learning/items.py
            task = region  — an inscription region          task = glyph — one sign (akshara)
            ├─ PREDICTION* (ai_prediction; model version, top-k, score kind, uncertainty)   predictions.jsonl
            ├─ REVIEW*     (a person's decision, reviewer, readings, evidence, time)        reviews.jsonl
            ├─ ANNOTATION  (existing store: human regions; an expert-reviewed `character`
            │               region with a sign reading is a verified glyph label)
            └─ STATUS      (derived, never stored: unreviewed … verified)                   src/learning/labels.py
REVIEWER        (id, role, qualification, permissions, active; every change an event) ledgers/reviewers.jsonl
DATASET VERSION (immutable snapshot of VERIFIED items + every artifact's partition)   ledgers/datasets/<task>_v0001.json
PARTITION MIGRATION (a reviewed move of artifacts to another partition)  ledgers/partition_migrations.jsonl
GOLD TEST ENTRY (artifacts ADDED to the cumulative gold set, who, why)   ledgers/gold_test.jsonl
MODEL VERSION   (weights, fingerprint, dataset version, parent, gate, data domain, data exposure,
                 operators; re-gates, promotions, rollbacks)             ledgers/model_registry.jsonl
TRAINING RUN    (config, environment, git commit, history) — inside the registry event and run.json
INTERPRETATION / TRANSCRIPTION / TRANSLATION / EVIDENCE SOURCE — unchanged: src/reasoning, src/translation,
                knowledge/ (a reading never comes from the lexicon or a model; see ARCHAEOLOGICAL_REASONING.md)
```

Every `*.jsonl` above is **append-only and hash-chained** (`src/integrity.py`): an edited, deleted or
hand-appended line fails `python -m src.learning validate` and blocks further writes. Appends hold a
cross-process lock (`<file>.lock`) and write a journal (`<file>.pending`) first, so concurrent writers
are serialised and an append interrupted between the record and its ledger entry is rolled back by
the next write; a hand-added line (no journal) is still reported as tampering. Both runtime files are
git-ignored.

## Where things live

| | Research (real) | Synthetic (simulation) |
|---|---|---|
| Ledgers (tracked in git) | `data/metadata/learning/` | `models/synthetic/learning/ledgers/` (ignored) |
| Dataset versions | `data/metadata/learning/datasets/` | `models/synthetic/learning/ledgers/datasets/` |
| Review queues | `data/metadata/learning/queues/` | — |
| Weights, SSL runs, embeddings | `models/learning/` (ignored) | `models/synthetic/learning/models/` |
| Experiments | — | `models/synthetic/learning/experiments/exp_<stamp>/report.json` |
| Preprocessing variants | `data/interim/variants/<sha12>/` (ignored) | — |

`LearningPaths` refuses synthetic material under `data/` and research material under
`models/synthetic/` (tested).

## Review states

| State | Meaning | Training data? |
|---|---|---|
| `unreviewed` | no human decision (a prediction alone never changes this) | no |
| `accepted` | the shown prediction is right (glyph: its top-1; region: its box) | yes, **if an expert decided** |
| `corrected` | the reviewer gave the right label / box | yes, **if an expert decided** |
| `rejected` | no sign / no inscription here | region task: a verified negative (expert); glyph: no |
| `disputed` | ≥ 2 competing readings recorded, or current reviewers disagree | no — kept, shown, never forced |
| `unreadable` | present but cannot be read | no |
| `expert_annotated` | an expert annotation (`review_state: expert_reviewed`) read the sign | yes |

A project annotator's acceptance is recorded but waits for an expert. Rules **L1–L15** (in
`src/learning/ledger.py`) are checked on every append; notably **L2: a model, an `ai`/`model:`/`bot`
id or role `ai_model` can never review**, L4 accepting needs the prediction that was shown, L5 a
corrected region is exactly four finite numbers inside the image, L6 a dispute records at least two
readings, L9 `?` is not a label, **L13 nobody accepts a prediction of a model they trained, ran or
approved**, **L14 one current decision per reviewer and item** (a change of mind is a versioned
correction that supersedes the earlier decision), and **L15 a research reviewer must be registered
and active; their role comes from the registry, and the decision needs the role's permission**.

### Reviewer registry and authority

```powershell
python -m src.learning project-status                                           # may the registry be started?
python -m src.learning reviewer-bootstrap --id PI --qualification "..." --reference "project charter" `
    --reason "project lead" --i-understand-unauthenticated --commit          # once, on a project with NO activity
# a project that already has research activity (this repository): the recorded recovery procedure
python -m src.learning bootstrap-recovery-request --by PI --reason "material predates the registry" --commit
python -m src.learning reviewer-bootstrap --id PI ... --i-understand-unauthenticated `
    --recovery-request <id> --inventory-fingerprint <fp> --reviewed-by <second person> `
    --recovery-reference "<minute / letter>" --commit
python -m src.learning reviewer-add --id AB --role expert --qualification "PhD epigraphy, ..." --granted-by PI `
    --reference "appointment letter 2026-12" --by PI --reason "project epigraphist" --commit
python -m src.learning reviewers                                                 # who may do what
```

| Role (authority) | May | Makes training data? |
|---|---|---|
| `project_annotator` (1) | accept, correct, reject, dispute, mark unreadable, correct own decisions, propose lexical entries | no — observations wait for an expert |
| `expert` (2) | + verify training labels, supersede lower-authority decisions (incl. resolving inscription readings), freeze gold, approve models, migrate partitions; **approve lexical entries only when granted explicitly** (`approve_lexical_entry` is withheld by default — grant it to a Tamil historical linguist / epigraphist: `reviewer-add ... --permissions ...`) | yes |
| `senior_expert` (3) | + manage the registry | yes |

A registration may grant a subset of the role's permissions. Nobody registers themself, changes
their own role or reactivates themself; only an active `manage_registry` holder changes the registry.

**Trust boundary.** The first administrator is created only by `reviewer-bootstrap`, which runs once
per project, only with `--i-understand-unauthenticated`, and (ordinary mode) only while the project
has **no research activity at all**: no registered model or encoder, prediction, review, dataset
snapshot, gold freeze, migration, evaluation, recorded graph, queue, training-run file, and no trace of
an earlier registry or project record - so deleting the registry of a working project never reopens
it. A project that already has activity is started by the recorded two-step **recovery procedure**
(the request records the activity inventory; the bootstrap must cite it unchanged and name a second
reviewer and a written reference). Whoever runs it, with write access to the project, becomes
administrator: trust-on-first-use, recorded as `trust: trust_on_first_use_unauthenticated`. The
initialisation is recorded in `project.jsonl` with a random project instance id that is also written
into the bootstrap event; a merge of two clones that each started a registry is detected (two
initialisations, a registry from the other instance, or a broken hash chain) and blocks every research
decision until reconciled. Two clones that never merge cannot be compared: there is no central
identity service.
**Qualifications are recorded statements** (`qualification_status: self_declared_unverified`); nothing
checks them against real-world credentials. Supersession: a reviewer may correct
their **own** decision; a **higher**-authority reviewer may supersede a lower one; an equal or lower
authority never replaces another reviewer's decision (they add their own, and the item shows as
disputed). Every decision stays in the ledger (`ReviewLedger.history`); `heads` is the effective state.
**The registry authorises; it does not authenticate** — the app has no login, so who is at the
keyboard is not verified. The Review page shows the *selected identity*, the *authorised role* and
*authenticated identity: none* as three separate lines.

**Decision-time authority (provenance).** The review ledger stamps every research decision with an
`authorization` record taken from the registry at that moment (never from the caller): the registry's
chain head and event count, the reviewer's registry event numbers, role, permissions, whether active,
`identity: selected_unauthenticated` and `qualification_status: self_declared_unverified`. A later
role change or deactivation does not change an earlier decision's authority, and a research decision
without this record never makes training data.

## Splits: artifact-level, inherited, leakage-checked

* Partition is chosen per **group**: the artifact, joined with any artifact a near-duplicate
  photograph links to (the project's dHash guard), or the **site** (`--group-by site`) once enough
  sites exist (today 18 of 34 photographs have no recorded site, so artifact-level is the default).
* **Every snapshot records the partition of every artifact it knows (`assignments`), and the next
  snapshot inherits them.** Only artifacts never placed before are assigned afresh (they join their
  linked group's partition, else a stable hash of the group key and the seed). Changing the seed,
  the validation fraction or the grouping later moves nothing that was already placed.
* A new near-duplicate link that joins artifacts in different partitions, or one that would pull a
  train / validation artifact into the gold group, raises a **`PartitionConflict`** — nothing is
  moved silently. A reviewer with `migrate_partition` resolves it:

  ```powershell
  python -m src.learning partition-migrate --task glyph --artifacts A7 --to train --by AB --reason "near-duplicate of A3" --commit
  ```

  The next snapshot applies the migration and records it (`applied_migrations`, `partition_changes`);
  `verify_snapshot` refuses a train/val change that no migration explains. Gold artifacts never leave
  `gold_test`.
* `verify_snapshot` rejects any artifact in two partitions or an entry that disagrees with its
  artifact's assignment; the fingerprint covers entries (ids, labels, partitions, artifacts, images,
  regions), classes, assignments, settings, gold, parent and migrations, so any edit is refused.

## Gold test set (cumulative)

```powershell
python -m src.learning gold-freeze --task glyph --artifacts A1,A2 --by <your id> --reason "..."          # dry run (every check)
python -m src.learning gold-freeze --task glyph --artifacts A1,A2 --by <your id> --reason "..." --commit
```

* **It only grows.** Each freeze adds artifacts; the gold set is the union of every freeze, each entry
  records the cumulative list and the previous fingerprint, and earlier entries are never touched.
* **Exposure is judged over the artifact's whole near-duplicate group** (transitive links, cycles and
  several paths included): a model that saw a near-duplicate photograph has seen the artifact. The same
  rule, from the same code (`src/learning/exposure.py`), decides gold scoring, SSL eligibility,
  training eligibility and promotion.
* **The near-duplicate graph is versioned.** Every freeze, dataset build, training run and SSL run
  records the current graph (`duplicate_graphs.jsonl`: fingerprint, links, links added since the
  previous version). Links are never dropped. A link found later appends an `invalidated` event to
  `evaluations.jsonl` for every evaluation made under the older graph (with the gold artifacts that
  are no longer clean); the evaluation itself is not edited, and no clean score is reported until it
  is evaluated again.
* **A freeze is refused** (all reasons listed) for: an unknown artifact id; a missing photograph or
  one that no longer matches its SHA-256; an artifact whose group a dataset version used for
  **training or validation**; an artifact whose group a **supervised** model has seen (its exposure
  manifest) - never acknowledgeable; an artifact linked to one already gold (it is held out with that
  group automatically); any registered model or encoder whose exposure manifest is missing or
  incomplete; and a freezer without `freeze_gold`.
* **Self-supervised exposure.** An artifact whose group only an SSL encoder has seen (unlabelled
  pixels) is refused unless `--acknowledge-encoder-exposure`; the entry records which encoders saw it
  and through which artifacts (`encoder_exposed_acknowledged`, `encoder_exposure_via`).
  **Acknowledgement admits it to the gold partition but never makes it clean:** it is excluded from
  the clean gold result of EVERY model and reported only as a separate `acknowledged_exposure_subset`
  marked `clean: false`. Nothing previously seen is ever declared unseen.
* Gold artifacts are excluded from SSL training, from every active-learning input (pool, rarity
  counts, embeddings, predictions) and from model selection; gold metrics are stored with
  `used_for_selection: false` and computed only on artifacts the model has not seen
  (`clean_unseen_artifacts`, `excluded_exposed_items`).

## Data exposure

Every registered model and encoder records its `data_domain` (`real_archaeological`, `synthetic`,
`mixed`, `unknown`) and its `exposure`: the image ids, artifact ids and dataset version it has seen
(recognisers: their train + validation items plus everything their parent or initialising encoder
saw). A manifest that is missing, malformed (ids not lists of non-empty strings), marked incomplete, or
lists images without artifacts counts as **unknown** exposure, which blocks every gold freeze. A version registered before this was recorded gets it through a `provenance_recorded` event
derived from its own run manifest (`python -m src.learning record-provenance --version V ... --commit`,
which records the manifest's SHA-256); exposure is only ever added.

## Dataset versions

```powershell
python -m src.learning dataset --task glyph            # dry run: what version N+1 would contain
python -m src.learning dataset --task glyph --commit   # write it (identical content -> no new version)
```

Format `learning-dataset-1.2.0` (Phase 10.2) adds `reviewer_provenance`, covered by the fingerprint:
the reviewer registry's chain head and event count when the snapshot was built, and for every label
decision its decision-time `authorization` record. `verify_reviewer_provenance` replays the registry
to each decision's point and confirms the role and permissions; research training refuses a snapshot
whose provenance does not verify, or one built before provenance existed (format 1.1.0).

A version lists each verified item with its label, the decision(s) that made it a label, its
partition, and counts of what was excluded and why (`unreviewed`, `awaiting_expert`, `disputed`,
`unreadable`). It names its parent version, so `new_entries(parent, version)` is exactly what an
incremental update adds.

## Pseudo-labels

Not implemented, deliberately. Dataset versions read **verified statuses only**, so a model output
cannot enter one. If pseudo-labelling is explored it must be a separate quarantined snapshot kind,
evaluated on its own, and never merged into a verified version.

## Queues and backups

Every queue written by `queue` is recorded in the hash-chained `queue_manifests.jsonl` (path,
SHA-256, size, time, queue format, and the prediction / review ledger heads it was built from).
`python -m src.learning integrity-check` reports missing, changed and unmanifested queue files, and
checks every backup under `outputs/backups/` against its `<backup>.manifest.json` (and a legacy
`.sha256` list where one exists). Queues and backups made before Phase 10.2 have no manifest; they are
adopted only by a recorded decision (`adopt-queues`, `backup-manifest`), hashed at adoption - which
attests that they have not changed since, not what they were at creation.

## Current contents (2026-12-15, after the Phase 10 migration; unchanged by Phase 10.1 / 10.2)

Research: **0 verified items**, 70 classical region proposals recorded as `ai_prediction` (34
photographs; recorded before operators were tracked, so L13 cannot apply to them), 0 reviews, no
reviewer registered yet, no dataset version, no gold set. One SSL encoder
(`ssl_encoder-region-v001`), whose provenance was migrated: `real_archaeological`, saw all **34
photographs of the 21 research artifacts** — so any of those artifacts can enter the gold set only
with `--acknowledge-encoder-exposure`, and then never as part of a clean gold result. Because this
activity exists, the registry is started with the recovery procedure, not the ordinary bootstrap. The
3 existing region queues are unmanifested (they predate manifests). Synthetic: produced by the experiments only.
