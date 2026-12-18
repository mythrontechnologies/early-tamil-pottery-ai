# Reading Guide — Image Mode and Text Mode

The application's primary interface has two modes and one result layout. Everything else (the
research, annotation, learning and review pages) is in the **Research & Review** menu.

```powershell
streamlit run app/main.py        # opens Image Mode; Text Mode is beside it
```

## The two modes

| | Image Mode (`/`) | Text Mode (`/text`) |
|---|---|---|
| Input | a photograph of an inscription | typed or pasted text: Tamil-Brahmi (Unicode), Tamil script, or a Latin transliteration |
| What runs | standard reading: image validation → SHA-256 identity → evidence-only reading service. Optional exploratory workflow: image/region review → explicitly selected provider (local Ollama or selected cloud provider) → provisional candidates → manual per-sign correction → downloadable evidence JSON. | the linguistic engine only — **no image code is imported** (tested) |
| Section A | the **extracted** reading, always labelled an *AI draft*; a reading a person recorded for a **registered** photograph is shown separately with its source | the text **exactly as entered** |

## The result (both modes)

* **A. Extracted / Supplied text** — exact; a normalised transliteration appears separately, only
  when an approved scheme exists (see below).
* **B. Modern Tamil** and **C. English** — produced only from **approved lexical entries**, word by
  word; every other word is carried as `[UNCERTAIN: …]` or `[UNRESOLVED: …]`. If nothing is
  supported, both say *Not available* and why. A proper name is not translated.
* **D. Uncertainty** — every unclear letter or word, alternative, editorial mark, uncertain or
  unresolved word, and any problem with the input.
* **Evidence for each word** (expandable) — the lexical entry or published reading, its source and
  locator, who approved it, and the reasoning.

States: **Supported** (sufficient reviewed evidence), **Uncertain** (incomplete or ambiguous
evidence), **Unresolved** (no reliable interpretation). Only Supported is presented as established.

## Marking what cannot be read

| Marker | Meaning |
|---|---|
| `[UNCLEAR LETTER]` | a letter that cannot be reliably identified |
| `[UNCLEAR WORD]` | a word that cannot be reliably identified |
| `[ALTERNATIVE: reading A / reading B]` | two or more readings; none is chosen |

Editorial notation from editions — `( )`, `?`, `...`, other `[ ]` — is kept verbatim and flagged as
uncertain; the software does not decide what it means. Malformed markers and unbalanced brackets are
reported, never repaired. An incomplete word is never completed and never looked up.

## Transliteration

The documented default convention is **Mahadevan 2003** (`knowledge/references/references.yaml` R1).
The exact input is always kept; a normalised transliteration is stored separately and names its
scheme. **The scheme's sign table is pending**: the project has not consulted an authorised copy of
R1, so nothing has been entered and normalisation reports *not available*. Each sign entry must cite
R1 with a locator, be verified against the source and be approved by an authorised reviewer
(`knowledge/transliteration/mahadevan_2003.yaml`). The orthographic system (TB-I / TB-II / TB-III)
is recorded only when stated, never inferred; modern Tamil spelling is never imposed. Brahmi Unicode
input is identified by its Unicode character names — characters, not sound values.

## Lexical evidence and licences

Matching is **exact** (no fuzzy, case-folded or modernised match). Evidence comes from:

* the project's own **reviewed lexicon** (`data/metadata/epigraphy/lexicon.jsonl`): registered
  contributors (`propose_lexical_entry`) propose entries in their own words; an authorised reviewer
  (`approve_lexical_entry` — withheld by default, to be granted to a Tamil historical linguist or
  epigraphist) approves or rejects; nobody reviews their own proposal; every entry keeps provenance,
  source, locator, licence, period and review status; only approved, current entries are evidence;
* **published readings** in `knowledge/inscriptions/published_readings.yaml` (as printed,
  transcribed but unverified) — at most *Uncertain*.

Source policy (`src/epigraphy/sources.py`, decided by the project lead on 2026-12-16):

| Source | Allowed use |
|---|---|
| Tamil Lexicon (University of Madras; DSAL, University of Chicago) — CC BY-NC-ND 2.0 as stated | consultation and citation only; no bulk ingestion, redistribution or bundled derivative; written permission for deeper integration |
| Tamilex (University of Hamburg) | citation only until reuse terms are confirmed; no bulk ingestion |
| Mahadevan 2003 (R1) and every other reference in `references.yaml` | citation only; no bulk extraction |
| `project_authored` | entries written by contributors from independently authored, properly sourced material |
| `permission_cleared` | material used under a written permission (named on the entry) |

Citation-only sources refuse `verbatim_from_source`, refuse bulk import, and fix the licence label.

## Collaborative review (Research & Review → Inscription review)

Registered reviewers propose complete readings (kept exactly) or grapheme corrections, comment with
references, and record agreement or disagreement; an authorised reviewer (`supersede_lower`) resolves
— accepting one proposal or recording that the inscription remains unresolved. Nobody resolves in
favour of their own proposal; a later resolution needs equal or higher authority; every event is
kept in a hash-chained ledger with the reviewer's decision-time authority. An AI draft never becomes
an accepted reading by itself. Identity is **selected, not authenticated**; qualifications are
self-declared.

## What it cannot do yet (honestly)

* **No real reading from photographs.** There are 0 expert-verified signs, so no recogniser can be
  trained or promoted; Image Mode says so. Grapheme regions come only from character regions a person
  marked on a registered photograph (no validated automatic segmenter exists); reading order is
  assumed left to right and flagged.
* **No translation of most texts.** The reviewed lexicon is empty; the four published readings are
  transcribed but unverified. Text Mode therefore answers *Unresolved* (or *Uncertain*, for a
  published reading) — correctly.
* **Word-by-word only.** B and C concatenate approved glosses; no grammar or free composition.
* **No benchmark.** CER / WER (`src/epigraphy/scoring.py`) are scored only against expert-resolved
  readings of frozen gold artifacts; none exist, so evaluation is BLOCKED.

## Optional local-model demonstrator and manual transcription

Image Mode's exploratory workflow is separate from the evidence-only reading service. It can send a
selected image/region to the explicitly selected provider. Ollama uses only the configured loopback
endpoint and never falls back to Gemini or Anthropic. Its answers, crops and candidates are provisional
machine observations. Blind-review locks are checked before any model call. The contextual pass and
crop-sheet cross-check preserve alternatives and disagreements; a human can adjust crop boundaries and
correct each sign. The report keeps the original machine reading alongside the session's corrected
transcription. A manually entered sign value is not automatic OCR or expert approval.

The separate **Demonstration Image** page accepts uploads only. It checks the image SHA-256 against
the research corpus hash index and the blind-review lock before decoding. Users must confirm the image
is not corpus material, is not under blind assessment, and may be sent to the selected provider. If
the corpus index or blind-lock state cannot be verified, the page refuses processing. It does not
resolve reviewer identity or load annotations, sign inventories, approved readings, or lexical stores.
Results remain in temporary session state with the label
`DEMONSTRATION OUTPUT — NOT EXPERT VERIFIED — NOT RESEARCH EVIDENCE`.

Text Mode preserves the exact supplied transcription and shows uncertainty markers. An optional
Aksharamukha conversion accepts only complete Tamil-Brahmi Unicode text after the user confirms it is
user-supplied or verified. The Tamil script output is separate from the source transcription; this is
script conversion, not transcription, translation, or evidence of a sign's reading. The Tamil meaning
and English gloss lines show reviewed lexical evidence only; otherwise they say UNRESOLVED. User and
machine proposals remain in a separately labelled provisional section. See
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for the package API and license metadata.
