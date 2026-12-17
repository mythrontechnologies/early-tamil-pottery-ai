"""Training readiness in counts: what verified material exists and what blocks training. It reports; it never
trains, splits research data or lifts a gate (src.dataset.readiness and src.learning remain the gates).

    python -m src.workbench.readiness
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from src.annotation.store import AnnotationStore
from src.dataset.convert import read_jsonl
from src.dataset.readiness import evaluate
from src.dataset.schema import RESEARCH_RECORDS_PATH
from src.epigraphy.lexicon import EpigraphyPaths

from .marks import Marks

MIN_PAIRED = 30      # below this the project treats agreement statistics as not interpretable


def site_holdout(records: list[dict[str, Any]], test_sites: set[str]) -> dict[str, list[str]]:
    """Artifact ids by partition with WHOLE sites held out. An artifact with no site, or recorded under several,
    goes in neither side (``unassigned``), so neither an artifact nor a site can leak across."""
    sites: dict[str, set[str]] = defaultdict(set)
    for r in records:
        sites[r["artifact_id"]].add(str(r.get("site") or "unknown"))
    out: dict[str, list[str]] = {"train": [], "test": [], "unassigned": []}
    for artifact, found in sorted(sites.items()):
        part = ("unassigned" if len(found) != 1 or found == {"unknown"}
                else "test" if found <= test_sites else "train")
        out[part].append(artifact)
    return out


def report(epigraphy: EpigraphyPaths | None = None) -> dict[str, Any]:
    epigraphy = epigraphy or EpigraphyPaths.research()
    records = read_jsonl(RESEARCH_RECORDS_PATH) if RESEARCH_RECORDS_PATH.exists() else []
    annotations = [a for a in AnnotationStore().current() if a["provenance_type"] != "ai_prediction"]
    annotators: dict[str, set[str]] = defaultdict(set)
    for a in annotations:
        annotators[a["artifact_id"]].add(a["annotator"]["annotator_id"])
    marks, _ = Marks._fold(Marks(epigraphy).events())
    live = [m for m in marks.values() if not m["superseded_by"] and m["status"] == "expert_confirmed"]
    paired = sum(len(v) >= 2 for v in annotators.values())
    labelled = [r for r in records if r.get("label_source") == "expert_annotation"]
    gates = evaluate()
    sites = sorted({str(r.get("site") or "unknown") for r in labelled})
    blockers = [f"{g['id']}: {g['title']}" for g in gates.gates if not g['passed']]
    if not any(m["kind"] == "sign" for m in live):
        blockers.append("no sign mark has been confirmed by a second, qualified person")
    if len(sites) < 2:
        blockers.append("verified artifacts cover fewer than two sites: no site-independent test is possible")
    return {
        "verified_artifacts": len({r["artifact_id"] for r in labelled}),
        "expert_confirmed_sign_marks": sum(m["kind"] == "sign" for m in live),
        "expert_confirmed_regions": sum(m["kind"] == "inscription_region" for m in live),
        "human_annotations": len(annotations),
        "independently_double_annotated_artifacts": paired,
        "inter_annotator_agreement": ("not computable: fewer than "
                                      f"{MIN_PAIRED} independently paired artifacts" if paired < MIN_PAIRED else
                                      "run: python -m src.annotation disagreement"),
        "verified_sites": sites,
        "independent_test_data": "a verified artifact-level split" if any(
            g["id"] == "G11" and bool(g["passed"]) for g in gates.gates) else "none",
        "training_ready": gates.training_ready and not blockers,
        "blockers": blockers,
    }


if __name__ == "__main__":
    from src.console import utf8_console

    utf8_console()
    print(json.dumps(report(), indent=2, ensure_ascii=False))
