"""Append-only annotation store (``data/metadata/annotations/annotations.jsonl``).

* Records are only ever appended. A revision is a new record with ``supersedes``.
* Every append is chained in ``annotations.jsonl.ledger`` (``src.integrity``); an edited,
  deleted or hand-appended line fails validation (rule N16) and blocks promotion.
* Nothing in ``records.jsonl`` or the acquisition provenance is touched.
* Every append validates the new record **together with** the existing store, so
  cross-record rules (N11 supersession, N12 id uniqueness) see the whole picture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.dataset.convert import read_jsonl
from src.dataset.schema import RESEARCH_RECORDS_PATH
from src.integrity import append_line, verify
from src.learning import LearningError, sha256_json, utc_now

from .model import ANNOTATIONS_PATH
from .validate import AnnotationValidation, Problem, validate_annotations


class AnnotationRejected(ValueError):
    def __init__(self, validation: AnnotationValidation) -> None:
        self.validation = validation
        super().__init__("annotation rejected:\n  - " + "\n  - ".join(map(str, validation.problems)))


def artifact_images(records_path: Path | None = None) -> dict[str, set[str]]:
    """artifact_id -> image_ids, from the research records."""
    path = records_path or RESEARCH_RECORDS_PATH
    out: dict[str, set[str]] = {}
    if path.exists():
        for r in read_jsonl(path):
            out.setdefault(r["artifact_id"], set()).add(r["image_id"])
    return out


@dataclass
class AnnotationStore:
    path: Path = ANNOTATIONS_PATH
    records_path: Path = RESEARCH_RECORDS_PATH
    learning_paths: Any = None                 # registry used for a protected store (default: research)

    def all(self) -> list[dict[str, Any]]:
        from src.governance import access

        if access.withheld(self.path) or not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def for_artifact(self, artifact_id: str) -> list[dict[str, Any]]:
        return [a for a in self.all() if a.get("artifact_id") == artifact_id]

    def current(self, artifact_id: str | None = None) -> list[dict[str, Any]]:
        """Latest record of each revision chain (annotations nobody supersedes)."""
        anns = self.all() if artifact_id is None else self.for_artifact(artifact_id)
        superseded = {a["supersedes"] for a in anns if a.get("supersedes")}
        return [a for a in anns if a["annotation_id"] not in superseded]

    def validate(self, extra: list[dict[str, Any]] | None = None,
                 knowledge_ref_ids: set[str] | None = None,
                 verified_ref_ids: set[str] | None = None) -> AnnotationValidation:
        result = validate_annotations(self.all() + list(extra or []),
                                      artifact_images=artifact_images(self.records_path),
                                      knowledge_ref_ids=knowledge_ref_ids,
                                      verified_ref_ids=verified_ref_ids)
        integrity = verify(self.path)
        result.problems += [Problem("N16", p) for p in integrity.problems]
        return result

    def _authority(self, annotation: dict[str, Any], actor: Any) -> dict[str, Any] | None:
        """Protected store: the annotator is the authenticated reviewer, and the registry (not a form field)
        decides which tier they may record. Returns the decision-time authority to preserve."""
        from src.governance import policy

        if not policy.is_protected(self.path):
            return None
        from src.governance.auth import require_authenticated
        from src.learning import LearningPaths
        from src.learning.reviewers import ReviewerRegistry

        paths = LearningPaths.for_domain("research") if self.learning_paths is None else self.learning_paths
        try:
            authn = require_authenticated(self.path, actor, paths)
            who = str((annotation.get("annotator") or {}).get("annotator_id", ""))
            if who != str(actor):
                raise LearningError("an annotation is recorded only under the signed-in reviewer's own id")
            registry = ReviewerRegistry(paths)
            tier = annotation.get("provenance_type")
            if tier == "ai_prediction":
                raise LearningError("model output is never stored as a reviewer's annotation")
            need = ["accept"]
            if tier == "expert_annotation":
                need.append("verify_training_label")
            if annotation.get("adjudication"):
                need.append("supersede_lower")
            for permission in need:
                registry.require(actor, permission)
            _, authorization = registry.authorization_context(actor)
        except LearningError as exc:
            raise AnnotationRejected(AnnotationValidation([Problem("N17", str(exc))], 1)) from exc
        return {"annotation_id": annotation.get("annotation_id"), "content_sha256": sha256_json(annotation),
                "authentication": authn, "authorization": authorization, "created_utc": utc_now()}

    def append(self, annotation: dict[str, Any], *, knowledge_ref_ids: set[str] | None = None,
               verified_ref_ids: set[str] | None = None, actor: Any = None) -> dict[str, Any]:
        """Validate against the whole store, then append. Raises AnnotationRejected.

        Knowledge-base ids (N10) and registry-verified ids (N14) default to the live ones."""
        if knowledge_ref_ids is None:
            from src.knowledge.base import reference_ids

            knowledge_ref_ids = reference_ids()
        if verified_ref_ids is None:
            from src.knowledge.verification import verified_ref_ids as _verified

            verified_ref_ids = _verified()
        result = self.validate([annotation], knowledge_ref_ids, verified_ref_ids)
        mine = [p for p in result.problems
                if p.annotation_id in (annotation.get("annotation_id"), annotation.get("supersedes"))]
        if mine:
            raise AnnotationRejected(AnnotationValidation(mine, 1))
        authority = self._authority(annotation, actor)
        append_line(self.path, json.dumps(annotation, ensure_ascii=False, sort_keys=True))
        if authority is not None:
            append_line(self.path.with_name(self.path.stem + ".authority.jsonl"),
                        json.dumps(authority, ensure_ascii=False, sort_keys=True))
        return annotation


__all__ = ["AnnotationRejected", "AnnotationStore", "artifact_images"]
