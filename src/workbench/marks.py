"""Region and sign marks: an append-only, hash-chained ledger (``epigraphy/region_marks.jsonl``).

Statuses are kept apart and never converted into one another without a named act:

* ``machine_proposed``  - a method suggested it (method, version, parameters, score are kept)
* ``human_marked``      - a registered person drew or accepted it
* ``expert_confirmed``  - a DIFFERENT person holding ``verify_training_label`` confirmed a human mark
* ``rejected``          - a person rejected it (the record stays)

A mark is bound to the SHA-256 of a REGISTERED research photograph. A correction (resize, split, merge) is a new
mark that ``supersedes`` earlier ones; nothing is edited or deleted. A confirmed region is not a training label
and never changes records.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.epigraphy.lexicon import EpigraphyPaths
from src.governance import access
from src.integrity import IntegrityError, append_line, locked, read_consistent
from src.learning import LearningError, utc_now
from src.learning.ledger import new_id

SCHEMA_VERSION = "1.0.0"
KINDS = ("inscription_region", "sign")
ORIGINS = ("machine_proposed", "human")
CONDITIONS = ("intact", "damaged", "incomplete", "overlapping", "touching")
CERTAINTY = ("clear", "alternative", "unclear")


class MarkError(LearningError):
    """A mark was refused."""


def _box(box: dict[str, Any]) -> dict[str, float]:
    try:
        b = {k: round(float(box[k]), 6) for k in ("x", "y", "width", "height")}
    except (KeyError, TypeError, ValueError) as exc:
        raise MarkError(f"a box needs numeric x, y, width, height: {box}") from exc
    if not (b["x"] >= 0 and b["y"] >= 0 and b["width"] > 0 and b["height"] > 0
            and b["x"] + b["width"] <= 1 + 1e-6 and b["y"] + b["height"] <= 1 + 1e-6):
        raise MarkError(f"the box is empty or outside the image: {b}")
    return b


class Marks:
    def __init__(self, paths: EpigraphyPaths) -> None:
        self.paths = paths

    @property
    def path(self) -> Path:
        return Path(self.paths.ledgers) / "region_marks.jsonl"

    def _rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            return [json.loads(x) for x in read_consistent(self.path)]
        except IntegrityError as exc:
            raise MarkError(f"the region-mark ledger does not verify: {exc}") from exc

    def events(self) -> list[dict[str, Any]]:
        return [] if access.withheld(self.path) else self._rows()

    @staticmethod
    def _fold(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
        marks: dict[str, dict[str, Any]] = {}
        orders: dict[str, list[str]] = {}
        for e in rows:
            if e["event"] == "marked":
                status = "machine_proposed" if e["origin"] == "machine_proposed" else "human_marked"
                marks[e["mark_id"]] = {**e, "status": status, "superseded_by": None}
                for old in e.get("supersedes") or []:
                    if old in marks:
                        marks[old]["superseded_by"] = e["mark_id"]
            elif e["event"] in ("confirmed", "rejected") and e["mark_id"] in marks:
                marks[e["mark_id"]]["status"] = "expert_confirmed" if e["event"] == "confirmed" else "rejected"
                marks[e["mark_id"]]["decided_by"] = e["by"]
            elif e["event"] == "order_set":
                orders[e["region_id"]] = list(e["order"])
        return marks, orders

    def current(self, image_sha256: str, *, kind: str | None = None) -> list[dict[str, Any]]:
        """Marks of one photograph that nothing supersedes (rejected ones included, labelled)."""
        marks, _ = self._fold(self.events())
        return [m for m in marks.values() if m["image_sha256"] == image_sha256 and not m["superseded_by"]
                and (kind is None or m["kind"] == kind)]

    def signs_in_order(self, image_sha256: str) -> list[dict[str, Any]]:
        """Human / expert sign marks in the recorded reading order. Signs without a recorded order follow in a
        position-based proposal and are flagged ``order_recorded: False``."""
        from .segmentation import order_boxes

        marks, orders = self._fold(self.events())
        signs = [m for m in marks.values() if m["image_sha256"] == image_sha256 and m["kind"] == "sign"
                 and not m["superseded_by"] and m["status"] in ("human_marked", "expert_confirmed")]
        rank = {mid: i for order in orders.values() for i, mid in enumerate(order)}
        regions = list(orders)
        done = sorted((m for m in signs if m["mark_id"] in rank),
                      key=lambda m: (regions.index(m["parent"]) if m.get("parent") in regions else len(regions),
                                     rank[m["mark_id"]]))
        rest = order_boxes([m for m in signs if m["mark_id"] not in rank], key=lambda m: m["box"])
        return [{**m, "order_recorded": True} for m in done] + [{**m, "order_recorded": False} for m in rest]

    # ---------------------------------------------------------------------------------- writes
    def _authorise(self, by: Any, permission: str) -> dict[str, Any]:
        from src.learning.reviewers import ReviewerRegistry

        if self.paths.learning.domain != "research":
            raise MarkError("marks are research material")
        reg = ReviewerRegistry(self.paths.learning)
        reg.require(by, permission)          # protected store: authenticated session, registered, permitted
        _, auth = reg.authorization_context(by)
        return dict(auth or {})

    def _append(self, event: str, by: Any, auth: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        rec = {"mark_schema_version": SCHEMA_VERSION, "event": event, "event_id": new_id("mev"), "by": str(by),
               "authorization": auth, "created_utc": utc_now(), **body}
        append_line(self.path, json.dumps(rec, ensure_ascii=False, sort_keys=True))
        return rec

    def _locked(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return locked(self.path)

    def mark(self, *, by: Any, image: dict[str, str], kind: str, box: dict[str, Any], origin: str = "human",
             method: dict[str, Any] | None = None, parent: str | None = None, condition: str = "intact",
             signs: list[str] | None = None, certainty: str = "unclear", note: str = "",
             supersedes: list[str] | None = None) -> dict[str, Any]:
        """``image``: {sha256, image_id, artifact_id} of a registered photograph."""
        if kind not in KINDS or origin not in ORIGINS or condition not in CONDITIONS or certainty not in CERTAINTY:
            raise MarkError("unknown kind, origin, condition or certainty")
        if not all(image.get(k) for k in ("sha256", "image_id", "artifact_id")):
            raise MarkError("only a registered research photograph can carry recorded marks")
        if origin == "machine_proposed" and not (method or {}).get("name"):
            raise MarkError("a machine proposal records the method that made it")
        signs = [s.strip() for s in signs or [] if s.strip()]
        if kind != "sign":
            if signs:
                raise MarkError("only a sign mark carries a sign reading")
        elif certainty == "clear" and len(signs) != 1:
            raise MarkError("a clear sign names exactly one reading")
        elif certainty == "alternative" and len(signs) < 2:
            raise MarkError("alternatives name at least two readings")
        with self._locked():
            auth = self._authorise(by, "correct")
            marks, _ = self._fold(self._rows())
            for ref in [*(supersedes or []), *([parent] if parent else [])]:
                if ref not in marks or marks[ref]["image_sha256"] != image["sha256"]:
                    raise MarkError(f"{ref!r} is not a mark of this photograph")
            for old in supersedes or []:
                if marks[old]["superseded_by"]:
                    raise MarkError(f"{old!r} was already replaced; amend the current mark")
                if marks[old]["status"] == "expert_confirmed":      # undoing a confirmation needs its authority
                    self._authorise(by, "verify_training_label")
            return self._append("marked", by, auth, {
                "mark_id": new_id("mark"), "image_sha256": image["sha256"], "image_id": image["image_id"],
                "artifact_id": image["artifact_id"], "kind": kind, "box": _box(box), "origin": origin,
                "method": method, "parent": parent, "condition": condition, "signs": signs,
                "certainty": certainty, "note": note.strip(), "supersedes": list(supersedes or [])})

    def _decide(self, event: str, mark_id: str, by: Any, reason: str, permission: str) -> dict[str, Any]:
        if not reason.strip():
            raise MarkError("a decision states its reason")
        with self._locked():
            auth = self._authorise(by, permission)
            marks, _ = self._fold(self._rows())
            m = marks.get(mark_id)
            if m is None or m["superseded_by"] or m["status"] == "rejected":
                raise MarkError(f"{mark_id!r} is not an open mark")
            if event == "rejected" and m["status"] == "expert_confirmed":
                auth = self._authorise(by, "verify_training_label")
            if event == "confirmed":
                if m["status"] != "human_marked":
                    raise MarkError("only a human mark can be confirmed (accept a proposal as your own mark first)")
                if m["by"] == str(by):
                    raise MarkError("a mark is confirmed by a different person from the one who made it")
            return self._append(event, by, auth, {"mark_id": mark_id, "reason": reason.strip()})

    def confirm(self, mark_id: str, *, by: Any, reason: str) -> dict[str, Any]:
        return self._decide("confirmed", mark_id, by, reason, "verify_training_label")

    def reject(self, mark_id: str, *, by: Any, reason: str) -> dict[str, Any]:
        return self._decide("rejected", mark_id, by, reason, "correct")

    def set_order(self, region_id: str, order: list[str], *, by: Any, reason: str = "") -> dict[str, Any]:
        """The reading order of the signs of one region. Earlier orders stay in the ledger."""
        with self._locked():
            auth = self._authorise(by, "correct")
            marks, _ = self._fold(self._rows())
            signs = {m for m, v in marks.items() if v.get("parent") == region_id and v["kind"] == "sign"
                     and not v["superseded_by"] and v["status"] != "rejected"}
            if not signs or sorted(order) != sorted(signs):
                raise MarkError("the order must list every open sign of the region exactly once")
            return self._append("order_set", by, auth, {"region_id": region_id, "order": list(order),
                                                        "reason": reason.strip()})


def assemble(signs: list[dict[str, Any]]) -> str:
    """Signs (in reading order) -> a diplomatic transcription; unclear stays ``[UNCLEAR LETTER]``."""
    from src.epigraphy.transcription import from_graphemes

    return from_graphemes([{"position": i, "uncertainty": s.get("certainty", "unclear"),
                            "candidates": [{"sign": x} for x in s.get("signs") or []]}
                           for i, s in enumerate(signs)])


__all__ = ["CERTAINTY", "CONDITIONS", "KINDS", "MarkError", "Marks", "assemble"]
