"""T6 - grapheme recognition and sequence assembly for Image Mode.

The recogniser here is trained on the procedural test glyphs of test_learning_models (bar / dash / ring),
not on Tamil-Brahmi: it tests the WIRING (regions -> crops -> promoted model -> candidates -> assembled
reading with abstentions as [UNCLEAR LETTER]), never archaeological performance."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.epigraphy.segmentation as S
from src.epigraphy.model import grapheme_problems
from src.epigraphy.recognition import NO_MODEL, extract_reading
from src.epigraphy.transcription import UNCLEAR_LETTER, parse
from src.learning import LearningPaths


def _item(i: int, x: float) -> SimpleNamespace:
    return SimpleNamespace(item_id=f"it{i}", image_id="img1", artifact_id="A1",
                           region={"x": x, "y": 0.1, "width": 0.1, "height": 0.5})


class TestAssembly:
    def test_candidates_order_abstention_and_alternatives(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.learning.recognition as R

        preds = iter([
            {"top_k": [{"label": "ka", "score": 0.95}, {"label": "ta", "score": 0.03}], "abstained": False},
            {"top_k": [{"label": "ṉa", "score": 0.48}, {"label": "ṇa", "score": 0.41}], "abstained": False},
            {"top_k": [{"label": "pa", "score": 0.30}, {"label": "va", "score": 0.20}], "abstained": True},
        ])
        monkeypatch.setattr(R, "load_recognizer", lambda path, fp=None: SimpleNamespace(meta={"input_px": 32},
                                                                                       calibrated=False))
        monkeypatch.setattr(R, "predict", lambda bundle, crops, **kw: [next(preds) for _ in range(len(crops))])
        items = [_item(2, 0.7), _item(0, 0.1), _item(1, 0.4)]              # given out of order
        gs = S.classify(np.zeros((60, 200), np.uint8), items, {"weights": "w.pt", "fingerprint": "f",
                                                                "version_id": "recognizer-glyph-v001"},
                        LearningPaths.for_domain("research", Path("unused")))
        assert [g["grapheme_id"] for g in gs] == ["g_it0", "g_it1", "g_it2"]          # left to right
        assert [g["uncertainty"] for g in gs] == ["clear", "alternative", "unclear"]
        assert all(g["provenance"] == "ai_prediction" and g["score_kind"] == "uncalibrated_softmax" for g in gs)
        assert all(grapheme_problems(g) == [] for g in gs)
        from src.epigraphy.transcription import from_graphemes

        text = from_graphemes(gs)
        assert text == f"ka[ALTERNATIVE: ṉa / ṇa]{UNCLEAR_LETTER}" and "pa" not in text
        assert gs[2]["candidates"][0]["sign"] == "pa"                      # kept internally, not shown as read

    def test_an_unregistered_upload_has_no_grapheme_regions(self) -> None:
        r = S.graphemes_from_image(b"x", {"image": {"sha256": "0" * 64, "registered": False}},
                                   {"version_id": "m", "weights": "w", "fingerprint": "f"})
        assert r["text"] is None and r["reason"] == S.NO_REGIONS

    def test_no_promoted_model_means_nothing_is_extracted(self, tmp_path: Path) -> None:
        lp = LearningPaths.for_domain("research", tmp_path / "learn")
        assert extract_reading(b"x", {"image": {}}, lp)["reason"] == NO_MODEL

    def test_a_synthetic_model_is_never_used_on_a_photograph(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="never a synthetic model"):
            extract_reading(b"x", {"image": {}}, LearningPaths.for_domain("synthetic", tmp_path / "s"))


def test_end_to_end_with_a_promoted_recogniser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_learning_models import FAST, _catalog, _corpus, _expert_label, _research

    from src.learning.datasets import build_snapshot, save_snapshot
    from src.learning.incremental import train_version, verify_evaluation
    from src.learning.registry import Registry

    paths = _research(tmp_path / "learn")
    items, truth = _corpus(tmp_path, ["bar", "dash", "ring"], 40, seed=5)
    _expert_label(paths, items, truth, sorted(items))
    save_snapshot(paths, build_snapshot(paths, "glyph", items, _catalog(paths, items).status, val_fraction=0.25, seed=3))
    v = train_version(paths, items, "glyph", rcfg=FAST, operator="op1")
    assert v["status"] == "registered" and v["gate"]["passed"], v["gate"]
    verify_evaluation(paths, items, v["version_id"], by="pi")
    Registry(paths).promote(v["version_id"], approver="pi")
    one = sorted({it.image_path for it in items.values()})[0]
    regions = [it for it in items.values() if it.image_path == one]
    monkeypatch.setattr(S, "grapheme_regions", lambda sha, p=None: regions)   # human-marked character regions
    blob = Path(one).read_bytes()
    r = extract_reading(blob, {"image": {"sha256": regions[0].image_sha256, "registered": True}}, paths)
    assert r["model"] == v["version_id"] and r["reason"] == S.ORDER_NOTE and len(r["graphemes"]) == len(regions)
    p = parse(r["text"])
    assert p.problems == [] and p.original == r["text"]
    signs_or_marks = [t for t in p.tokens if t.kind in ("sign", "unclear_letter", "alternative")]
    assert len(signs_or_marks) > 0 and all(g["candidates"] for g in r["graphemes"])
    classes = {"bar", "dash", "ring"}
    assert all(c["sign"] in classes for g in r["graphemes"] for c in g["candidates"])


class TestScoring:
    def test_markers_count_as_one_unread_position(self) -> None:
        from src.epigraphy.scoring import UNREAD, marker_symbols

        assert marker_symbols("ka[UNCLEAR LETTER]ṉ [ALTERNATIVE: a / b]") == f"ka{UNREAD}ṉ {UNREAD}"
        assert marker_symbols("kaṉ") == "kaṉ"

    def test_blocked_without_resolved_gold_references(self, tmp_path: Path) -> None:
        from test_learning_integrity import _registry

        from src.epigraphy.scoring import score_readings

        lp = LearningPaths.for_domain("research", tmp_path / "learn")
        _registry(lp)
        rep = score_readings(lp, {"ins_A1_01": "ka"})
        assert rep["status"] == "BLOCKED" and rep["references"] == 0 and rep["ignored_not_gold_or_unresolved"] == ["ins_A1_01"]

    def test_only_resolved_readings_of_gold_artifacts_are_references(self, tmp_path: Path) -> None:
        from test_learning_integrity import _corpus, _registry

        from src.epigraphy.lexicon import EpigraphyPaths
        from src.epigraphy.model import inscription_id
        from src.epigraphy.review import InscriptionReviews
        from src.epigraphy.scoring import gold_references, score_readings
        from src.learning.datasets import freeze_gold_test

        lp = LearningPaths.for_domain("research", tmp_path / "learn")
        _registry(lp)
        _, _, idx = _corpus(tmp_path, ["bar"], 3)
        gold, other, unresolved = sorted(idx)
        freeze_gold_test(lp, "glyph", [gold, unresolved], frozen_by="pi", reason="held out", index=idx, links=[])
        rev = InscriptionReviews(EpigraphyPaths(lp))
        for art in (gold, other, unresolved):
            pid = rev.propose_reading(inscription_id(art), "kaṉ", by="ann")["proposal_id"]
            if art != unresolved:
                rev.resolve(inscription_id(art), by="e1", reason="checked", accepted_proposal=pid)
        assert gold_references(lp) == {inscription_id(gold): "kaṉ"}          # not the non-gold, not the unresolved
        rep = score_readings(lp, {inscription_id(gold): "ka[UNCLEAR LETTER]", inscription_id(other): "kaṉ"})
        assert rep["scored"] == 1 and rep["references"] == 1 and inscription_id(other) in rep["ignored_not_gold_or_unresolved"]
        assert rep["status"] != "BLOCKED"
