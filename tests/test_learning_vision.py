"""Phase 3: reproducible OpenCV variants, classical region proposals and geometry correction."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.detection import Region
from src.detection.proposals import (
    ClassicalRegionProposer,
    ProposalConfig,
    deskew,
    estimate_skew,
    propose,
    propose_gray,
    rectify_quad,
)
from src.preprocessing.pipeline import RAW_ROOT, RawImmutabilityError
from src.preprocessing.variants import (
    DEFAULT_VARIANTS,
    VariantError,
    apply_chain,
    chain_digest,
    compare_smoothing,
    make_variants,
    save_variants,
)


def _sherd(seed: int = 0, strokes: bool = True) -> np.ndarray:
    """A textured light surface with a cluster of thin dark incisions (optional)."""
    rng = np.random.default_rng(seed)
    img = (cv2.GaussianBlur(rng.random((400, 600)).astype(np.float32), (0, 0), 3) * 60 + 150).astype(np.uint8)
    if strokes:
        for k in range(6):
            x = 220 + 28 * k
            cv2.line(img, (x, 150), (x + 8, 230), 40, 3)
            cv2.line(img, (x, 190), (x + 18, 190), 40, 3)
    return img


@pytest.fixture
def sherd_file(tmp_path: Path) -> Path:
    p = tmp_path / "sherd.png"
    Image.fromarray(_sherd()).save(p)
    return p


class TestVariants:
    def test_every_default_variant_is_made_and_uint8(self, sherd_file: Path) -> None:
        vs = make_variants(sherd_file, max_side=300)
        assert set(vs.images) == set(DEFAULT_VARIANTS)
        for img in vs.images.values():
            assert img.dtype == np.uint8 and img.shape == vs.shape
        assert vs.scale == pytest.approx(0.5)
        assert set(np.unique(vs.images["strokes_otsu"])) <= {0, 255}

    def test_saving_keeps_the_source_and_versions_by_config(self, sherd_file: Path, tmp_path: Path) -> None:
        before = sherd_file.read_bytes()
        out = save_variants(make_variants(sherd_file), tmp_path / "v")
        out2 = save_variants(make_variants(sherd_file, {"g": [("gaussian", {"sigma": 3.0})]}), tmp_path / "v")
        assert sherd_file.read_bytes() == before
        assert out == out2
        names = sorted(p.name for p in out.glob("*.png"))
        assert len(names) == len(DEFAULT_VARIANTS) + 1
        assert len(list(out.glob("manifest_*.json"))) == 2

    def test_writing_under_raw_is_refused(self, sherd_file: Path) -> None:
        with pytest.raises(RawImmutabilityError):
            save_variants(make_variants(sherd_file), RAW_ROOT / "variants_should_not_exist")
        assert not (RAW_ROOT / "variants_should_not_exist").exists()

    def test_digest_tracks_configuration(self) -> None:
        a = chain_digest([("gaussian", {"sigma": 1.0})], 1600)
        assert a == chain_digest([("gaussian", {"sigma": 1.0})], 1600)
        assert a != chain_digest([("gaussian", {"sigma": 2.0})], 1600)
        assert a != chain_digest([("gaussian", {"sigma": 1.0})], 800)

    def test_unknown_operation_and_bad_params(self) -> None:
        g = _sherd()
        with pytest.raises(VariantError):
            apply_chain(g, [("sharpen_magic", {})])
        with pytest.raises(VariantError):
            apply_chain(g, [("gaussian", {"radius": 3})])

    def test_bilateral_keeps_edges_better_than_gaussian(self) -> None:
        rng = np.random.default_rng(1)
        img = np.full((200, 200), 170, np.uint8)
        img[:, 100:] = 70
        img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
        cmp = compare_smoothing(img, sigma=2.0, sigma_color=60)
        assert cmp["bilateral"]["edge_retention"] > cmp["gaussian"]["edge_retention"]


class TestProposals:
    def test_finds_the_incised_cluster(self, sherd_file: Path) -> None:
        props = propose(sherd_file)
        assert props, "expected at least one proposal on the stroke cluster"
        best = props[0]
        cx, cy = (best.x + best.width / 2) * 600, (best.y + best.height / 2) * 400
        assert 200 < cx < 420 and 130 < cy < 250
        assert all(0 <= p.score <= 1 for p in props)

    def test_plain_surface_gives_nothing_or_weak(self) -> None:
        props = propose_gray(_sherd(strokes=False))
        assert all(p.score < 0.6 for p in props)

    def test_detector_protocol_marks_ai_prediction(self, sherd_file: Path) -> None:
        regions = ClassicalRegionProposer().detect(Image.open(sherd_file))
        assert regions and all(isinstance(r, Region) for r in regions)
        assert all(r.source == "ai_prediction" and not r.is_evidence for r in regions)
        assert "not a probability" in regions[0].note

    def test_max_proposals_and_nms(self, sherd_file: Path) -> None:
        props = propose(sherd_file, ProposalConfig(max_proposals=1))
        assert len(props) <= 1


class TestGeometry:
    def test_rectify_maps_quad_to_rectangle(self) -> None:
        img = np.zeros((200, 200), np.uint8)
        quad = np.array([[50, 40], [150, 60], [150, 120], [50, 140]], np.float32)
        cv2.fillPoly(img, [quad.astype(np.int32)], 255)
        out = rectify_quad(img, quad, (100, 50))
        assert out.shape == (50, 100)
        assert out[5:-5, 5:-5].mean() > 250       # the quad fills the rectified output

    def test_skew_estimate_and_deskew(self) -> None:
        mask = np.zeros((300, 300), np.uint8)
        cv2.line(mask, (50, 150), (250, 150), 1, 5)
        m = cv2.getRotationMatrix2D((150, 150), 12, 1.0)
        rot = cv2.warpAffine(mask, m, (300, 300), flags=cv2.INTER_NEAREST)
        assert abs(abs(estimate_skew(rot)) - 12) < 1.5
        img = rot * 200
        out, ang = deskew(img.astype(np.uint8), rot)
        assert abs(abs(ang) - 12) < 1.5
        assert abs(estimate_skew((out > 100).astype(np.uint8))) < 2.0
        assert estimate_skew(np.zeros((10, 10), np.uint8)) == 0.0
