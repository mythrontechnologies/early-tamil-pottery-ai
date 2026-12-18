import hashlib

import pytest

from src.exploratory.demonstration import (
    DEMO_NOTICE,
    PROVISIONAL_TRANSLATION_NOTICE,
    DemonstrationRefused,
    authorize_demonstration_image,
    provisional_language_output,
    run_demonstration,
)
from src.governance import access

IMAGE = b"separate-demo-image-bytes"


def _confirmed(**overrides):
    values = {"confirms_not_corpus": True, "confirms_not_blind": True,
              "confirms_provider_permission": True}
    values.update(overrides)
    return values


def test_registered_corpus_hash_is_rejected_before_analyzer_runs():
    called = False

    def analyzer(_blob, _provider):
        nonlocal called
        called = True
        return {}

    with pytest.raises(DemonstrationRefused, match="registered research photograph"):
        run_demonstration(IMAGE, provider_name="ollama", corpus_hashes={hashlib.sha256(IMAGE).hexdigest()},
                          analyzer=analyzer, **_confirmed())
    assert not called


def test_missing_consent_is_rejected_before_processing():
    called = False

    def analyzer(_blob, _provider):
        nonlocal called
        called = True
        return {}

    with pytest.raises(DemonstrationRefused, match="Confirm all three"):
        run_demonstration(IMAGE, provider_name="ollama", corpus_hashes=set(), analyzer=analyzer,
                          **_confirmed(confirms_provider_permission=False))
    assert not called


def test_blind_locked_image_is_rejected_even_with_consent():
    digest = hashlib.sha256(IMAGE).hexdigest()
    access.set_exploratory(frozenset({digest}))
    try:
        with pytest.raises(DemonstrationRefused, match="locked for blind"):
            authorize_demonstration_image(IMAGE, corpus_hashes=set(), **_confirmed())
    finally:
        access.set_exploratory(None)


def test_confirmed_unregistered_image_runs_only_selected_provider_and_is_temporary():
    calls = []

    def analyzer(blob, provider_name):
        calls.append((blob, provider_name))
        return {"provider": provider_name, "reading": "[UNCLEAR LETTER]", "alternatives": []}

    output = run_demonstration(IMAGE, provider_name="ollama", corpus_hashes=set(), analyzer=analyzer,
                              **_confirmed())
    assert calls == [(IMAGE, "ollama")]
    assert output["provider"] == "ollama"
    assert output["label"] == DEMO_NOTICE
    assert output["scope"] == "temporary demonstration session only"
    assert output["recognition"]["reading"] == "[UNCLEAR LETTER]"
    assert "file_path" not in output and "annotation_id" not in output


def test_provider_substitution_is_rejected_instead_of_falling_back():
    with pytest.raises(DemonstrationRefused, match="Provider mismatch"):
        run_demonstration(IMAGE, provider_name="ollama", corpus_hashes=set(),
                          analyzer=lambda _blob, _provider: {"provider": "gemini"}, **_confirmed())


def test_demonstration_does_not_touch_authoritative_annotation_or_mapping_stores(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("demonstration accessed an authoritative research store")

    from src.annotation.store import AnnotationStore
    from src.epigraphy.lexicon import Lexicon
    from src.governance.sign_inventory import SignInventory

    monkeypatch.setattr(AnnotationStore, "__init__", forbidden)
    monkeypatch.setattr(Lexicon, "__init__", forbidden)
    monkeypatch.setattr(SignInventory, "__init__", forbidden)
    out = run_demonstration(IMAGE, provider_name="ollama", corpus_hashes=set(),
                            analyzer=lambda _blob, selected: {"provider": selected}, **_confirmed())
    assert out["label"] == DEMO_NOTICE


def test_demonstration_page_does_not_resolve_reviewer_or_annotation_stores(monkeypatch):
    from pathlib import Path

    from streamlit import config
    from streamlit.testing.v1 import AppTest

    from src.exploratory.mode import ENV

    monkeypatch.setenv(ENV, "1")
    config.set_option("server.address", "127.0.0.1")
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "views" / "demo_mode.py"),
                          default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(DEMO_NOTICE in item.value for item in at.warning)
    assert any("Choose a separate image" in item.value for item in at.info)


def test_provisional_translation_surfaces_model_hypotheses_without_requiring_lexicon():
    result = provisional_language_output({
        "signs": [{"index": 1, "status": "clear", "brahmi": "𑀓"},
                  {"index": 2, "status": "uncertain", "brahmi": "𑀦"}],
        "words": [{"word_index": 0, "meaning_ta": "முன்மொழிவு", "meaning_en": "proposal",
                   "reason": "model hypothesis"}],
        "sentence_ta": "முன்மொழிவு", "sentence_en": "proposal",
    })
    assert result["notice"] == PROVISIONAL_TRANSLATION_NOTICE
    assert result["words"][0]["meaning_en"] == "proposal"
    assert result["sentence_ta"] == "முன்மொழிவு"
    assert result["tamil_brahmi_unicode_by_sign"][0]["source"] == "𑀓"
    assert result["tamil_brahmi_unicode_by_sign"][0]["output"]
    assert result["tamil_brahmi_unicode_by_sign"][1]["output"] == ""


def test_provisional_roman_sign_is_never_sent_through_aksharamukha():
    result = provisional_language_output({"signs": [{"index": 1, "status": "clear", "brahmi": "ka"}]})
    sign = result["tamil_brahmi_unicode_by_sign"][0]
    assert sign["output"] == ""
    assert "only Tamil-Brahmi Unicode" in sign["error"]


def test_tissamaharama_publication_match_is_exact_hash_and_provenance_only():
    from src.acquisition.provenance import PROVENANCE_REGISTRY
    from src.dataset.convert import read_jsonl
    from src.exploratory.demonstration import published_tissamaharama_interpretation

    image = (PROVENANCE_REGISTRY.parents[2] / "external" / "supporting_pottery" / "wikimedia_commons" /
             "wmc_88977179_Tamil_Brahmi_potsherd_Tissamaharama.jpg").read_bytes()
    rows = read_jsonl(PROVENANCE_REGISTRY)
    result = published_tissamaharama_interpretation(image, rows)
    assert result is not None
    assert result["proposed_reading"] == "Porati [two symbols] mudri"
    assert result["translation_ta"] == "ஒரு முட்ரி அளவு சுட்ட பயறு"
    assert result["translation_en"] == "One mudri of baked beans"
    assert "96 mudris" in result["interpretive_note"]
    assert result["unicode_transcription"] is None
    assert len(result["alternatives"]) == 3
    assert result["source"]["page"] == "46 (PDF page 47), Figure 1"
    assert published_tissamaharama_interpretation(IMAGE, rows) is None
    assert published_tissamaharama_interpretation(image, []) is None


def test_demo_page_displays_publication_for_verified_uploaded_artifact(monkeypatch):
    from pathlib import Path

    from streamlit import config
    from streamlit.testing.v1 import AppTest

    from src.acquisition.provenance import PROVENANCE_REGISTRY
    from src.exploratory.mode import ENV

    monkeypatch.setenv(ENV, "1")
    config.set_option("server.address", "127.0.0.1")
    image = (PROVENANCE_REGISTRY.parents[2] / "external" / "supporting_pottery" / "wikimedia_commons" /
             "wmc_88977179_Tamil_Brahmi_potsherd_Tissamaharama.jpg").read_bytes()
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "views" / "demo_mode.py"),
                           default_timeout=120).run()
    at.file_uploader(key="demo_upload").upload(
        "wmc_88977179_Tamil_Brahmi_potsherd_Tissamaharama.jpg", image, "image/jpeg").run()
    at.checkbox(key="demo_not_corpus").set_value(True)
    at.checkbox(key="demo_not_blind").set_value(True)
    at.checkbox(key="demo_provider_permission").set_value(True).run()
    rendered = "\n".join([e.value for e in at.markdown] + [e.value for e in at.warning] +
                          [e.value for e in at.caption] + [e.value for e in at.text])
    assert not at.exception, [e.value for e in at.exception]
    assert "PUBLISHED PROVISIONAL INTERPRETATION — NOT A CONSENSUS READING" in rendered
    assert "Porati [two symbols] mudri" in rendered
    assert "ஒரு முட்ரி அளவு சுட்ட பயறு" in rendered
    assert "One mudri of baked beans" in rendered
    assert "PDF page 47" in rendered
