"""Temporary recognition demonstration for a separately uploaded, non-corpus image."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui.components import footer
from ui.demo_boot import boot_demo
from ui.reading_result import reading_header

from src.acquisition.provenance import PROVENANCE_REGISTRY
from src.dataset.convert import ConversionError, read_jsonl
from src.dataset.schema import RESEARCH_RECORDS_PATH
from src.exploratory import recognise as rec
from src.exploratory.demonstration import (
    DEMO_NOTICE,
    PROVISIONAL_TRANSLATION_NOTICE,
    DemonstrationRefused,
    provisional_language_output,
    published_tissamaharama_interpretation,
    run_demonstration,
)
from src.governance import access
from src.workbench import images as wb
from src.workbench import segmentation as seg

ready = boot_demo()
reading_header("Demonstration Image", "Temporary AI demonstration for a separate, unregistered photograph. "
                                   "This page does not load reviewer identity, annotations, lexicons, or sign inventories.")
st.warning(DEMO_NOTICE)
st.caption("This isolated workflow checks the read-only corpus hash allowlist and blind-review lock. "
           "Results remain in this browser session and are not research evidence.")
if not ready:
    st.error("Demonstration is unavailable: enable local exploratory mode and bind Streamlit to loopback. "
             "Blind-review lock status could not be verified, so no image can be processed.")
    st.stop()

upload = st.file_uploader("Upload a demonstration photograph (never select it from the research corpus)",
                          type=["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"], key="demo_upload")
if upload is None:
    st.info("Choose a separate image file to continue.")
    footer()
    st.stop()

blob = upload.getvalue()
sha = hashlib.sha256(blob).hexdigest()
try:
    if not RESEARCH_RECORDS_PATH.is_file():
        raise OSError("the protected corpus hash index is missing")
    corpus_records = read_jsonl(RESEARCH_RECORDS_PATH)
    corpus_hashes = {str(row.get("image_sha256", "")).lower() for row in corpus_records}
except (OSError, ConversionError) as exc:
    st.error(f"Cannot verify protected research image hashes; refusing the demonstration: {exc}")
    st.stop()

if sha.lower() in corpus_hashes:
    st.error("This upload matches a registered research photograph. Use protected Image Mode; "
             "the demonstration path refuses it.")
    st.stop()
if access.blind_locked(sha):
    st.error(access.LOCKED_REASON)
    st.stop()

provider_options = ["ollama", "gemini", "anthropic"]
configured = rec.selected_provider_name()
provider_name = st.selectbox("Selected AI provider", provider_options,
                             index=provider_options.index(configured) if configured in provider_options else 0,
                             format_func=lambda p: {"ollama": "Ollama — local", "gemini": "Gemini — cloud",
                                                    "anthropic": "Anthropic — cloud"}[p], key="demo_provider")
provider_label = rec.provider_display_name(provider_name)
confirm_corpus = st.checkbox("I confirm this file is not part of the registered research corpus.", key="demo_not_corpus")
confirm_blind = st.checkbox("I confirm this file is not under blind assessment.", key="demo_not_blind")
confirm_provider = st.checkbox(f"I have permission to submit this image to {provider_label} ({provider_name}).",
                               key="demo_provider_permission")
confirmed = confirm_corpus and confirm_blind and confirm_provider
if not confirmed:
    st.info("Confirm all three statements before the image is decoded, segmented, or sent to a provider.")
    footer()
    st.stop()

try:
    authorized_sha = run_demonstration(
        blob, provider_name=provider_name, corpus_hashes=corpus_hashes,
        confirms_not_corpus=confirm_corpus, confirms_not_blind=confirm_blind,
        confirms_provider_permission=confirm_provider, analyzer=lambda _blob, _provider: {},
    )["image_sha256"]
    image = wb.ingest(blob)
except (DemonstrationRefused, wb.ImageRefused, access.Withheld) as exc:
    st.error(f"Demonstration refused: {exc}")
    st.stop()
except (OSError, ValueError) as exc:
    st.error(f"The image could not be read: {exc}")
    st.stop()

st.image(image.rgb, caption=f"Demonstration upload · SHA-256 {authorized_sha}", width="content")
try:
    provenance_rows = read_jsonl(PROVENANCE_REGISTRY)
    published = published_tissamaharama_interpretation(blob, provenance_rows)
except (OSError, ConversionError):
    published = None
if published:
    st.warning(published["label"])
    st.markdown("### Source-retrieved published interpretation")
    st.caption(f"{published['collection_scope']} Retrieved by exact image hash and provenance; "
               "independent of live AI image recognition.")
    st.markdown(f"**Published proposed reading:** `{published['proposed_reading']}`")
    st.markdown(f"**Tamil explanation:** {published['translation_ta']}")
    st.markdown(f"**Published English translation:** {published['translation_en']}")
    st.write(published["interpretive_note"])
    st.caption(published["unicode_note"])
    source = published["source"]
    st.markdown(f"**Reference:** {source['author']}, *{source['title']}*, {source['publication']}, "
                f"{source['page']}. [Open source PDF]({source['url']}).")
    st.markdown("**Alternative scholarly interpretations**")
    for alternative in published["alternatives"]:
        st.markdown(f"- **{alternative['author']}** — *{alternative['reading']}*: {alternative['interpretation']}. "
                    f"[{alternative['citation']}]({alternative['url']})")
st.subheader("Choose the inscription region")
c1, c2 = st.columns(2)
x0, x1 = c1.slider("Left and right (%)", 0.0, 100.0, (0.0, 100.0), 0.5, key="demo_region_x")
y0, y1 = c2.slider("Top and bottom (%)", 0.0, 100.0, (0.0, 100.0), 0.5, key="demo_region_y")
box = {"x": x0 / 100, "y": y0 / 100, "width": max(x1 - x0, 0.5) / 100, "height": max(y1 - y0, 0.5) / 100}
region = wb.crop_box(np.asarray(image.rgb), box)
gray = np.asarray(Image.fromarray(region).convert("L"))
view_options = ["grayscale", "clahe", "adaptive", "sharpen"]
view = st.selectbox("Recognition view (original crop is always retained)", view_options, key="demo_view")
enhanced, _ = wb.variant(gray, view)
st.image([region, enhanced], caption=["Original inscription crop", f"Recognition view · {view}"], width=320)
proposal = seg.refine_signs(gray, polarity="dark", image_sha256=authorized_sha)
boxes = [item["box"] for item in proposal["boxes"]]
st.caption(f"OpenCV sign proposals: {len(boxes)}. These are unverified regions, not confirmed characters.")

reason = rec.unavailable_reason(provider_name)
model = rec.configured_model_id(provider_name)
provider = rec.configured_provider(provider_name) if not reason else None
st.write(f"Provider: **{provider_label}** · model: `{model}` · status: **{'READY' if provider else 'UNAVAILABLE'}**")
if reason:
    st.error(reason)

if st.button("Run demonstration recognition", type="primary", disabled=provider is None,
              key="demo_run") and provider is not None:
    if access.blind_locked(authorized_sha):
        st.error(access.LOCKED_REASON)
    else:
        try:
            active_provider = provider
            views = rec.Views(Image.fromarray(region), enhanced, enhanced_name=view, opencv_signs=boxes)

            def analyze_with_selected_provider(_blob: bytes, chosen_provider: str) -> dict[str, Any]:
                if chosen_provider != provider_name:
                    raise DemonstrationRefused("Provider substitution refused.")
                return {**rec.recognise(views, active_provider, image_sha256=authorized_sha),
                        "provider": provider_name}

            result = run_demonstration(
                blob, provider_name=provider_name, corpus_hashes=corpus_hashes,
                confirms_not_corpus=confirm_corpus, confirms_not_blind=confirm_blind,
                confirms_provider_permission=confirm_provider, analyzer=analyze_with_selected_provider,
            )
            st.session_state.setdefault("demo_results", {})[authorized_sha] = result
        except (DemonstrationRefused, rec.RecognitionError, access.Withheld) as exc:
            st.error(f"No demonstration reading [{getattr(exc, 'code', 'REFUSED')}]: {exc}")

result = st.session_state.get("demo_results", {}).get(authorized_sha)
if result:
    st.warning(result["label"])
    recognition: dict[str, Any] = result["recognition"]
    st.markdown("**Contextual machine output (unverified)**")
    st.code(recognition.get("provisional_sequence") or "[NO READING RETURNED]", language=None)
    st.write(f"Script candidate: {recognition['script']} · model: `{recognition['model']}` · "
             f"{recognition['uncertainty']['unreadable']} unclear sign(s)")
    if recognition["signs"]:
        st.markdown("**Individual sign crops and alternatives**")
        for sign in recognition["signs"]:
            st.image(base64.b64decode(sign["crop_png_base64"]), caption=f"Sign {sign['index']} · "
                     f"{sign['status']} · {sign['value'] or 'UNKNOWN'} · alternatives: "
                     f"{', '.join(sign['candidates']) or 'none'}")
    language = provisional_language_output(recognition)
    st.warning(PROVISIONAL_TRANSLATION_NOTICE)
    st.markdown("**A. Extracted inscription**")
    st.write("Character readings and alternatives above are AI proposals from the image, not approved readings.")
    st.markdown("**B. Modern Tamil script · Aksharamukha**")
    st.caption("Original Tamil-Brahmi Unicode and converted Tamil remain separate. Only clear, valid Unicode signs are converted.")
    for converted in language["tamil_brahmi_unicode_by_sign"]:
        if converted["output"]:
            st.write(f"Sign {converted['index']}: `{converted['source']}` → {converted['output']}")
        elif converted["error"]:
            st.caption(f"Sign {converted['index']} not converted: {converted['error']}")
        else:
            st.caption(f"Sign {converted['index']} remains unconverted ({converted['status']}).")
    st.markdown("**C. Tamil interpretation · provisional model hypothesis**")
    if language["words"]:
        for word in language["words"]:
            ta = word.get("meaning_ta") or "meaning not proposed"
            reason_text = word.get("reason") or "No linguistic basis supplied by the model."
            st.write(f"Word {word.get('word_index', '?') + 1}: {ta} — {reason_text}")
    else:
        st.write("The selected model returned no word-level interpretation.")
    if language["sentence_ta"]:
        st.write(f"Proposed phrase: {language['sentence_ta']}")
    st.markdown("**D. English meaning · provisional model hypothesis**")
    st.write(language["sentence_en"] or "The selected model returned no sentence-level English meaning.")
    st.markdown("**E. Evidence and confidence**")
    st.write("Visual sign candidates come from contextual and isolated-crop model passes. Language hypotheses are model-generated; "
             "published readings and expert-approved readings are not inferred from those hypotheses.")
    if recognition.get("limitations"):
        st.caption(f"Model-reported limitations: {recognition['limitations']}")
    report = {"label": result["label"], "scope": result["scope"], "image_sha256": authorized_sha,
              "provider": result["provider"], "recognition": recognition, "provisional_language": language,
              "published_interpretation": published}
    st.download_button("Download demonstration evidence JSON", json.dumps(report, ensure_ascii=False, indent=2),
                       "demonstration_evidence.json", "application/json", key="demo_report")
footer()
