"""The reading service behind Image Mode and Text Mode: one result shape for both (T4).

    read_text("ka[UNCLEAR LETTER]ṉ")      # Text Mode: no image code is imported or run
    read_image(png_bytes)                 # Image Mode: validation -> regions -> graphemes -> reading

Both return a :class:`ReadingResult` with the four sections of the specification:

    A  extracted / supplied text   - Text Mode: exactly what the user typed. Image Mode: the reading the
                                     system extracted (an AI DRAFT, never an expert reading); a reading a
                                     person recorded for a REGISTERED photograph is shown beside it, labelled
    B  modern Tamil                - from the evidence-first engine (src.epigraphy.linguistic)
    C  English                     - the same evidence
    D  uncertainty                 - every unclear letter / word, alternative, editorial mark, unresolved or
                                     uncertain word, and any problem with the input

Nothing in B or C is produced without lexical evidence; an unresolved reading has empty B and C and
says so. A normalised transliteration, when the scheme allows one, is a separate field.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.governance import access

from .linguistic import LexicalIndex, interpret
from .transcription import normalize, parse

NO_READING = "No reading is available, so nothing can be translated."
NO_INTERPRETATION = "No reliable interpretation is available for this reading."


@dataclass
class ReadingResult:
    mode: str                                  # image | text
    text: str | None                           # section A (exact)
    text_label: str
    text_status: str                           # supplied | extracted | recorded | none
    reason: str = ""                           # why there is no text, when there is none
    tamil: str = ""
    english: str = ""
    state: str = "unresolved"                  # supported | uncertain | unresolved
    uncertainty: list[dict[str, Any]] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)
    normalized: dict[str, Any] = field(default_factory=dict)
    translation: dict[str, Any] = field(default_factory=dict)
    ai_draft: bool = False
    recorded_reading: dict[str, Any] | None = None
    image: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    recognition: dict[str, Any] = field(default_factory=dict)    # Image Mode: model and per-sign candidates

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _index(lexicon: Any | None) -> LexicalIndex:
    if lexicon is None:
        from .lexicon import EpigraphyPaths, Lexicon

        lexicon = Lexicon(EpigraphyPaths.research())
    return LexicalIndex.load(lexicon)


def _interpret_into(res: ReadingResult, text: str, *, tb_system: str, index: LexicalIndex,
                    inscription_id: str) -> ReadingResult:
    parsed = parse(text, tb_system=tb_system)
    it = interpret(parsed, index, inscription_id=inscription_id)
    n = normalize(parsed)
    res.normalized = asdict(n)
    res.state, res.words, res.translation = it.state, [w.to_dict() for w in it.words], it.translation
    res.tamil, res.english = it.translation["tamil"], it.translation["english"]
    res.problems += it.problems
    res.notes += it.notes
    unc = [{"portion": u["text"], "kind": u["kind"], "why": u["note"]} for u in parsed.uncertain_portions()]
    for w in it.words:
        if w.state != "supported" and not any(u["portion"] == w.text for u in unc):
            unc.append({"portion": w.text, "kind": f"{w.state}_word", "why": "; ".join(w.reasoning)})
    unc += [{"portion": "", "kind": "input_problem", "why": p} for p in it.problems]
    res.uncertainty = unc
    if res.state == "unresolved":
        res.notes.append(NO_INTERPRETATION)
    return res


def read_text(text: str, *, tb_system: str = "unknown", lexicon: Any | None = None) -> ReadingResult:
    """Text Mode: interpret exactly ``text`` (no image processing of any kind)."""
    res = ReadingResult(mode="text", text=text, text_label="Supplied text (exactly as entered)", text_status="supplied")
    return _interpret_into(res, text, tb_system=tb_system, index=_index(lexicon), inscription_id="ins_supplied_text_01")


def read_image(blob: bytes, *, lexicon: Any | None = None, learning_paths: Any = None) -> ReadingResult:
    """Image Mode: validate the photograph, locate the inscription, recognise graphemes, assemble a
    reading (src.epigraphy.recognition), then interpret it with the same engine as Text Mode."""
    from src.inference import analyze

    from .recognition import extract_reading

    res = ReadingResult(mode="image", text=None, text_label="Extracted text (AI draft - not an expert reading)",
                        text_status="none")
    try:
        a = analyze(blob).to_dict()
    except (ValueError, OSError) as exc:          # not an image / too large / truncated / decompression bomb
        res.reason = f"The image could not be read: {exc}"
        res.problems.append(res.reason)
        res.notes.append(NO_READING)
        return res
    img = a["image"]
    res.image = {"sha256": img.get("sha256"), "registered": bool(img.get("registered")), "format": img.get("format"),
                 "width_px": img.get("width_px"), "height_px": img.get("height_px"),
                 "artifact_id": img.get("artifact_id"), "warnings": list(a.get("warnings") or [])}
    tr = next((f for f in (a.get("reading_results") or {}).get("fields", []) if f["field"] == "transcription"), None)
    if tr and tr.get("state") == "established" and tr.get("value"):
        res.recorded_reading = {"text": str(tr["value"]), "tier": tr.get("tier_label"), "evidence": tr.get("evidence"),
                                "caveats": tr.get("caveats")}
    try:
        access.require_machine_output(str(img.get("sha256")))
        ext = extract_reading(blob, a, learning_paths)
    except access.Withheld as exc:
        ext = {"text": None, "reason": str(exc), "graphemes": [], "model": None}
    res.recognition = {"status": "RECOGNITION_MODEL_AVAILABLE" if ext.get("model") else
                       "RECOGNITION_MODEL_NOT_AVAILABLE", "model_version": ext.get("model"),
                       "candidates": ext.get("graphemes") or []}
    index = _index(lexicon)
    if ext["text"] is not None:
        res.text, res.text_status, res.ai_draft = ext["text"], "extracted", True
        res.notes.append("The extracted text is an AI draft for a person to check; it is never an expert reading.")
        _interpret_into(res, ext["text"], tb_system="unknown", index=index, inscription_id="ins_uploaded_image_01")
    else:
        res.reason = ext["reason"]
        if res.recorded_reading is None:
            res.notes.append(NO_READING)
        res.uncertainty = [{"portion": "", "kind": "no_extracted_reading", "why": ext["reason"]}]
    if res.recorded_reading is not None and res.text is None:
        # a registered photograph with a reading a person recorded: interpret THAT, labelled as such
        res.text, res.text_status = res.recorded_reading["text"], "recorded"
        res.text_label = f"Recorded reading ({res.recorded_reading['tier']}) - no reading was extracted from the image"
        _interpret_into(res, res.text, tb_system="unknown", index=index,
                        inscription_id=f"ins_{img.get('artifact_id') or 'registered'}_01")
    return res


__all__ = ["NO_INTERPRETATION", "NO_READING", "ReadingResult", "read_image", "read_text"]
