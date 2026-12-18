"""Isolated, explicitly requested Tamil-Brahmi Unicode to Tamil-script conversion.

This performs script conversion only. It does not identify signs, repair text, or translate meaning.
"""

from __future__ import annotations

import importlib.metadata
import unicodedata
from dataclasses import asdict, dataclass


class TransliterationError(ValueError):
    """Input is ineligible or the optional Aksharamukha conversion failed."""


@dataclass(frozen=True)
class Conversion:
    source_text: str
    output_text: str
    source_script: str = "TamilBrahmi"
    target_script: str = "Tamil"
    engine: str = "aksharamukha"
    engine_version: str = "unknown"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def convert_tamil_brahmi_to_tamil(text: str) -> Conversion:
    """Convert a complete, supplied/verified Unicode Tamil-Brahmi string to modern Tamil script.

    Restrict the input to the Brahmi Unicode block and whitespace so placeholders, editorial markers,
    Latin analogies and other scripts cannot accidentally be passed through as if they were epigraphic input.
    The caller is responsible for the human confirmation that this is supplied or verified transcription.
    """
    if not isinstance(text, str) or not text.strip():
        raise TransliterationError("Enter a non-empty Tamil-Brahmi Unicode transcription.")
    if any(not (ch.isspace() or 0x11000 <= ord(ch) <= 0x1107F) for ch in text):
        raise TransliterationError(
            "Conversion accepts only Tamil-Brahmi Unicode characters and whitespace. "
            "Remove placeholders, unclear markers, Latin analogies, and other scripts first."
        )
    if not any(unicodedata.category(ch).startswith("L") for ch in text):
        raise TransliterationError("No Tamil-Brahmi letters were found in the input.")
    try:
        from aksharamukha import transliterate
    except ImportError as exc:
        raise TransliterationError("Aksharamukha is not installed; install the project requirements first.") from exc
    try:
        converted = transliterate.process("TamilBrahmi", "Tamil", text)
        version = importlib.metadata.version("aksharamukha")
    except Exception as exc:
        raise TransliterationError(f"Aksharamukha conversion failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(converted, str) or not converted.strip():
        raise TransliterationError("Aksharamukha returned no Tamil-script output.")
    return Conversion(text, converted, engine_version=version)


__all__ = ["Conversion", "TransliterationError", "convert_tamil_brahmi_to_tamil"]
