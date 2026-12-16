"""Epigraphy: inscriptions, graphemes, lexical evidence and translations, linked by stable ids.

The reading application (Image Mode / Text Mode) is built on this package:

* :mod:`.model`        - the records (Inscription, Grapheme, LexicalEntry, Translation) and their
                         validation; interpretation states supported / uncertain / unresolved
* :mod:`.sources`      - lexical source licence policies (citation-only sources, bulk-ingestion refusals)
* :mod:`.lexicon`      - the project's own lexicon: contributors propose, authorised reviewers approve
* :mod:`.inscriptions` - read-only inscription views derived from the research records

Model predictions are never epigraphic records by themselves; an expert-verified record always
names the review that verified it.
"""

from .model import (
    DOMAINS,
    INTERPRETATION_STATES,
    Grapheme,
    Inscription,
    LexicalEntry,
    Translation,
    inscription_id,
    text_sha256,
)

__all__ = ["DOMAINS", "INTERPRETATION_STATES", "Grapheme", "Inscription", "LexicalEntry", "Translation",
           "inscription_id", "text_sha256"]
