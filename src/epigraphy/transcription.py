"""Diplomatic transcription: the exact text, its tokens, and every uncertain portion made explicit (T2).

    parsed = parse("ka[UNCLEAR LETTER]ṉ [ALTERNATIVE: cātaṉ / cāttaṉ] [UNCLEAR WORD]")
    parsed.original           # exactly the input - never altered, never normalised (Unicode included)
    parsed.tokens             # signs, words, markers, editorial notation; their texts re-join to the original

**Markers** (specification section 3): ``[UNCLEAR LETTER]``, ``[UNCLEAR WORD]`` and
``[ALTERNATIVE: reading A / reading B]`` (two or more non-empty options). They are recognised as
written (case-insensitively); a malformed marker is a problem, never guessed at.

**Editorial notation** found in scholarly transcriptions - parentheses, ``?``, ``...`` / ``…``, other
``[...]`` - is preserved verbatim and flagged as uncertain *editorial notation, not interpreted*:
conventions differ between editions, so the software does not decide what a parenthesis means.

**Scripts.** Each sign is classified by Unicode block (Brahmi U+11000-U+1107F, Tamil U+0B80-U+0BFF,
Latin). Brahmi signs carry their Unicode character names (the Unicode Standard, through Python's
``unicodedata``): that identifies the CHARACTER, not its historical sound value.

**Normalisation is separate and explicit** (:func:`normalize`). The documented default convention
is Mahadevan 2003's epigraphic transliteration (``knowledge/transliteration/mahadevan_2003.yaml``);
until its sign table has been entered from an authorised copy of R1 and approved, normalisation
returns *not available* with the reason. The orthographic system (TB-I / TB-II / TB-III) is
recorded only when the user or a reviewer states it; it is never inferred. Modern Tamil spelling
is never imposed on a historical reading.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .model import text_sha256

UNCLEAR_LETTER = "[UNCLEAR LETTER]"
UNCLEAR_WORD = "[UNCLEAR WORD]"
ALTERNATIVE_PREFIX = "[ALTERNATIVE:"
TB_SYSTEMS = ("TB-I", "TB-II", "TB-III", "unknown")
TOKEN_KINDS = ("sign", "space", "unclear_letter", "unclear_word", "alternative", "editorial", "divider")
UNICODE_SOURCE = f"The Unicode Standard {unicodedata.unidata_version}, Brahmi block (Python unicodedata)"
SCHEMES_DIR = Path(__file__).resolve().parents[2] / "knowledge" / "transliteration"
DEFAULT_SCHEME = "mahadevan_2003"
EDITORIAL_NOTE = "editorial notation preserved verbatim; not interpreted (conventions differ between editions)"

_MARKER = re.compile(r"\[(?P<body>[^\[\]]*)\]")
_DIVIDERS = {"·", "|", "॥", "।"}


@dataclass
class Token:
    kind: str
    text: str                          # the exact substring of the original
    start: int
    end: int
    options: list[str] = field(default_factory=list)      # alternative readings
    script: str | None = None          # brahmi | tamil | latin | other (signs)
    unicode_names: list[str] = field(default_factory=list)
    uncertain: bool = False
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParsedReading:
    original: str
    sha256: str
    tokens: list[Token]
    problems: list[str]
    tb_system: str = "unknown"

    @property
    def scripts(self) -> list[str]:
        return sorted({t.script for t in self.tokens if t.script})

    @property
    def has_uncertainty(self) -> bool:
        return any(t.uncertain for t in self.tokens)

    def words(self) -> list[list[Token]]:
        """Token groups separated by spaces / word dividers (an unclear word is its own group)."""
        out: list[list[Token]] = [[]]
        for t in self.tokens:
            if t.kind in ("space", "divider"):
                if out[-1]:
                    out.append([])
            else:
                out[-1].append(t)
        return [w for w in out if w]

    def uncertain_portions(self) -> list[dict[str, Any]]:
        return [{"text": t.text, "kind": t.kind, "start": t.start, "options": t.options, "note": t.note}
                for t in self.tokens if t.uncertain]

    def to_dict(self) -> dict[str, Any]:
        return {"original": self.original, "sha256": self.sha256, "tb_system": self.tb_system,
                "scripts": self.scripts, "tokens": [t.to_dict() for t in self.tokens], "problems": self.problems,
                "uncertain_portions": self.uncertain_portions()}


def script_of(ch: str) -> str:
    o = ord(ch)
    if 0x11000 <= o <= 0x1107F:
        return "brahmi"
    if 0x0B80 <= o <= 0x0BFF:
        return "tamil"
    if unicodedata.category(ch)[0] == "L" and (o < 0x0250 or 0x1E00 <= o <= 0x1EFF):
        return "latin"
    if unicodedata.category(ch).startswith("M"):
        return "mark"
    return "other"


def _clusters(text: str) -> list[str]:
    """Grapheme-like clusters: a base character with the combining marks (and viramas) after it."""
    out: list[str] = []
    for ch in text:
        if out and (unicodedata.category(ch).startswith("M") or unicodedata.combining(ch)):
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _signs(chunk: str, offset: int, problems: list[str]) -> list[Token]:
    """Tokens for a run of text without markers."""
    toks: list[Token] = []
    i = 0
    while i < len(chunk):
        ch = chunk[i]
        if ch.isspace():
            j = i
            while j < len(chunk) and chunk[j].isspace():
                j += 1
            toks.append(Token("space", chunk[i:j], offset + i, offset + j))
            i = j
            continue
        if ch in _DIVIDERS:
            toks.append(Token("divider", ch, offset + i, offset + i + 1))
            i += 1
            continue
        if ch in "[]":                              # a bracket outside a complete [ ... ] marker
            problems.append(f"unbalanced '{ch}' at {offset + i}")
            toks.append(Token("editorial", ch, offset + i, offset + i + 1, uncertain=True, note=EDITORIAL_NOTE))
            i += 1
            continue
        if ch in "()?…" or chunk.startswith("...", i):
            n = 3 if chunk.startswith("...", i) else 1
            if ch == "(":
                close = chunk.find(")", i)
                if close == -1:
                    problems.append(f"unbalanced '(' at {offset + i}")
                else:
                    n = close - i + 1
            elif ch == ")":
                problems.append(f"unbalanced ')' at {offset + i}")
            toks.append(Token("editorial", chunk[i:i + n], offset + i, offset + i + n, uncertain=True, note=EDITORIAL_NOTE))
            i += n
            continue
        j = i
        while j < len(chunk) and not chunk[j].isspace() and chunk[j] not in _DIVIDERS and chunk[j] not in "()?…[]" \
                and not chunk.startswith("...", j):
            j += 1
        pos = offset + i
        for cl in _clusters(chunk[i:j]):
            base = script_of(cl[0])
            names = [unicodedata.name(c, f"U+{ord(c):04X}") for c in cl] if base == "brahmi" else []
            toks.append(Token("sign", cl, pos, pos + len(cl), script=base if base != "mark" else "other",
                              unicode_names=names))
            pos += len(cl)
        i = j
    return toks


def parse(text: str, *, tb_system: str = "unknown") -> ParsedReading:
    """Tokenise ``text`` WITHOUT changing it. Problems (malformed markers, unbalanced brackets) are
    reported; nothing is repaired."""
    if not isinstance(text, str):
        raise TypeError("a reading is text")
    problems: list[str] = []
    if tb_system not in TB_SYSTEMS:
        problems.append(f"tb_system {tb_system!r} is not one of {TB_SYSTEMS}")
        tb_system = "unknown"
    if not text.strip():
        problems.append("the reading is empty")
    tokens: list[Token] = []
    pos = 0
    for m in _MARKER.finditer(text):
        tokens += _signs(text[pos:m.start()], pos, problems)
        raw, body = m.group(0), m.group("body").strip()
        up = body.upper()
        if up == "UNCLEAR LETTER":
            tokens.append(Token("unclear_letter", raw, m.start(), m.end(), uncertain=True, note="a letter that "
                                "cannot be reliably identified"))
        elif up == "UNCLEAR WORD":
            tokens.append(Token("unclear_word", raw, m.start(), m.end(), uncertain=True, note="a word that cannot "
                                "be reliably identified"))
        elif up.startswith("ALTERNATIVE:"):
            opts = [o.strip() for o in body.split(":", 1)[1].split("/")]
            if len(opts) < 2 or any(not o for o in opts):
                problems.append(f"malformed alternative {raw!r}: name two or more non-empty readings separated by '/'")
            tokens.append(Token("alternative", raw, m.start(), m.end(), options=[o for o in opts if o], uncertain=True,
                                note="alternative readings; none is chosen"))
        else:
            tokens.append(Token("editorial", raw, m.start(), m.end(), uncertain=True, note=EDITORIAL_NOTE))
        pos = m.end()
    tokens += _signs(text[pos:], pos, problems)
    if "".join(t.text for t in tokens) != text:    # the invariant every caller relies on
        raise AssertionError("tokenisation lost or changed text")
    return ParsedReading(text, text_sha256(text), tokens, problems, tb_system)


# --------------------------------------------------------------------------- normalisation


@lru_cache(maxsize=8)
def load_scheme(scheme_id: str = DEFAULT_SCHEME) -> dict[str, Any]:
    import yaml

    p = SCHEMES_DIR / f"{scheme_id}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"no transliteration scheme {scheme_id!r} in {SCHEMES_DIR}")
    return dict(yaml.safe_load(p.read_text(encoding="utf-8")) or {})


def approved_signs(scheme_id: str = DEFAULT_SCHEME, inventory: Any = None) -> list[dict[str, Any]]:
    """Approved sign values for ``scheme_id``, ONLY from a released edition of the evidence-gated sign inventory
    (src.governance.sign_inventory). ``review_status`` / ``verification_status`` words in the knowledge-base YAML
    grant nothing. A ledger that cannot be verified yields nothing (fail closed)."""
    from src.governance.sign_inventory import SignInventory

    mapping = (inventory or SignInventory()).released_mapping(scheme_id)
    return [{"sign": sign, **value} for sign, values in (mapping or {}).items() for value in values]


def scheme_usable(scheme: dict[str, Any], inventory: Any = None) -> tuple[bool, str]:
    from src.governance.sign_inventory import SignInventoryError

    try:
        signs = approved_signs(str(scheme.get("id") or DEFAULT_SCHEME), inventory)
    except (SignInventoryError, OSError, ValueError) as exc:
        return False, f"the sign-inventory ledger cannot be verified ({exc})"
    if not signs:
        return False, (f"the {scheme.get('name', 'scheme')} sign table has not been verified against an authorised "
                       f"copy of its source ({scheme.get('reference')}) and approved: no released sign-inventory "
                       "edition holds approved values")
    return True, "approved"


@dataclass
class Normalized:
    text: str | None
    scheme: str
    status: str                       # normalized | not_available
    reason: str
    original_sha256: str


def normalize(parsed: ParsedReading, scheme_id: str = DEFAULT_SCHEME, *, inventory: Any = None) -> Normalized:
    """A normalised transliteration in ``scheme_id`` - stored SEPARATELY from the original, and only when
    the scheme is approved. Never applied silently; never changes ``parsed.original``."""
    try:
        scheme = load_scheme(scheme_id)
    except FileNotFoundError as exc:
        return Normalized(None, scheme_id, "not_available", str(exc), parsed.sha256)
    ok, why = scheme_usable(scheme, inventory)
    if not ok:
        return Normalized(None, scheme_id, "not_available", why, parsed.sha256)
    table: dict[str, list[dict[str, Any]]] = {}
    for e in approved_signs(scheme_id, inventory):
        table.setdefault(e["sign"], []).append(e)
    system = getattr(parsed, "tb_system", "unknown")
    out: list[str] = []
    for t in parsed.tokens:
        if t.kind == "sign":
            if t.text not in table:
                return Normalized(None, scheme_id, "not_available",
                                  f"sign {t.text!r} has no approved entry in {scheme_id}", parsed.sha256)
            entries = [e for e in table[t.text] if system == "unknown"
                       or e["orthographic_system"] in (system, "unknown", "not_applicable")] or table[t.text]
            values = list(dict.fromkeys(str(e["value"]) for e in entries))
            # several approved values (variants, systems, contexts) stay alternatives: none is chosen
            out.append(values[0] if len(values) == 1 else f"[ALTERNATIVE: {' / '.join(values)}]")
        else:
            out.append(t.text)                  # markers, spaces and editorial notation pass through unchanged
    return Normalized("".join(out), scheme_id, "normalized", "approved scheme", parsed.sha256)


# --------------------------------------------------------------------------- from recognised graphemes


def from_graphemes(graphemes: list[dict[str, Any]], *, max_alternatives: int = 3) -> str:
    """A diplomatic transcription of recognised graphemes in reading order: a clear grapheme gives its
    sign, an ``alternative`` one ``[ALTERNATIVE: a / b]``, and an ``unclear`` (abstained) one
    ``[UNCLEAR LETTER]`` - never a forced guess. Word boundaries are not inferred (no spaces)."""
    parts: list[str] = []
    for g in sorted(graphemes, key=lambda g: (g.get("position") is None, g.get("position") or 0)):
        cands = [str(c["sign"]) for c in (g.get("candidates") or []) if str(c.get("sign", "")).strip()]
        u = g.get("uncertainty")
        if u == "clear" and cands:
            parts.append(cands[0])
        elif u == "alternative" and len(cands) >= 2:
            parts.append(f"[ALTERNATIVE: {' / '.join(cands[:max_alternatives])}]")
        else:
            parts.append(UNCLEAR_LETTER)
    return "".join(parts)


__all__ = [
    "ALTERNATIVE_PREFIX",
    "DEFAULT_SCHEME",
    "EDITORIAL_NOTE",
    "TB_SYSTEMS",
    "TOKEN_KINDS",
    "UNCLEAR_LETTER",
    "UNCLEAR_WORD",
    "UNICODE_SOURCE",
    "Normalized",
    "ParsedReading",
    "Token",
    "approved_signs",
    "from_graphemes",
    "load_scheme",
    "normalize",
    "parse",
    "scheme_usable",
    "script_of",
]
