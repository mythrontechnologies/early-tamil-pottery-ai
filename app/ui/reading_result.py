"""The one result layout shared by Image Mode and Text Mode (specification section 3).

    A  Extracted / Supplied Text   B  Modern Tamil Translation   C  English Translation   D  Uncertainty

Values come from :class:`src.epigraphy.reader.ReadingResult` and are escaped. Unclear portions are shown
explicitly; a state is never conveyed by colour alone (each carries a labelled badge). The evidence
behind every word (lexical entry or published reading, source, locator, reviewer, reasoning) is one
click away, so every translation can be traced to its reading and its sources.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from ui.components import badge, e

STATE = {"supported": ("expert", "Supported by reviewed lexical evidence"),
         "uncertain": ("insufficient", "Uncertain — evidence is incomplete or ambiguous"),
         "unresolved": ("neutral", "Unresolved — no reliable interpretation")}


def _block(label: str, body_html: str, kicker: str = "") -> None:
    st.html(f'<section class="etp-card" aria-label="{e(label)}"><h4>{e(label)}'
            + (f' <small style="color:var(--muted)">{e(kicker)}</small>' if kicker else "") + f"</h4>{body_html}</section>")


def _text(value: str, lang: str = "") -> str:
    return (f'<p class="etp-reading" lang="{lang}" style="font-size:1.25rem;white-space:pre-wrap;word-break:break-word">'
            f"{e(value)}</p>")


def render_result(res: Any) -> None:
    """Render a ReadingResult (Image Mode and Text Mode alike)."""
    kind, label = STATE.get(res.state, STATE["unresolved"])
    st.html(f'<div class="etp-dataset-line">{badge(kind, label)}</div>')

    # A ------------------------------------------------------------------------------------------
    if res.text is not None:
        body = _text(res.text)
        if res.ai_draft:
            body += f"<p>{badge('ai', 'AI draft')} Extracted by a model for a person to check — not an expert reading.</p>"
        if res.recorded_reading and res.text_status == "extracted":
            body += (f"<p><b>Reading recorded by a person for this registered photograph</b> "
                     f"({e(res.recorded_reading.get('tier'))}):</p>" + _text(res.recorded_reading["text"]))
        n = res.normalized or {}
        body += (f'<p style="color:var(--muted)">Normalised transliteration ({e(n.get("scheme"))}): '
                 + (e(n["text"]) if n.get("text") else f"not available — {e(n.get('reason', ''))}") + "</p>")
    else:
        body = f"<p>{e(res.reason or 'No text.')}</p>"
    _block(f"A. {res.text_label}", body)

    # B, C ---------------------------------------------------------------------------------------
    none = res.state == "unresolved" or not (res.tamil or res.english)
    why = "Not available; UNRESOLVED — " + ("there is no reading to translate." if res.text is None else
                                            "no reliable interpretation is supported by reviewed lexical evidence.")
    _block("B. Modern Tamil translation / interpretation", f"<p>{e(why)}</p>" if none else _text(res.tamil, "ta"),
           "word-by-word, from reviewed lexical entries" if not none else "")
    _block("C. English translation", f"<p>{e(why)}</p>" if none else _text(res.english, "en"),
           "word-by-word, from reviewed lexical entries" if not none else "")

    # D ------------------------------------------------------------------------------------------
    items = "".join(f"<li><b>{e(u.get('portion') or u.get('kind'))}</b> — {e(u.get('why'))}</li>" for u in res.uncertainty)
    _block("D. Uncertainty", f"<ul>{items}</ul>" if items else "<p>No unclear portion is marked in this reading.</p>")

    # traceability -------------------------------------------------------------------------------
    if res.words:
        with st.expander("Evidence for each word (sources, reviewers, reasoning)"):
            rows = []
            for w in res.words:
                ev = w.get("evidence") or []
                src = "; ".join(f"{x['kind'].replace('_', ' ')} {x['ref']} — {x['source']} {x['locator']} ({x['status']})"
                                for x in ev) or "none"
                rows.append(f"<tr><td>{e(w['text'])}</td><td>{e(w['state'])}</td><td>{e(w.get('category'))}</td>"
                            f"<td>{e(src)}</td><td>{e('; '.join(w.get('reasoning') or []))}</td></tr>")
            st.html('<div style="overflow-x:auto"><table class="etp-table"><thead><tr><th>Word</th><th>State</th>'
                    "<th>Category</th><th>Evidence</th><th>Reasoning</th></tr></thead><tbody>" + "".join(rows)
                    + "</tbody></table></div>")
    if res.notes or res.problems:
        st.caption(" · ".join([*res.notes, *res.problems]))


def reading_header(title: str, subtitle: str) -> None:
    """A plain page header (no view switch: the reading pages have no settings)."""
    st.html(f'<header class="etp-rise"><h1 class="etp-page-title">{e(title)}</h1>'
            f'<p class="etp-page-sub">{e(subtitle)}</p></header>')


__all__ = ["reading_header", "render_result"]
