"""Sign-in for the research-write pages (server-side session state; see src.governance.auth).

The session token lives only in Streamlit's server-side ``st.session_state``; it is re-validated on every run
(expiry, logout, revocation, registry deactivation). Nothing typed on a page is ever treated as identity.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.governance import access, auth, policy

TOKEN_KEY = "etp_auth_token"


def current_principal(paths: Any) -> auth.Principal | None:
    """The authenticated reviewer of this browser session, or None (an invalid / expired token is dropped)."""
    token = st.session_state.get(TOKEN_KEY)
    if not token:
        return None
    try:
        p = auth.resolve(paths, token)
    except auth.AuthError as exc:
        st.session_state.pop(TOKEN_KEY, None)
        clear_session()
        st.sidebar.warning(f"Signed out: {exc}")
        return None
    return p if p.kind == "reviewer" else None


def declare_viewer(paths: Any) -> None:
    """Declare, for this script run, whether restricted records may be read (src.governance.access). Fails closed:
    an unreadable blind-review ledger withholds everything."""
    if not policy.is_protected(paths.ledgers):
        access.set_viewer("open")
        return
    p = current_principal(paths)
    if p is None:
        access.set_viewer("anonymous")
        return
    from src.epigraphy.lexicon import EpigraphyPaths
    from src.governance.blind_review import BlindReview, BlindReviewError

    try:
        pending = bool(BlindReview(EpigraphyPaths(paths)).blind_window(str(p)))
    except BlindReviewError:
        pending = True
    access.set_viewer("blind_pending" if pending else "open")


def clear_session() -> None:
    """Forget everything a signed-in session loaded or typed (the view mode is a preference, not data)."""
    for key in list(st.session_state.keys()):
        if key not in ("ui_mode", "ui_mode_switch", "_mode_qp"):
            del st.session_state[key]


def sign_in_panel(paths: Any) -> auth.Principal | None:
    """Sidebar sign-in / sign-out / first-password enrolment. Returns the authenticated principal or None."""
    p = current_principal(paths)
    with st.sidebar:
        st.header("Reviewer sign-in")
        if p is not None:
            st.success(f"Signed in as `{p}`")
            if st.button("Sign out", key="etp_sign_out"):
                auth.logout(st.session_state.pop(TOKEN_KEY, ""))
                clear_session()
                st.rerun()
            return p
        with st.form("etp_sign_in", clear_on_submit=True):
            who = st.text_input("Reviewer id", key="etp_login_id")
            pw = st.text_input("Password", type="password", key="etp_login_pw")
            if st.form_submit_button("Sign in"):
                try:
                    session = auth.authenticate(paths, who.strip(), pw)
                except auth.AuthError as exc:
                    st.error(str(exc))
                else:
                    st.session_state[TOKEN_KEY] = session.token
                    st.rerun()
        with st.expander("First sign-in: set a password"), st.form("etp_enrol", clear_on_submit=True):
            eid = st.text_input("Reviewer id", key="etp_enrol_id")
            code = st.text_input("Enrolment code from the administrator", type="password", key="etp_enrol_code")
            new = st.text_input(f"New password (at least {auth.MIN_PASSWORD_LENGTH} characters)", type="password",
                                key="etp_enrol_pw")
            if st.form_submit_button("Set password"):
                try:
                    auth.enrol(paths, eid.strip(), code.strip(), new)
                except auth.AuthError as exc:
                    st.error(str(exc))
                else:
                    st.success("Password set. Sign in above.")
    return None


def reviewer_gate(paths: Any, store_path: Any) -> tuple[bool, auth.Principal | None]:
    """For a page that writes research records and shows computer output or other people's work.

    Returns ``(protected, principal)``. In a protected store a record can be written only by the returned
    principal (None = read-only). A signed-in reviewer with a blind assessment still to submit is kept off the
    page entirely. Unprotected (temporary / synthetic) stores keep their earlier behaviour."""
    from src.epigraphy.lexicon import EpigraphyPaths
    from src.governance.blind_review import BlindReview, BlindReviewError

    if not policy.is_protected(store_path):
        return False, None
    st.warning("**Not for independent review.** This page shows computer output, project observations or other "
               "people's work. If you have been assigned a blind assessment, use the **Blind review** page first.")
    p = sign_in_panel(paths)
    if p is None:
        st.sidebar.caption("Read-only until you sign in as a registered reviewer. Recording is impossible while no "
                           "reviewer registry exists (two-person initialisation).")
        return True, None
    try:
        pending = BlindReview(EpigraphyPaths(paths)).blind_window(str(p))
    except BlindReviewError as exc:
        st.error(f"Blind-review records cannot be read: {exc}. This page stays closed.")
        st.stop()
    if pending:
        st.warning(f"**Blind review open.** {len(pending)} image(s) assigned to you do not yet have both "
                   "independent assessments. This page stays closed to you until both are submitted on the "
                   "**Blind review** page.")
        st.stop()
    return True, p
