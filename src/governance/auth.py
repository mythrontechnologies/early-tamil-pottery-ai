"""Authenticated reviewer identity.

**What it provides.** A reviewer proves who they are with a password that only they know. The password is hashed
with **Argon2id** (``argon2-cffi``, a maintained binding of the reference implementation; no custom cryptography).
A successful login creates a **server-side session**: a random token (``secrets``), stored only as its SHA-256, with
an idle timeout and an absolute lifetime. Logout deletes it. Changing a password, revoking a credential or
deactivating the reviewer in the registry invalidates every session of that reviewer.

**The principal.** :func:`authenticate` / :func:`resolve` return a :class:`Principal`: a ``str`` (the reviewer id,
so existing code that records ids keeps working) that also carries its session. Protected writes
(:mod:`src.governance.policy`) accept ONLY a principal that :func:`verify` re-validates at the moment of the write;
a typed string, a principal from another store, an expired or revoked session is refused. Note that ``str``
operations (``.strip()`` ...) return a plain ``str``: authentication is checked on the object the caller passed.

**Where secrets live.** Credential, session and enrolment files are kept OUTSIDE the repository:
``ETPAI_CREDENTIAL_DIR``, or ``%APPDATA%/early-tamil-pottery-ai/credentials`` (Windows) /
``~/.config/early-tamil-pottery-ai/credentials``. A directory inside the repository is refused, so secrets can never
be committed. Credentials are scoped to one research store (the resolved ledger directory), so a credential for one
clone never authenticates against another.

**Enrolment.** A registry administrator (``manage_registry``, authenticated) issues a one-time enrolment code for a
registered, active reviewer; the reviewer sets their own password with it. The first administrator gets a
credential through the two-person initialisation (:mod:`src.learning.project`).

**Limits (honest).** Anyone holding a reviewer's password IS that reviewer to this software. There is no second
factor and no external identity provider; the files are protected by operating-system permissions of the machine
that holds them. A person with write access to the research ledgers and their ``.ledger`` files can still forge a
consistent history (detectable through version control), as before.
"""

from __future__ import annotations

import contextlib
import getpass
import hashlib
import json
import os
import re
import secrets
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.integrity import locked
from src.learning import LearningError, LearningPaths, utc_now

from . import policy

SESSION_IDLE_SECONDS = 30 * 60
SESSION_MAX_SECONDS = 8 * 3600
ENROLMENT_SECONDS = 72 * 3600
MIN_PASSWORD_LENGTH = 12
MAX_FAILURES = 5
LOCKOUT_SECONDS = 15 * 60
METHOD = "password_argon2id"
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{0,63}$")


class AuthError(LearningError):
    """Authentication or session failure (always fail closed)."""


class AuthUnavailable(AuthError):
    """The password-hashing library is missing: protected writes are refused."""


def _default_hasher() -> Any:
    try:
        from argon2 import PasswordHasher
    except ImportError as exc:                       # fail closed: no hashing, no authentication
        raise AuthUnavailable("argon2-cffi is not installed; authentication (and every protected write) is "
                              "unavailable") from exc
    return PasswordHasher()                          # library defaults (RFC 9106 parameters)


#: Factory of the Argon2id hasher (tests may substitute cheaper parameters; production uses the defaults).
HASHER_FACTORY: Callable[[], Any] = _default_hasher


# --------------------------------------------------------------------------------- storage (outside the repo)
def credential_dir() -> Path:
    env = os.environ.get("ETPAI_CREDENTIAL_DIR")
    if env:
        d = Path(env)
    elif sys.platform == "win32" and os.environ.get("APPDATA"):
        d = Path(os.environ["APPDATA"]) / "early-tamil-pottery-ai" / "credentials"
    else:
        d = Path.home() / ".config" / "early-tamil-pottery-ai" / "credentials"
    d = d.expanduser().resolve()
    root = policy.ROOT.resolve()
    if d == root or root in d.parents:
        raise AuthError(f"the credential store {d} is inside the repository; secrets must never be committed - "
                        "set ETPAI_CREDENTIAL_DIR to a directory outside it")
    return d


def scope_of(paths: LearningPaths) -> str:
    """Credentials belong to ONE research store (its resolved ledger directory)."""
    return hashlib.sha256(str(paths.ledgers.resolve()).encode("utf-8")).hexdigest()[:32]


def _file(name: str) -> Path:
    return credential_dir() / name


def _load(name: str) -> dict[str, Any]:
    p = _file(name)
    if not p.exists():
        return {}
    try:
        return dict(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise AuthError(f"the authentication store {p.name} cannot be read: {exc}") from exc


def _save(name: str, data: dict[str, Any]) -> None:
    p = _file(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    with contextlib.suppress(OSError):
        os.chmod(tmp, 0o600)                         # best effort (POSIX); Windows uses the profile ACLs
    os.replace(tmp, p)                               # atomic: a reader sees the old or the new file, never half


def _guard() -> Any:
    d = credential_dir()
    d.mkdir(parents=True, exist_ok=True)
    return locked(d / "auth.store")


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"a password has at least {MIN_PASSWORD_LENGTH} characters")
    return str(HASHER_FACTORY().hash(password))


def _check_password(stored: str, password: str) -> bool:
    try:
        from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
    except ImportError as exc:
        raise AuthUnavailable("argon2-cffi is not installed") from exc
    try:
        return bool(HASHER_FACTORY().verify(stored, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


# --------------------------------------------------------------------------------------------- principal
class Principal(str):
    """An authenticated reviewer id with its server-side session (see module docstring)."""

    _token: str
    _scope: str
    _kind: str

    def __new__(cls, reviewer_id: str, *, token: str, scope: str, kind: str) -> Principal:
        obj = super().__new__(cls, reviewer_id)
        obj._token, obj._scope, obj._kind = token, scope, kind
        return obj

    @property
    def token(self) -> str:
        return self._token

    @property
    def kind(self) -> str:
        return self._kind

    def __repr__(self) -> str:                      # never print the token
        return f"Principal({str(self)!r}, kind={self._kind!r})"

    def __reduce__(self) -> Any:                    # copies / pickles degrade to the PLAIN id: no token leaves the
        return (str, (str(self),))                  # process, and a copy is unauthenticated (fails closed)


def _registry_active(paths: LearningPaths, reviewer_id: str) -> bool:
    from src.learning.reviewers import ReviewerRegistry

    r = ReviewerRegistry(paths).state().get(reviewer_id)
    return bool(r and r.active)


def authenticate(paths: LearningPaths, reviewer_id: str, password: str, *,
                 kind: str = "reviewer") -> Principal:
    """Check the password and open a session. ``kind='bootstrap'`` is only for the two-person initialisation
    (the person is not in the registry yet); every other session requires a registered, active reviewer."""
    if not _ID.match(reviewer_id or ""):
        raise AuthError("invalid credentials")
    scope, now = scope_of(paths), time.time()
    with _guard():
        creds = _load("credentials.json")
        rec = creds.get(scope, {}).get(reviewer_id)
        if rec is None or rec.get("revoked") or rec.get("kind") != kind:
            raise AuthError("invalid credentials")
        if rec.get("locked_until", 0) > now:
            raise AuthError("too many failed attempts; try again later")
        if not _check_password(rec["hash"], password):
            fails = [t for t in rec.get("failures", []) if now - t < LOCKOUT_SECONDS] + [now]
            rec["failures"] = fails
            if len(fails) >= MAX_FAILURES:
                rec["locked_until"], rec["failures"] = now + LOCKOUT_SECONDS, []
            _save("credentials.json", creds)
            raise AuthError("invalid credentials")
        rec["failures"] = []
        _save("credentials.json", creds)
        if kind == "reviewer" and not _registry_active(paths, reviewer_id):
            raise AuthError("invalid credentials")       # deactivated / unregistered: same answer, no oracle
        token = secrets.token_urlsafe(32)
        sessions = _load("sessions.json")
        sessions[_token_hash(token)] = {"scope": scope, "reviewer_id": reviewer_id, "kind": kind,
                                        "credential_version": rec["version"], "created": now, "last_seen": now,
                                        "created_utc": utc_now()}
        _save("sessions.json", sessions)
    return Principal(reviewer_id, token=token, scope=scope, kind=kind)


def verify(principal: Any, paths: LearningPaths, *, kinds: tuple[str, ...] = ("reviewer",)) -> dict[str, Any]:
    """Re-validate a principal for a write in ``paths``'s store; returns the authentication record to stamp onto
    the decision. Raises AuthError for anything else (fail closed)."""
    if not isinstance(principal, Principal):
        raise AuthError("authentication required: this store accepts decisions only from an authenticated "
                        "reviewer session, never from a typed reviewer id")
    if principal._kind not in kinds:
        raise AuthError(f"a {principal._kind} session cannot make this decision")
    scope, now = scope_of(paths), time.time()
    if principal._scope != scope:
        raise AuthError("this session belongs to another research store")
    key = _token_hash(principal._token)
    with _guard():
        sessions = _load("sessions.json")
        s = sessions.get(key)
        if s is None or s["reviewer_id"] != str(principal) or s["scope"] != scope:
            raise AuthError("the session is not valid (logged out or never issued)")
        if now - s["created"] > SESSION_MAX_SECONDS or now - s["last_seen"] > SESSION_IDLE_SECONDS:
            del sessions[key]
            _save("sessions.json", sessions)
            raise AuthError("the session has expired; log in again")
        rec = _load("credentials.json").get(scope, {}).get(str(principal))
        if rec is None or rec.get("revoked") or rec.get("version") != s["credential_version"]:
            del sessions[key]
            _save("sessions.json", sessions)
            raise AuthError("the credential was revoked or changed; log in again")
        if principal._kind == "reviewer" and not _registry_active(paths, str(principal)):
            raise AuthError("the reviewer is not an active registry member")
        s["last_seen"] = now
        _save("sessions.json", sessions)
    return {"identity": "authenticated_session", "method": METHOD, "session": key[:16],
            "session_kind": principal._kind, "authenticated_utc": s["created_utc"]}


def resolve(paths: LearningPaths, token: str) -> Principal:
    """The principal of a session token held by the server (e.g. in Streamlit's server-side session state)."""
    with _guard():
        s = _load("sessions.json").get(_token_hash(token or ""))
    if s is None:
        raise AuthError("the session is not valid (logged out or never issued)")
    p = Principal(s["reviewer_id"], token=token, scope=s["scope"], kind=s["kind"])
    verify(p, paths, kinds=(s["kind"],))
    return p


def logout(token: str) -> None:
    with _guard():
        sessions = _load("sessions.json")
        if sessions.pop(_token_hash(token or ""), None) is not None:
            _save("sessions.json", sessions)


def _drop_sessions(sessions: dict[str, Any], scope: str, reviewer_id: str) -> None:
    for k in [k for k, s in sessions.items() if s["scope"] == scope and s["reviewer_id"] == reviewer_id]:
        del sessions[k]


def set_credential(paths: LearningPaths, reviewer_id: str, password: str, *, kind: str,
                   bound_to: str | None = None) -> None:
    """Internal: create or replace a credential (enrolment, two-person initialisation). Callers authorise first."""
    if not _ID.match(reviewer_id or ""):
        raise AuthError(f"invalid reviewer id {reviewer_id!r}")
    h = _hash_password(password)
    scope = scope_of(paths)
    with _guard():
        creds = _load("credentials.json")
        cur = creds.setdefault(scope, {}).get(reviewer_id)
        creds[scope][reviewer_id] = {"hash": h, "kind": kind, "version": (cur or {}).get("version", 0) + 1,
                                     "revoked": False, "created_utc": utc_now(), "bound_to": bound_to}
        _save("credentials.json", creds)
        sessions = _load("sessions.json")
        _drop_sessions(sessions, scope, reviewer_id)
        _save("sessions.json", sessions)


def create_bootstrap_identity(paths: LearningPaths, reviewer_id: str, password: str) -> None:
    """A participant of the two-person initialisation sets their own password, once, while no registry exists.
    Such a session can only take part in the bootstrap. Never overwrites an existing credential."""
    from src.learning.reviewers import ReviewerRegistry

    ReviewerRegistry._valid_id(reviewer_id)
    if ReviewerRegistry(paths).events():
        raise AuthError("the registry exists; new reviewers enrol with a code from an administrator")
    if reviewer_id in _load("credentials.json").get(scope_of(paths), {}):
        raise AuthError(f"an identity {reviewer_id!r} already exists; it is never overwritten")
    set_credential(paths, reviewer_id, password, kind="bootstrap")


def promote_bootstrap_credential(paths: LearningPaths, reviewer_id: str) -> None:
    """After the registry bootstrap, the new administrator's ceremony credential becomes a reviewer credential."""
    scope = scope_of(paths)
    with _guard():
        creds = _load("credentials.json")
        rec = creds.get(scope, {}).get(reviewer_id)
        if rec is None or rec.get("kind") != "bootstrap":
            raise AuthError("no initialisation credential to convert")
        rec["kind"], rec["version"] = "reviewer", rec["version"] + 1
        _save("credentials.json", creds)
        sessions = _load("sessions.json")
        _drop_sessions(sessions, scope, reviewer_id)
        _save("sessions.json", sessions)


def issue_enrolment(paths: LearningPaths, admin: Principal, reviewer_id: str) -> str:
    """One-time code (shown once) with which a registered, active reviewer sets their password."""
    from src.learning.reviewers import ReviewerRegistry

    reg = ReviewerRegistry(paths)
    reg.require(admin, "manage_registry")
    if str(admin) == reviewer_id:
        raise AuthError("an administrator does not issue their own enrolment code")
    if not _registry_active(paths, reviewer_id):
        raise AuthError(f"{reviewer_id!r} is not an active registered reviewer")
    code = secrets.token_urlsafe(18)
    with _guard():
        enr = _load("enrolments.json")
        enr[_token_hash(code)] = {"scope": scope_of(paths), "reviewer_id": reviewer_id, "issued_by": str(admin),
                                  "expires": time.time() + ENROLMENT_SECONDS, "used": False,
                                  "issued_utc": utc_now()}
        _save("enrolments.json", enr)
    return code


def enrol(paths: LearningPaths, reviewer_id: str, code: str, password: str) -> None:
    """The reviewer sets their own password with a one-time enrolment code."""
    key = _token_hash(code or "")
    with _guard():
        enr = _load("enrolments.json")
        e = enr.get(key)
        if (e is None or e["used"] or e["reviewer_id"] != reviewer_id or e["scope"] != scope_of(paths)
                or e["expires"] < time.time()):
            raise AuthError("the enrolment code is not valid")
        e["used"] = True
        _save("enrolments.json", enr)
    if not _registry_active(paths, reviewer_id):
        raise AuthError(f"{reviewer_id!r} is not an active registered reviewer")
    set_credential(paths, reviewer_id, password, kind="reviewer")


def change_password(paths: LearningPaths, principal: Principal, old: str, new: str) -> None:
    verify(principal, paths)
    authenticate(paths, str(principal), old)           # proves knowledge of the old password (opens a session)
    set_credential(paths, str(principal), new, kind="reviewer")


def revoke(paths: LearningPaths, admin: Principal, reviewer_id: str) -> None:
    """Revoke a reviewer's credential and end their sessions (registry deactivation also blocks every session)."""
    from src.learning.reviewers import ReviewerRegistry

    ReviewerRegistry(paths).require(admin, "manage_registry")
    scope = scope_of(paths)
    with _guard():
        creds = _load("credentials.json")
        rec = creds.get(scope, {}).get(reviewer_id)
        if rec is not None:
            rec["revoked"] = True
            _save("credentials.json", creds)
        sessions = _load("sessions.json")
        _drop_sessions(sessions, scope, reviewer_id)
        _save("sessions.json", sessions)


def sign_in_for(store_path: Path | str, paths: LearningPaths, reviewer_id: str, *, kind: str = "reviewer") -> Any:
    """For command-line tools: the typed id for an unprotected store; otherwise ask for the password (never a
    command-line argument) and return the authenticated principal."""
    if not policy.is_protected(store_path):
        return reviewer_id
    return authenticate(paths, reviewer_id, getpass.getpass(f"Password for {reviewer_id}: "), kind=kind)


def require_authenticated(store_path: Path | str, actor: Any, paths: LearningPaths, *,
                          kinds: tuple[str, ...] = ("reviewer",)) -> dict[str, Any] | None:
    """THE enforcement hook of every protected write: None for an unprotected store (earlier behaviour);
    otherwise the verified authentication record, or AuthError."""
    if not policy.is_protected(store_path):
        return None
    return verify(actor, paths, kinds=kinds)


__all__ = ["ENROLMENT_SECONDS", "HASHER_FACTORY", "LOCKOUT_SECONDS", "MAX_FAILURES", "METHOD", "MIN_PASSWORD_LENGTH",
           "SESSION_IDLE_SECONDS", "SESSION_MAX_SECONDS", "AuthError", "AuthUnavailable", "Principal", "authenticate",
           "change_password", "create_bootstrap_identity", "credential_dir", "enrol", "issue_enrolment", "logout", "promote_bootstrap_credential",
           "require_authenticated", "resolve", "revoke", "scope_of", "set_credential", "sign_in_for", "verify"]
