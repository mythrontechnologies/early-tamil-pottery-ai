"""Reviewer registry: who may make which decision, recorded in an append-only, hash-chained ledger.

    python -m src.learning reviewer-add --id AB --role expert --qualification "PhD epigraphy, ..." \
        --granted-by PI --reference "letter 2026-12-01" --by PI --reason "project epigraphist" --commit

Free-text identities are not trusted. A research review is accepted only from a reviewer who is
REGISTERED and ACTIVE here; the reviewer's role and qualification are taken from this registry, not
from what the reviewer types. Every change (registration, role change, deactivation, reactivation)
is an event naming who made it and why; nothing is edited, so the registry's history is the audit
trail.

Roles (authority order) and their default permissions:

    project_annotator  (1)  accept, correct, reject, dispute, mark_unreadable, supersede_own,
                            propose_lexical_entry
                            - observations only: an annotator's accept / correct never makes training data
    expert             (2)  + verify_training_label, supersede_lower, freeze_gold, approve_model,
                              migrate_partition; may also hold approve_lexical_entry, which is
                              WITHHELD by default and granted explicitly (a historical linguist /
                              epigraphist), see DEFAULT_WITHHELD
    senior_expert      (3)  + manage_registry

A registration may grant a SUBSET of the role's permissions (never more). Every registry change
after the bootstrap needs an active reviewer with ``manage_registry``; nobody can register
themself, change their own role, or grant a permission their role does not carry.

**Trust boundary (bootstrap).** :meth:`ReviewerRegistry.bootstrap` creates the first administrator
(a ``senior_expert``) and is the ONLY way to create one without an existing administrator. It is
refused unless all of the following hold: the registry ledger has no event at all (it runs once,
ever); the project has NO research activity of any kind (:func:`src.learning.project.research_activity`:
models / encoders, predictions, reviews, dataset snapshots, gold freezes, migrations, evaluations,
recorded graphs, queues, training-run files, any trace of an earlier registry or project record) -
so deleting the registry on a working project cannot reopen it; and the caller passes
``acknowledge_unauthenticated=True``, accepting :data:`BOOTSTRAP_STATEMENT`. A project that already
has activity is started only through the recorded two-step recovery procedure
(:mod:`src.learning.project`). Whoever runs it, with write access to the project, becomes the
administrator: this is trust-on-first-use, recorded as such in the event, together with a random
project instance id that makes a merge of two independently started clones detectable.

**Decision-time authority.** :meth:`ReviewerRegistry.authorization_context` is what the review
ledger stamps onto every research decision: the registry's chain head and event count at that
moment and the reviewer's role and permissions then. :meth:`ReviewerRegistry.state_at` replays the
registry to any earlier point, so an old decision is judged by the authority it had, and a later role
change or deactivation never silently changes it.

What this does NOT do: authenticate, or verify credentials. The app has no login, so the registry
enforces *authorisation* (which registered identity may do what), not *authentication* (that the
person at the keyboard is that identity). A ``qualification`` is a recorded statement made at
registration (``qualification_status: self_declared_unverified``); no part of this system checks it
against the real world. See docs/IMPLEMENTATION_STATUS.md.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.integrity import IntegrityError, append_line, ledger_path, locked, read_consistent

from . import LearningError, LearningPaths, utc_now

REGISTRY_SCHEMA_VERSION = "1.0.0"
ROLES: dict[str, int] = {"project_annotator": 1, "expert": 2, "senior_expert": 3}
#: Roles whose accept / correct decisions can make an item training data (with the permission).
VERIFYING_ROLES = ("expert", "senior_expert")
_ANNOTATOR = ("accept", "correct", "reject", "dispute", "mark_unreadable", "supersede_own", "propose_lexical_entry",
              "propose_sign_entry")
_EXPERT = (*_ANNOTATOR, "verify_training_label", "supersede_lower", "freeze_gold", "approve_model", "migrate_partition",
           "approve_lexical_entry", "approve_sign_entry", "verify_source", "independent_review", "coordinate_review")
ROLE_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "project_annotator": _ANNOTATOR,
    "expert": _EXPERT,
    "senior_expert": (*_EXPERT, "manage_registry"),
}
PERMISSIONS = tuple(dict.fromkeys(p for ps in ROLE_PERMISSIONS.values() for p in ps))
#: Permissions a role CAN hold but that are not granted by default: they must be named explicitly at
#: registration / role change. Approving historical lexical entries should go to a Tamil historical
#: linguist or epigraphist, not to every expert (src/epigraphy/lexicon.py).
DEFAULT_WITHHELD = ("approve_lexical_entry", "approve_sign_entry", "coordinate_review")
#: Review decision -> the permission it needs.
DECISION_PERMISSION = {"accepted": "accept", "corrected": "correct", "rejected": "reject", "disputed": "dispute",
                       "unreadable": "mark_unreadable"}
EVENTS = ("registered", "role_changed", "deactivated", "reactivated")
#: What the bootstrapping person must accept (recorded verbatim in the bootstrap event).
BOOTSTRAP_STATEMENT = ("This registry cannot verify identities or credentials. The first administrator is trusted on "
                       "first use by whoever can write to the project; qualifications are recorded statements, not "
                       "verified credentials; anyone at the keyboard can act as any registered id.")
QUALIFICATION_STATUS = "self_declared_unverified"
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{0,63}$")
_SOFTWARE_PREFIXES = ("model", "ai", "auto", "bot", "system")


class ReviewerError(LearningError):
    """A reviewer-registry change was refused."""


def authority(role: str | None) -> int:
    return ROLES.get(role or "", 0)


def looks_like_software(reviewer_id: str) -> bool:
    low = reviewer_id.strip().lower()
    return any(low == x or low.startswith((x + ":", x + "_", x + "-")) for x in _SOFTWARE_PREFIXES)


@dataclass
class Reviewer:
    reviewer_id: str
    role: str
    qualification: str
    permissions: tuple[str, ...]
    active: bool = True
    authorization: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def authority(self) -> int:
        return authority(self.role)

    def can(self, permission: str) -> bool:
        return self.active and permission in self.permissions

    def as_record(self) -> dict[str, Any]:
        """What a review / registry event stores about its author."""
        return {"reviewer_id": self.reviewer_id, "role": self.role, "qualification": self.qualification}


class ReviewerRegistry:
    def __init__(self, paths: LearningPaths) -> None:
        self.paths = paths

    @property
    def path(self) -> Path:
        return self.paths.ledgers / "reviewers.jsonl"

    def events(self) -> list[dict[str, Any]]:
        # read under the ledger lock (never a half-written append), after recovery, only if it verifies
        try:
            return [json.loads(x) for x in read_consistent(self.path)]
        except IntegrityError as exc:
            raise ReviewerError(str(exc)) from exc

    def state(self) -> dict[str, Reviewer]:
        """Current reviewers, by replaying every event in order."""
        return self._replay(self.events())

    def state_at(self, n_events: int) -> dict[str, Reviewer]:
        """The registry as it was after its first ``n_events`` events."""
        return self._replay(self.events()[:n_events])

    def chain_at(self, n_events: int) -> str | None:
        """The ledger chain head after ``n_events`` events (None if the registry never had that many)."""
        from src.integrity import GENESIS

        if n_events == 0:
            return GENESIS
        lp = ledger_path(self.path)
        rows = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()] if lp.exists() else []
        return rows[n_events - 1]["chain"] if len(rows) >= n_events else None

    def authorization_context(self, reviewer_id: str) -> tuple[dict[str, Reviewer], dict[str, Any] | None]:
        """(registry state, the decision-time authorisation record of ``reviewer_id``), from ONE
        consistent read under the registry lock. The record (None if not registered) names the
        registry's chain head and event count, the reviewer's registry event numbers, role, permissions
        and whether they are active - and what is NOT established (identity, qualification)."""
        from src.integrity import verify

        with self._locked():
            evs = self.events()
            head = verify(self.path).head if evs else self.chain_at(0)
        st = self._replay(evs)
        r = st.get(reviewer_id.strip())
        if r is None:
            return st, None
        return st, {"registry_fingerprint": head, "registry_events": len(evs),
                    "reviewer_event_refs": [i + 1 for i, e in enumerate(evs) if e["reviewer_id"] == r.reviewer_id],
                    "reviewer_id": r.reviewer_id, "role": r.role, "permissions": list(r.permissions),
                    "active": r.active, "identity": self._identity(reviewer_id),
                    "qualification_status": QUALIFICATION_STATUS}

    @staticmethod
    def _replay(evs: list[dict[str, Any]]) -> dict[str, Reviewer]:
        out: dict[str, Reviewer] = {}
        for e in evs:
            rid = e["reviewer_id"]
            if e["event"] == "registered":
                out[rid] = Reviewer(rid, e["role"], e.get("qualification", ""), tuple(e["permissions"]), True,
                                    dict(e.get("authorization") or {}), [e])
            elif rid in out:
                r = out[rid]
                r.history.append(e)
                if e["event"] == "role_changed":
                    r.role, r.permissions = e["role"], tuple(e["permissions"])
                    r.qualification = e.get("qualification", r.qualification)
                elif e["event"] == "deactivated":
                    r.active = False
                elif e["event"] == "reactivated":
                    r.active = True
        return out

    def _identity(self, actor: Any) -> str:
        from src.governance import auth, policy

        if policy.is_protected(self.path) and isinstance(actor, auth.Principal):
            auth.verify(actor, self.paths)
            return "authenticated_session"
        return "selected_unauthenticated"

    def get(self, reviewer_id: str) -> Reviewer | None:
        return self.state().get(reviewer_id.strip())

    def require(self, reviewer_id: str, permission: str) -> Reviewer:
        """The active reviewer holding ``permission``, or ReviewerError saying why not. Refused while the
        project record and the registry conflict (e.g. two independently started clones were merged)."""
        from src.governance.auth import require_authenticated

        from .project import project_problems

        require_authenticated(self.path, reviewer_id, self.paths)     # protected store: a session, never a typed id
        evs = self.events()
        conflicts = project_problems(self.paths, evs)
        if conflicts:
            raise ReviewerError("project initialisation conflict; no research decision is accepted until it is "
                                "reconciled:\n  - " + "\n  - ".join(conflicts))
        r = self._replay(evs).get(reviewer_id.strip())
        if r is None:
            raise ReviewerError(f"{reviewer_id!r} is not in the reviewer registry ({self.path.name})")
        if not r.active:
            raise ReviewerError(f"reviewer {reviewer_id!r} is inactive")
        if permission not in r.permissions:
            raise ReviewerError(f"reviewer {reviewer_id!r} ({r.role}) lacks the permission {permission!r}")
        return r

    # ---- changes (each one checked and appended under the ledger lock) ---------------------------
    def _check_admin(self, by: str, reason: str) -> str:
        if not by.strip() or not reason.strip():
            raise ReviewerError("a registry change names who made it (by) and why (reason)")
        if not self.state():
            raise ReviewerError("the reviewer registry is empty: it is started once with bootstrap() "
                                "(python -m src.learning reviewer-bootstrap), not with an ordinary registration")
        self.require(by, "manage_registry")
        return "registry_admin"

    def _locked(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return locked(self.path)

    @staticmethod
    def _valid_id(reviewer_id: str) -> str:
        rid = reviewer_id.strip()
        if not _ID.match(rid):
            raise ReviewerError(f"reviewer id {reviewer_id!r} must be 1-64 letters, digits, '.', '_' or '-', "
                                "starting with a letter")
        if looks_like_software(rid):
            raise ReviewerError(f"reviewer id {rid!r} looks like software; a model can never review")
        return rid

    def bootstrap(self, reviewer_id: str, *, qualification: str, reference: str, reason: str,
                  acknowledge_unauthenticated: bool = False, recovery: dict[str, Any] | None = None) -> dict[str, Any]:
        """Create the FIRST administrator (a senior_expert). Once per project, only with the trust-boundary
        acknowledgement, and only on a project with NO research activity - or, with ``recovery``
        (``{"request_id", "inventory_fingerprint", "reviewed_by", "reference"}``), through the recorded
        recovery procedure (:mod:`src.learning.project`)."""
        from .project import (
            check_recovery,
            interrupted_initialization,
            inventory_fingerprint,
            record_initialization,
            research_activity,
        )

        if self.paths.domain != "research":
            raise ReviewerError("the reviewer registry is for research decisions")
        if acknowledge_unauthenticated is not True:
            raise ReviewerError("bootstrap needs acknowledge_unauthenticated=True (--i-understand-unauthenticated): "
                                + BOOTSTRAP_STATEMENT)
        from src.governance import auth, policy

        protected = policy.is_protected(self.path)
        rid = self._valid_id(reviewer_id)
        if protected:
            if recovery is None:
                raise ReviewerError("this research store is initialised only by the two-person procedure: a recovery "
                                    "request, its approval by a second authenticated person, then the bootstrap")
            auth.verify(reviewer_id, self.paths, kinds=("bootstrap",))     # the administrator, authenticated
        if not qualification.strip() or not reference.strip() or not reason.strip():
            raise ReviewerError("a bootstrap records the administrator's stated qualification, a reference and a reason")
        with self._locked():
            if self.events():
                raise ReviewerError("the reviewer registry already exists; bootstrap happens once. New reviewers are "
                                    "registered by an administrator (manage_registry)")
            if recovery is None:
                activity = research_activity(self.paths)
                if activity:
                    raise ReviewerError(
                        "refusing to bootstrap: this project already has research activity "
                        f"({[a['source'] for a in activity]}) but no reviewer registry. Deleting or losing the "
                        "registry never reopens bootstrap: restore reviewers.jsonl (and its .ledger) from version "
                        "control, or follow the recorded recovery procedure (python -m src.learning "
                        "bootstrap-recovery-request, then reviewer-bootstrap --recovery-request ...)")
                init = record_initialization(self.paths, administrator=rid, mode="ordinary", activity=activity)
                source, extra = "bootstrap", {}
            else:
                req = check_recovery(self.paths, recovery, rid, require_approval=protected)
                activity = research_activity(self.paths, include_project=False)
                # an initialisation interrupted before the registry line was written is completed, not repeated
                init = interrupted_initialization(self.paths, recovery) or record_initialization(
                    self.paths, administrator=rid, mode="recovery", activity=activity, recovery=recovery)
                source = "bootstrap_recovery"
                extra = {"recovery": {"request_id": req["request_id"], "requested_by": req["requested_by"],
                                      "reviewed_by": str(recovery["reviewed_by"]).strip(),
                                      "reference": str(recovery["reference"]).strip(),
                                      "inventory_fingerprint": inventory_fingerprint(activity)}}
            rec = self._append({"event": "registered", "reviewer_id": rid, "role": "senior_expert",
                                 "qualification": qualification.strip(), "qualification_status": QUALIFICATION_STATUS,
                                 "permissions": list(ROLE_PERMISSIONS["senior_expert"]),
                                 "authorization": {"granted_by": rid, "reference": reference.strip()},
                                 "by": rid, "reason": reason.strip(), "source": source,
                                 "project_instance_id": init["project_instance_id"],
                                 "trust": "trust_on_first_use_unauthenticated", "statement": BOOTSTRAP_STATEMENT,
                                 **extra})
        if protected:
            auth.promote_bootstrap_credential(self.paths, rid)
        return rec

    def _append(self, event: dict[str, Any]) -> dict[str, Any]:
        rec = {"registry_schema_version": REGISTRY_SCHEMA_VERSION, "domain": self.paths.domain,
               "created_utc": utc_now(), **event}
        append_line(self.path, json.dumps(rec, ensure_ascii=False, sort_keys=True))
        return rec

    @staticmethod
    def _permissions(role: str, permissions: list[str] | None) -> list[str]:
        if role not in ROLES:
            raise ReviewerError(f"unknown role {role!r}; use one of {tuple(ROLES)}")
        allowed = ROLE_PERMISSIONS[role]
        if permissions is None:
            return [p for p in allowed if p not in DEFAULT_WITHHELD]
        extra = sorted(set(permissions) - set(allowed))
        if extra:
            raise ReviewerError(f"role {role} cannot be granted {extra}")
        return [p for p in allowed if p in permissions]

    def register(self, reviewer_id: str, *, role: str, qualification: str = "", granted_by: str, reference: str,
                 by: str, reason: str, permissions: list[str] | None = None) -> dict[str, Any]:
        """Register a new reviewer: an active administrator (``manage_registry``) registers SOMEONE ELSE.
        An empty registry is started with :meth:`bootstrap`, never here."""
        if self.paths.domain != "research":
            raise ReviewerError("the reviewer registry is for research decisions; synthetic reviews are the "
                                "simulated oracle")
        rid = self._valid_id(reviewer_id)
        perms = self._permissions(role, permissions)
        if role in VERIFYING_ROLES and not qualification.strip():
            raise ReviewerError(f"a {role} is registered with a qualification")
        if not granted_by.strip() or not reference.strip():
            raise ReviewerError("an authorisation names who granted it and a reference (letter, minute, contract ...)")
        if by.strip() == rid:
            raise ReviewerError("nobody registers themself (the first administrator is created by bootstrap)")
        with self._locked():
            source = self._check_admin(by, reason)
            if rid in self.state():
                raise ReviewerError(f"{rid} is already registered; use change_role / reactivate")
            return self._append({"event": "registered", "reviewer_id": rid, "role": role,
                                 "qualification": qualification.strip(), "qualification_status": QUALIFICATION_STATUS,
                                 "permissions": perms, "authorization": {"granted_by": granted_by.strip(),
                                                                         "reference": reference.strip()},
                                 "by": by.strip(), "reason": reason.strip(), "source": source})

    def change_role(self, reviewer_id: str, *, role: str, by: str, reason: str, qualification: str | None = None,
                    permissions: list[str] | None = None) -> dict[str, Any]:
        cur = self.get(reviewer_id)
        if cur is None:
            raise ReviewerError(f"{reviewer_id!r} is not registered")
        perms = self._permissions(role, permissions)
        qual = (qualification if qualification is not None else cur.qualification).strip()
        if role in VERIFYING_ROLES and not qual:
            raise ReviewerError(f"a {role} needs a qualification")
        if by.strip() == cur.reviewer_id:
            raise ReviewerError("a reviewer cannot change their own role")
        with self._locked():
            self._check_admin(by, reason)
            return self._append({"event": "role_changed", "reviewer_id": cur.reviewer_id, "from_role": cur.role,
                                 "role": role, "qualification": qual, "qualification_status": QUALIFICATION_STATUS,
                                 "permissions": perms, "by": by.strip(), "reason": reason.strip()})

    def deactivate(self, reviewer_id: str, *, by: str, reason: str) -> dict[str, Any]:
        cur = self.get(reviewer_id)
        if cur is None or not cur.active:
            raise ReviewerError(f"{reviewer_id!r} is not an active registered reviewer")
        with self._locked():
            self._check_admin(by, reason)
            st = self.state()
            admins = [r for r in st.values() if r.can("manage_registry") and r.reviewer_id != cur.reviewer_id]
            if cur.can("manage_registry") and not admins:
                raise ReviewerError("refusing to deactivate the last active registry administrator")
            return self._append({"event": "deactivated", "reviewer_id": cur.reviewer_id, "by": by.strip(),
                                 "reason": reason.strip()})

    def reactivate(self, reviewer_id: str, *, by: str, reason: str) -> dict[str, Any]:
        cur = self.get(reviewer_id)
        if cur is None or cur.active:
            raise ReviewerError(f"{reviewer_id!r} is not an inactive registered reviewer")
        if by.strip() == cur.reviewer_id:
            raise ReviewerError("a reviewer cannot reactivate themself")
        with self._locked():
            self._check_admin(by, reason)
            return self._append({"event": "reactivated", "reviewer_id": cur.reviewer_id, "by": by.strip(),
                                 "reason": reason.strip()})


def require_actor(paths: LearningPaths, actor: str, permission: str) -> dict[str, Any] | None:
    """Research: the registered, active ``actor`` must hold ``permission`` (returns their record).
    Synthetic: the simulation names its actor; no registry exists, so None is returned."""
    if paths.domain != "research":
        if not actor.strip():
            raise ReviewerError("the action names who took it")
        return None
    return ReviewerRegistry(paths).require(actor, permission).as_record()


__all__ = [
    "BOOTSTRAP_STATEMENT",
    "DECISION_PERMISSION",
    "DEFAULT_WITHHELD",
    "EVENTS",
    "PERMISSIONS",
    "QUALIFICATION_STATUS",
    "ROLES",
    "ROLE_PERMISSIONS",
    "VERIFYING_ROLES",
    "Reviewer",
    "ReviewerError",
    "ReviewerRegistry",
    "authority",
    "looks_like_software",
    "require_actor",
]
