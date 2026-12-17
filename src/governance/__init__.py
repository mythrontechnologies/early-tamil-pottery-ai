"""Research governance enforcement (Milestone 12.4).

* :mod:`.policy`         which stores are protected (the project's real research metadata under ``data/metadata``)
* :mod:`.auth`           authenticated reviewer identity: Argon2id credentials outside the repository, server-side
                         sessions (expiry, logout, revocation) and the :class:`~.auth.Principal` that protected writes
                         require instead of a typed reviewer id
* :mod:`.blind_review`   the two-reviewer blind workflow (stage-1 packet, locked submissions, amendments, adjudication
                         gate) on an append-only, hash-chained ledger
* :mod:`.sign_inventory` the evidence-gated Tamil-Brahmi sign inventory (Milestone 12.3 schema and states) on an
                         append-only, hash-chained ledger; the ONLY source of approved sign mappings
"""

from __future__ import annotations
