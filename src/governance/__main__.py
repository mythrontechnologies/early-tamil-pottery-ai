"""Coordinator and reviewer commands for blind review and the sign inventory.

    python -m src.governance blind-open-round --as COORD --round R1 --images wmc_1 wmc_2
    python -m src.governance blind-assign     --as COORD --round R1 --image wmc_1 --reviewers A B
    python -m src.governance blind-progress   --as COORD --round R1
    python -m src.governance blind-case       --as ADJ   --round R1 --image wmc_1
    python -m src.governance blind-adjudicate --as ADJ   --round R1 --image wmc_1 --inscription YES --script uncertain --rationale ... --references ...
    python -m src.governance sign-evidence    --as ID --json evidence.json
    python -m src.governance sign-verify-evidence --as ID --id EVD-0001
    python -m src.governance sign-propose     --as ID --json entry.json --reason ...
    python -m src.governance sign-confirm-sources --as ID --sign TB-SIGN-0001
    python -m src.governance sign-request-review  --as ID --sign ... --reviewers A B
    python -m src.governance sign-verify      --as ID --sign ... --decision approve --rationale ...
    python -m src.governance sign-approve | sign-adjudicate | sign-reject | sign-release
    python -m src.governance sign-status

Every writing command asks for the password of ``--as`` (never on the command line) and authenticates for that one
command; the session is closed afterwards. Writes go to the project's research store.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from src.epigraphy.lexicon import EpigraphyPaths
from src.learning import LearningError, LearningPaths

from . import auth
from .blind_review import BlindReview
from .sign_inventory import SignInventory

EXIT_OK, EXIT_USAGE = 0, 2


def _who(paths: LearningPaths, reviewer_id: str) -> auth.Principal:
    return auth.authenticate(paths, reviewer_id, getpass.getpass(f"Password for {reviewer_id}: "))


def _json(path: str) -> dict[str, Any]:
    return dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m src.governance", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name: str, *args: tuple[str, dict[str, Any]], authed: bool = True) -> None:
        s = sub.add_parser(name)
        if authed:
            s.add_argument("--as", dest="actor", required=True, help="your registered reviewer id")
        for flag, kw in args:
            s.add_argument(flag, **kw)

    req: dict[str, Any] = {"required": True}
    cmd("blind-open-round", ("--round", req), ("--images", {"nargs": "+", "required": True}))
    cmd("blind-assign", ("--round", req), ("--image", req), ("--reviewers", {"nargs": 2, "required": True}))
    cmd("blind-progress", ("--round", req))
    cmd("blind-case", ("--round", req), ("--image", req))
    cmd("blind-adjudicate", ("--round", req), ("--image", req), ("--inscription", req), ("--script", req),
        ("--rationale", req), ("--references", {"default": "visual inspection only"}))
    cmd("sign-evidence", ("--json", req))
    cmd("sign-verify-evidence", ("--id", req))
    cmd("sign-propose", ("--json", req), ("--reason", req))
    cmd("sign-confirm-sources", ("--sign", req))
    cmd("sign-request-review", ("--sign", req), ("--reviewers", {"nargs": "+", "required": True}))
    cmd("sign-verify", ("--sign", req), ("--decision", {"required": True, "choices": ("approve", "request_changes", "dispute", "reject")}),
        ("--rationale", req))
    cmd("sign-approve", ("--sign", req))
    cmd("sign-adjudicate", ("--sign", req), ("--decision", req), ("--rationale", req))
    cmd("sign-reject", ("--sign", req), ("--reason", req))
    cmd("sign-release", ("--reason", req))
    cmd("sign-status", authed=False)
    return ap


def run(args: argparse.Namespace, paths: LearningPaths) -> int:
    ep = EpigraphyPaths(paths)
    review, signs = BlindReview(ep), SignInventory(ep)
    if args.cmd == "sign-status":
        st = signs.state()
        print(f"entries {len(st['entries'])}, evidence {len(st['evidence'])}, released editions {len(st['editions'])}")
        for k, e in st["entries"].items():
            print(f"  {k}  {e['status']}")
        return EXIT_OK
    who = _who(paths, args.actor)
    try:
        out: Any
        c = args.cmd
        if c == "blind-open-round":
            out = review.open_round(who, args.round, args.images)
        elif c == "blind-assign":
            out = review.assign(who, args.round, args.image, args.reviewers)
        elif c == "blind-progress":
            out = review.progress(who, args.round)
        elif c == "blind-case":
            out = review.adjudication_case(who, args.round, args.image)
        elif c == "blind-adjudicate":
            out = review.adjudicate(who, args.round, args.image, inscription_present=args.inscription,
                                    script_identification=args.script, rationale=args.rationale, references=args.references)
        elif c == "sign-evidence":
            out = signs.record_evidence(who, _json(args.json))
        elif c == "sign-verify-evidence":
            out = signs.verify_evidence(who, args.id)
        elif c == "sign-propose":
            out = signs.propose_entry(who, _json(args.json), reason=args.reason)
        elif c == "sign-confirm-sources":
            out = signs.confirm_sources(who, args.sign)
        elif c == "sign-request-review":
            out = signs.request_review(who, args.sign, args.reviewers)
        elif c == "sign-verify":
            out = signs.record_verification(who, args.sign, decision=args.decision, rationale=args.rationale)
        elif c == "sign-approve":
            out = signs.approve(who, args.sign)
        elif c == "sign-adjudicate":
            out = signs.adjudicate(who, args.sign, decision=args.decision, rationale=args.rationale)
        elif c == "sign-reject":
            out = signs.reject(who, args.sign, reason=args.reason)
        else:
            out = signs.release_edition(who, reason=args.reason)
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    finally:
        auth.logout(who.token)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args, LearningPaths.for_domain("research"))
    except LearningError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
