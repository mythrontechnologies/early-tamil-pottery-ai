"""Exploratory recognition from the command line.

    python -m src.exploratory live <photo> --dry-run                  # prepare + evidence, no API call
    python -m src.exploratory live <photo> --yes                      # one recognition (2 requests)
    python -m src.exploratory live <photo> --compare contextual,describe_first --yes
    python -m src.exploratory status                                  # credentials kind, model, label status

Credentials are never printed: only which kind the SDK would use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.governance import access

from . import live
from . import recognise as rec


def _status(_: argparse.Namespace) -> int:
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    from .evaluation import corpus_label_status

    kind, problem = rec.credentials_source()
    print(f"credentials: {kind or 'none'}{(' - ' + problem) if problem else ''}")
    print(f"available: {not rec.unavailable_reason()}  {rec.unavailable_reason()}")
    print(f"model: {rec.AnthropicProvider().model}  prompt version: {rec.PROMPT_VERSION}  "
          f"server-side fallback: {'on' if rec.AnthropicProvider().fallback else 'off'}")
    records = read_jsonl(RESEARCH_RECORDS_PATH) if RESEARCH_RECORDS_PATH.exists() else []
    print(f"labels: {corpus_label_status(records)['message']}")
    return 0


def _live(args: argparse.Namespace) -> int:
    prompts = [p.strip() for p in (args.compare or args.prompt).split(",") if p.strip()]
    unknown = [p for p in prompts if p not in rec.PROMPTS]
    if unknown:
        print(f"unknown prompt variant(s) {unknown}; known: {sorted(rec.PROMPTS)}", file=sys.stderr)
        return 2
    try:
        state = live.prepare(Path(args.photo), region=args.region, model=args.model or rec.AnthropicProvider().model)
    except (live.LiveRunError, access.Withheld, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    text, maximum = live.estimate_text(state, prompts=prompts, locate=args.locate)
    print(text)
    if args.dry_run:
        out = live.run(state, out_root=Path(args.out), prompts=prompts, dry_run=True)
        print(f"dry run: evidence written to {out}")
        return 0
    if args.max_usd is not None and maximum > args.max_usd:
        print(f"refused: the maximum estimate ${maximum:.2f} exceeds --max-usd {args.max_usd}", file=sys.stderr)
        return 2
    if not args.yes:
        print("not sent: add --yes to make these billable requests", file=sys.stderr)
        return 3
    provider = rec.configured_provider()
    if provider is None:
        print(f"refused: {rec.unavailable_reason()}", file=sys.stderr)
        return 2
    if args.model:
        provider = rec.AnthropicProvider(args.model)
    try:
        out = live.run(state, out_root=Path(args.out), prompts=prompts, locate=args.locate, provider=provider)
    except rec.RecognitionError as exc:
        print(f"no reading: {exc}", file=sys.stderr)
        return 1
    print(f"evidence written to {out}")
    print((out / "uncertainty_report.md").read_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.exploratory", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="credentials kind, model and label status (no API call)")
    s.set_defaults(func=_status)
    lv = sub.add_parser("live", help="controlled live recognition with an evidence bundle")
    lv.add_argument("photo")
    lv.add_argument("--region", default="auto", help="'auto' (top candidate) or x,y,w,h fractions of the photograph")
    lv.add_argument("--prompt", default=rec.DEFAULT_PROMPT, help=f"one of {sorted(rec.PROMPTS)}")
    lv.add_argument("--compare", help="comma-separated prompt variants to compare on the same region")
    lv.add_argument("--locate", action="store_true", help="also ask the model where the writing is (1 more request)")
    lv.add_argument("--model", help=f"model id (default {rec.DEFAULT_MODEL} or ${rec.MODEL_ENV})")
    lv.add_argument("--out", default=str(live.OUT_ROOT), help="bundle root (must not be under data/)")
    lv.add_argument("--dry-run", action="store_true", help="prepare and write evidence without any API call")
    lv.add_argument("--yes", action="store_true", help="confirm the billable requests after the estimate")
    lv.add_argument("--max-usd", type=float, help="refuse when the maximum estimate exceeds this")
    lv.set_defaults(func=_live)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
