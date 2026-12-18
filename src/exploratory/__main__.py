"""Exploratory recognition from the command line.

    python -m src.exploratory status                                  # provider, key kind, SDK, model, label status
    python -m src.exploratory diagnose [--smoke-test]                 # live provider & model check (no image sent)
    python -m src.exploratory live <photo> --dry-run                  # prepare + evidence, no API call
    python -m src.exploratory live <photo> --yes                      # one recognition (2 requests)
    python -m src.exploratory live <photo> --compare contextual,describe_first --yes

Credentials are never printed: only which kind the SDK would use.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.governance import access

from . import live
from . import recognise as rec


def _status(_: argparse.Namespace) -> int:
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    from .evaluation import corpus_label_status

    prov = rec.selected_provider_name()
    kind, problem = rec.credentials_source(prov)
    reason = rec.unavailable_reason(prov)
    model = rec.configured_model_id(prov)
    sdk_ver = rec.sdk_version(prov) or "not installed"
    print(f"provider: {rec.provider_display_name(prov)} ({prov})  sdk: {sdk_ver}")
    print(f"credentials: {kind or 'none'}{(' - ' + problem) if problem else ''}")
    print(f"available: {not reason}  {reason}")
    print(f"model: {model}  prompt version: {rec.PROMPT_VERSION}")
    if prov == "ollama":
        from .providers import DEFAULT_OLLAMA_BASE_URL
        report = rec.diagnose_provider(prov, check_model=True)
        print(f"endpoint: {report.get('endpoint', DEFAULT_OLLAMA_BASE_URL)}")
        print(f"server available: {report.get('server_available')}")
        print(f"model available: {report.get('model_available')}")
        print(f"vision capability: {report.get('vision_capable')}")
        print(f"status: {'READY' if report.get('ready') else 'UNAVAILABLE'}")
    for warn in rec.provider_warnings(prov):
        print(f"warning: {warn}")
    records = read_jsonl(RESEARCH_RECORDS_PATH) if RESEARCH_RECORDS_PATH.exists() else []
    print(f"labels: {corpus_label_status(records)['message']}")
    return 0


def _diagnose(args: argparse.Namespace) -> int:
    report = rec.diagnose_provider(
        check_model=not args.no_model_check,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ready"] else 1


def _live(args: argparse.Namespace) -> int:
    prompts = [p.strip() for p in (args.compare or args.prompt).split(",") if p.strip()]
    unknown = [p for p in prompts if p not in rec.PROMPTS]
    if unknown:
        print(f"unknown prompt variant(s) {unknown}; known: {sorted(rec.PROMPTS)}", file=sys.stderr)
        return 2
    prov_name = rec.selected_provider_name()
    model = args.model or rec.configured_model_id(prov_name)
    try:
        state = live.prepare(Path(args.photo), region=args.region, model=model, provider_name=prov_name)
    except (live.LiveRunError, access.Withheld, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    text, maximum = live.estimate_text(state, prompts=prompts, locate=args.locate)
    print(text)
    if args.dry_run:
        out = live.run(state, out_root=Path(args.out), prompts=prompts, dry_run=True)
        print(f"dry run: evidence written to {out}")
        return 0
    if args.max_usd is not None and (maximum is None or maximum > args.max_usd):
        msg = (
            f"refused: cannot enforce --max-usd {args.max_usd} when provider cost tier is unknown"
            if maximum is None
            else f"refused: the maximum estimate ${maximum:.2f} exceeds --max-usd {args.max_usd}"
        )
        print(msg, file=sys.stderr)
        return 2
    if not args.yes:
        print("not sent: add --yes to confirm external transmission and send these requests", file=sys.stderr)
        return 3
    provider = rec.configured_provider(prov_name)
    if provider is None:
        print(f"refused: {rec.unavailable_reason(prov_name)}", file=sys.stderr)
        return 2
    if args.model:
        try:
            provider = rec.build_provider(prov_name, model=args.model)
        except rec.RecognitionError as exc:
            print(f"refused [{exc.code}]: {exc}", file=sys.stderr)
            return 2
    try:
        out = live.run(state, out_root=Path(args.out), prompts=prompts, locate=args.locate, provider=provider)
    except rec.RecognitionError as exc:
        print(f"no reading [{exc.code}]: {exc}", file=sys.stderr)
        if exc.next_action:
            print(f"next action: {exc.next_action}", file=sys.stderr)
        return 1
    print(f"evidence written to {out}")
    print((out / "uncertainty_report.md").read_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.exploratory", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status", help="provider, credentials kind, model and label status (no API call)")
    s.set_defaults(func=_status)
    dg = sub.add_parser("diagnose", help="safe provider diagnostic (no image sent; optional text smoke test)")
    dg.add_argument("--smoke-test", action="store_true", help="send one minimal text-only smoke-test request")
    dg.add_argument("--no-model-check", action="store_true", help="skip checking model metadata endpoint")
    dg.set_defaults(func=_diagnose)
    lv = sub.add_parser("live", help="controlled live recognition with an evidence bundle")
    lv.add_argument("photo")
    lv.add_argument("--region", default="auto", help="'auto' (top candidate) or x,y,w,h fractions of the photograph")
    lv.add_argument("--prompt", default=rec.DEFAULT_PROMPT, help=f"one of {sorted(rec.PROMPTS)}")
    lv.add_argument("--compare", help="comma-separated prompt variants to compare on the same region")
    lv.add_argument("--locate", action="store_true", help="also ask the model where the writing is (1 more request)")
    lv.add_argument("--model", help=f"model id (default ${rec.GEMINI_MODEL_ENV} or {rec.DEFAULT_GEMINI_MODEL})")
    lv.add_argument("--out", default=str(live.OUT_ROOT), help="bundle root (must not be under data/)")
    lv.add_argument("--dry-run", action="store_true", help="prepare and write evidence without any API call")
    lv.add_argument("--yes", action="store_true", help="confirm external API requests after disclosure/estimate")
    lv.add_argument("--max-usd", type=float, help="refuse when the maximum estimate exceeds this or is unknown")
    lv.set_defaults(func=_live)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
