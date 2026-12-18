"""Command-line interface for the hybrid learning system.

    python -m src.learning status      [--domain research|synthetic] [--json]
    python -m src.learning reviewers                                        # the reviewer registry
    python -m src.learning reviewer-bootstrap --id ID --qualification Q --reference REF --reason TEXT
                                       --i-understand-unauthenticated [--commit]   # once: the first administrator
                                       [--recovery-request ID --inventory-fingerprint FP --reviewed-by NAME
                                        --recovery-reference REF]                  # project with activity: recovery
    python -m src.learning bootstrap-recovery-request --by NAME --reason TEXT [--commit]   # recovery step 1
    python -m src.learning project-status                                   # initialisation state + conflicts
    python -m src.learning reviewer-add --id ID --role R [--qualification Q] --granted-by ID --reference REF
                                       --by ADMIN --reason TEXT [--commit]
    python -m src.learning reviewer-role --id ID --role R --by ID --reason TEXT [--qualification Q] [--commit]
    python -m src.learning reviewer-deactivate|reviewer-reactivate --id ID --by ID --reason TEXT [--commit]
    python -m src.learning validate    [--domain ...]                       # ledger integrity
    python -m src.learning integrity-check [--domain ...] [--backups DIR]   # ledgers, holds, incidents, queues, backups
    python -m src.learning adopt-queues --by ID --reason TEXT [--commit]    # manifest queues written before 10.2
    python -m src.learning backup-manifest --backup DIR --by ID --reason TEXT [--commit]   # adopt an older backup
    python -m src.learning variants    <image> [--max-side N] [--out DIR]   # OpenCV variants + configs
    python -m src.learning propose     [--limit N]                          # research region proposals
    python -m src.learning ssl         [--domain ...] [--epochs N] [--steps N] [--batch N] [--arch A] [--include-supporting]
                                       [--resume models/learning/ssl/ssl_<stamp>]   # continue an interrupted run
    python -m src.learning queue       [--domain ...] [--task glyph|region] [--strategy active|random] [--batch N]
    python -m src.learning review      --item ID --decision D --reviewer ID [--supersedes REVIEW_ID]
                                       [--prediction ID] [--label L] [--reading TEXT:CONF:SOURCE ...]
                                       [--evidence TYPE:NOTE ...] [--notes T] [--seconds S] [--commit]
    python -m src.learning gold-freeze --task T --artifacts A,B,... --by ID --reason TEXT [--commit]   # adds; never shrinks
    python -m src.learning partition-migrate --task T --artifacts A,... --to train|val|gold_test --by ID --reason TEXT [--commit]
    python -m src.learning dataset     [--domain ...] [--task T] [--group-by artifact|site] [--commit]
    python -m src.learning train       [--domain ...] [--task T] [--strategy from_scratch|replay|naive] --operator ID
                                       [--ssl-encoder PATH] [--experiment-approved-by ID --experiment-reason TEXT]
    python -m src.learning regate      --version V                          # re-evaluate against the current model
    python -m src.learning record-provenance --version V --by ID --reason TEXT [--commit]   # encoder exposure migration
    python -m src.learning verify-evaluation --version V --by ID            # re-compute the evidence from the weights
    python -m src.learning promote     --version V --approver ID [--note T]   # verifies the evidence first
    python -m src.learning audit-promotions [--task T]                      # re-verify every promotion (read-only)
    python -m src.learning reject      --version V --by ID --reason TEXT
    python -m src.learning rollback    --task T --to V --by ID --reason TEXT
    python -m src.learning experiments [--quick]                            # SYNTHETIC experiments A-C

Writes that record a human decision (review, reviewer registry, gold-freeze, partition-migrate,
dataset, record-provenance) are DRY RUNS unless ``--commit``.
Exit codes: 0 ok, 2 usage / refused, 3 awaiting data (nothing trained or written).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from src.console import utf8_console
from src.dataset.schema import ROOT as ROOT_DIR

EXIT_OK, EXIT_USAGE, EXIT_AWAITING = 0, 2, 3


#: command -> the argument naming who decides. In the research store that person must be signed in.
IDENTITY_ARGS = {"adopt-queues": "by", "reviewer-bootstrap": "id", "bootstrap-recovery-request": "by",
                 "bootstrap-recovery-approve": "by", "reviewer-add": "by", "reviewer-role": "by",
                 "reviewer-deactivate": "by", "reviewer-reactivate": "by", "review": "reviewer", "gold-freeze": "by",
                 "partition-migrate": "by", "record-provenance": "by", "train": "experiment_approved_by",
                 "verify-evaluation": "by", "promote": "approver", "reject": "by", "rollback": "by"}
CEREMONY = ("reviewer-bootstrap", "bootstrap-recovery-request", "bootstrap-recovery-approve")


def _authenticate(args: argparse.Namespace) -> Any:
    """Replace the typed identity of a writing command with an authenticated session (password prompt).
    Dry runs write nothing and need none. Returns the principal (to close afterwards) or None."""
    from src.governance import auth

    from . import LearningPaths

    attr = IDENTITY_ARGS.get(args.cmd_name)
    who = getattr(args, attr, None) if attr else None
    if not attr or not who or (hasattr(args, "commit") and not args.commit):
        return None
    paths = LearningPaths.for_domain(getattr(args, "domain", "research"))
    actor = auth.sign_in_for(paths.ledgers, paths, who, kind="bootstrap" if args.cmd_name in CEREMONY else "reviewer")
    setattr(args, attr, actor)
    return actor if isinstance(actor, auth.Principal) else None


def cmd_bootstrap_identity(args: argparse.Namespace) -> int:
    """Initialisation only: a participant of the two-person procedure sets their own password (once)."""
    import getpass

    from src.governance import auth

    from .reviewers import ReviewerRegistry

    paths = _paths(args)
    if ReviewerRegistry(paths).events():
        print("refused: the registry exists; new reviewers enrol with a code from an administrator")
        return EXIT_USAGE
    first = getpass.getpass(f"New password for {args.id}: ")
    if first != getpass.getpass("Repeat it: "):
        print("refused: the passwords differ")
        return EXIT_USAGE
    auth.create_bootstrap_identity(paths, args.id, first)
    print(f"initialisation identity {args.id} created (outside the repository); it can only take part in the bootstrap")
    return EXIT_OK


def cmd_bootstrap_recovery_approve(args: argparse.Namespace) -> int:
    from .project import approve_recovery

    paths = _paths(args)
    if not args.commit:
        print(f"DRY RUN: would record {args.by}'s approval of {args.request}; add --commit")
        return EXIT_OK
    approve_recovery(paths, request_id=args.request, inventory_fingerprint_=args.inventory_fingerprint,
                     approved_by=args.by, reference=args.reference)
    print(f"recorded the second person's approval of {args.request}")
    return EXIT_OK


def cmd_enrolment_code(args: argparse.Namespace) -> int:
    from src.governance import auth

    paths = _paths(args)
    admin = auth.sign_in_for(paths.ledgers, paths, args.by)
    if not isinstance(admin, auth.Principal):
        print("refused: enrolment codes exist only for the research store")
        return EXIT_USAGE
    try:
        print("One-time enrolment code (give it to the reviewer in person; shown only once):")
        print(auth.issue_enrolment(paths, admin, args.id))
    finally:
        auth.logout(admin.token)
    return EXIT_OK


def cmd_enrol(args: argparse.Namespace) -> int:
    import getpass

    from src.governance import auth

    auth.enrol(_paths(args), args.id, getpass.getpass("Enrolment code: "), getpass.getpass("New password: "))
    print("password set")
    return EXIT_OK


def _paths(args: argparse.Namespace) -> Any:
    from . import LearningPaths

    return LearningPaths.for_domain(args.domain)


def _dump(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_status(args: argparse.Namespace) -> int:
    from .service import status

    st = status(_paths(args))
    if args.json:
        _dump(st)
        return EXIT_OK
    if st.get("marker"):
        print(st["marker"])
        print(st["note"])
    print(f"domain: {st['domain']}   predictions: {st['predictions']}   reviews: {st['reviews']}   "
          f"reviewers: {len(st['reviewers'])}")
    if st["integrity_problems"]:
        print("INTEGRITY PROBLEMS:\n  " + "\n  ".join(st["integrity_problems"]))
    for task, t in st["tasks"].items():
        cur = t["current_model"]
        print(f"\n[{task}] items {t['items']}  verified {t['verified']}  states {t['states']}")
        print(f"  dataset versions: {len(t['dataset_versions'])}"
              + (f" (latest v{t['dataset_versions'][-1]['version']}: {t['dataset_versions'][-1]['counts']})"
                 if t["dataset_versions"] else ""))
        print(f"  gold test: {t['gold_test']['entry_id'] + ' (' + str(len(t['gold_test']['artifact_ids'])) + ' artifacts)' if t['gold_test'] else 'not frozen'}")
        print(f"  models: {len(t['models'])} registered; current: {cur['version_id'] if cur else 'none'}; "
              f"training: {t['training']}")
        print(f"  ssl encoders: {len(t['ssl_encoders'])}")
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    from .ledger import validate_ledgers

    probs = validate_ledgers(_paths(args))
    print("ledgers intact" if not probs else "PROBLEMS:\n  " + "\n  ".join(probs))
    return EXIT_OK if not probs else EXIT_USAGE


def cmd_integrity_check(args: argparse.Namespace) -> int:
    from src.integrity import incidents

    from .ledger import validate_ledgers
    from .manifests import verify_backups, verify_queues
    from .project import project_problems

    paths = _paths(args)
    ok = True
    probs = validate_ledgers(paths)
    print("ledgers: " + ("intact" if not probs else "PROBLEMS:\n  " + "\n  ".join(probs)))
    ok &= not probs
    holds = sorted(p.name for p in paths.ledgers.glob("*.recovery_hold")) if paths.ledgers.is_dir() else []
    print(f"recovery holds: {holds or 'none'}")
    ok &= not holds
    inc = incidents(paths.predictions)
    print(f"recovery incidents recorded: {len(inc)}")
    for e in inc:
        print(f"  {e.get('utc')} {e.get('file')} {e.get('event')} {e.get('kind', e.get('action'))} -> {e.get('status')}")
    pp = project_problems(paths)
    print("project: " + ("consistent" if not pp else "CONFLICT:\n  " + "\n  ".join(pp)))
    ok &= not pp
    q = verify_queues(paths)
    print(f"queues: {q['files']} manifested, missing {q['missing']}, changed {q['changed']}, "
          f"unmanifested {q['unmanifested']}, adopted {len(q['adopted'])}")
    ok &= q["ok"]
    root = Path(args.backups) if args.backups else ROOT_DIR / "outputs" / "backups"
    for b in verify_backups(root):
        legacy = b.get("legacy_sha256")
        print(f"backup {b['backup']}: {'OK' if b['ok'] else 'PROBLEMS'}" + (" (adopted manifest)" if b.get("adopted") else "")
              + ("" if b["ok"] else f" {b['problems'][:5]}")
              + (f"; legacy .sha256: {'ok' if legacy['ok'] else legacy}" if legacy else ""))
        ok &= b["ok"]
    return EXIT_OK if ok else EXIT_USAGE


def cmd_adopt_queues(args: argparse.Namespace) -> int:
    from .manifests import adopt_queues, verify_queues

    paths = _paths(args)
    todo = verify_queues(paths)["unmanifested"]
    if not args.commit:
        print(f"DRY RUN: would record a manifest (hashed now, marked adopted) for {todo}; add --commit")
        return EXIT_OK
    rows = adopt_queues(paths, by=args.by, reason=args.reason)
    print(f"adopted {len(rows)} queue file(s)")
    return EXIT_OK


def cmd_backup_manifest(args: argparse.Namespace) -> int:
    from .manifests import backup_manifest_path, manifest_existing_backup

    d = Path(args.backup)
    if not args.commit:
        print(f"DRY RUN: would write {backup_manifest_path(d)} (the backup itself is not touched); add --commit")
        return EXIT_OK
    m = manifest_existing_backup(d, by=args.by, reason=args.reason)
    print(f"wrote {backup_manifest_path(d).name}: {len(m['files'])} files")
    return EXIT_OK


def cmd_variants(args: argparse.Namespace) -> int:
    from src.preprocessing.variants import VARIANTS_ROOT, make_variants, save_variants

    vs = make_variants(args.image, max_side=args.max_side)
    out = save_variants(vs, args.out or VARIANTS_ROOT)
    print(f"{len(vs.images)} variants of {args.image} (scale {vs.scale:.3f}) -> {out}")
    for name, c in vs.configs.items():
        print(f"  {name:18s} {c['digest']}  " + " > ".join(s["op"] for s in c["chain"]) or "(grayscale)")
    return EXIT_OK


def cmd_reviewers(args: argparse.Namespace) -> int:
    from .reviewers import ReviewerRegistry

    st = ReviewerRegistry(_paths(args)).state()
    if not st:
        print("reviewer registry is empty: the project lead starts it once with reviewer-bootstrap")
    for r in st.values():
        print(f"{r.reviewer_id:16s} {r.role:18s} {'active' if r.active else 'INACTIVE':8s} {r.qualification} "
              "(stated, not verified)")
        print(f"{'':16s} permissions: {', '.join(r.permissions)}")
    return EXIT_OK


def _registry_change(args: argparse.Namespace, what: str, fn: Any) -> int:
    if not args.commit:
        print(f"DRY RUN: would {what}; add --commit to record it in the reviewer registry")
        return EXIT_OK
    e = fn()
    print(f"recorded {e['event']} for {e['reviewer_id']} (by {e['by']})")
    return EXIT_OK


def cmd_reviewer_bootstrap(args: argparse.Namespace) -> int:
    from .reviewers import BOOTSTRAP_STATEMENT, ReviewerRegistry

    print("TRUST BOUNDARY: " + BOOTSTRAP_STATEMENT)
    if not args.i_understand_unauthenticated:
        print("refused: pass --i-understand-unauthenticated to accept this")
        return EXIT_USAGE
    reg = ReviewerRegistry(_paths(args))
    recovery = None
    if args.recovery_request:
        recovery = {"request_id": args.recovery_request, "inventory_fingerprint": args.inventory_fingerprint or "",
                    "reviewed_by": args.reviewed_by or "", "reference": args.recovery_reference or ""}
    return _registry_change(args, f"bootstrap the registry with {args.id} as the first senior_expert", lambda: reg.bootstrap(
        args.id, qualification=args.qualification, reference=args.reference, reason=args.reason,
        acknowledge_unauthenticated=True, recovery=recovery))


def cmd_bootstrap_recovery_request(args: argparse.Namespace) -> int:
    from .project import RECOVERY_STATEMENT, request_recovery, research_activity

    paths = _paths(args)
    activity = research_activity(paths, include_project=False)
    print("Research activity found (the recovery request records exactly this):")
    for a in activity:
        print(f"  {a['source']:28s} {a['kind']:24s} {a['count']}")
    if not args.commit:
        print("DRY RUN: add --commit to record the recovery request")
        return EXIT_OK
    r = request_recovery(paths, requested_by=args.by, reason=args.reason)
    print(RECOVERY_STATEMENT)
    print(f"recorded {r['request_id']}; inventory fingerprint {r['inventory_fingerprint']}")
    print("Next: a second person reviews this inventory; then reviewer-bootstrap ... --recovery-request "
          f"{r['request_id']} --inventory-fingerprint {r['inventory_fingerprint']} --reviewed-by NAME "
          "--recovery-reference REF")
    return EXIT_OK


def cmd_project_status(args: argparse.Namespace) -> int:
    from .project import project_state, research_activity

    paths = _paths(args)
    st = project_state(paths)
    print(f"initialised: {st['initialized']}" + (f" ({st['mode']}, administrator {st['administrator']}, instance "
                                                 f"{st['project_instance_id']})" if st["initialized"] else ""))
    for a in research_activity(paths):
        print(f"  activity {a['source']:28s} {a['kind']:24s} {a['count']}")
    for x in st["problems"]:
        print(f"CONFLICT: {x}")
    return EXIT_USAGE if st["problems"] else EXIT_OK


def cmd_reviewer_add(args: argparse.Namespace) -> int:
    from .reviewers import ReviewerRegistry

    reg = ReviewerRegistry(_paths(args))
    return _registry_change(args, f"register {args.id} as {args.role}", lambda: reg.register(
        args.id, role=args.role, qualification=args.qualification or "", granted_by=args.granted_by,
        reference=args.reference, by=args.by, reason=args.reason,
        permissions=args.permissions.split(",") if args.permissions else None))


def cmd_reviewer_role(args: argparse.Namespace) -> int:
    from .reviewers import ReviewerRegistry

    reg = ReviewerRegistry(_paths(args))
    return _registry_change(args, f"change {args.id} to {args.role}", lambda: reg.change_role(
        args.id, role=args.role, by=args.by, reason=args.reason, qualification=args.qualification,
        permissions=args.permissions.split(",") if args.permissions else None))


def cmd_reviewer_deactivate(args: argparse.Namespace) -> int:
    from .reviewers import ReviewerRegistry

    reg = ReviewerRegistry(_paths(args))
    return _registry_change(args, f"deactivate {args.id}", lambda: reg.deactivate(args.id, by=args.by, reason=args.reason))


def cmd_reviewer_reactivate(args: argparse.Namespace) -> int:
    from .reviewers import ReviewerRegistry

    reg = ReviewerRegistry(_paths(args))
    return _registry_change(args, f"reactivate {args.id}", lambda: reg.reactivate(args.id, by=args.by, reason=args.reason))


def cmd_propose(args: argparse.Namespace) -> int:
    from . import LearningPaths
    from .service import propose_research

    r = propose_research(LearningPaths.for_domain("research"), limit=args.limit, operator=args.operator)
    print(f"classical proposals on {r['images']} photograph(s): {r['recorded']} recorded as ai_prediction; skipped {r['skipped']}")
    print("Each is a suggestion for human review (python -m src.learning queue --task region), not a detection.")
    return EXIT_OK


def cmd_ssl(args: argparse.Namespace) -> int:
    from .service import ssl_train
    from .ssl import SSLConfig

    cfg = SSLConfig(arch=args.arch, init=args.init, epochs=args.epochs, steps_per_epoch=args.steps,
                    batch_size=args.batch, include_supporting=args.include_supporting, device=args.device)
    r = ssl_train(_paths(args), cfg, task=args.task, resume_dir=args.resume)
    print(f"SSL encoder {r['version_id']}: {r['encoder']}")
    for h in r["history"]:
        print(f"  epoch {h['epoch']:3d}  loss {h['loss']:.4f}  {h['seconds']:.1f}s" + (f"  peak {h['peak_gpu_mib']} MiB" if 'peak_gpu_mib' in h else ""))
    print("A visual representation only: it encodes no sign, reading or meaning.")
    return EXIT_OK


def cmd_queue(args: argparse.Namespace) -> int:
    from .service import refresh_queue

    q, p = refresh_queue(_paths(args), args.task, strategy=args.strategy, batch=args.batch)
    print(f"queue ({q['strategy']}) for {q['task']}: {len(q['entries'])} of {q['pool_size']} eligible; excluded {q['excluded']}")
    print(f"signals available: {q['signals_available']}   model: {(q['model'] or {}).get('version_id')}   -> {p}")
    for e in q["entries"][: args.show]:
        print(f"  #{e['rank']:2d} {e['item_id']} ({e['artifact_id']}) score {e['score']:.3f}")
        for r in e["reasons"]:
            print(f"       - {r}")
    return EXIT_OK


def _parse_readings(vals: list[str]) -> list[dict[str, Any]]:
    out = []
    for v in vals or []:
        parts = v.split(":")
        if len(parts) != 3:
            raise SystemExit(f"--reading is TEXT:CONFIDENCE:SOURCE, got {v!r}")
        out.append({"reading": parts[0], "confidence": parts[1], "source": parts[2]})
    return out


def cmd_review(args: argparse.Namespace) -> int:
    from .ledger import ReviewRejected
    from .service import record_review

    ev = []
    for v in args.evidence or []:
        t, _, note = v.partition(":")
        ev.append({"type": t, "note": note})
    try:
        r = record_review(_paths(args), args.item, args.decision, reviewer_id=args.reviewer, role=args.role,
                          qualification=args.qualification, prediction_id=args.prediction, label=args.label,
                          readings=_parse_readings(args.reading), evidence=ev, notes=args.notes or "",
                          seconds_spent=args.seconds, supersedes=args.supersedes, commit=args.commit)
    except ReviewRejected as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE
    if args.commit:
        print(f"recorded {r['review_id']}: {r['decision']} {r['item_id']}")
    else:
        print("DRY RUN (add --commit to record):" + (" valid" if not r["problems"] else "\n  " + "\n  ".join(r["problems"])))
        _dump(r["record"])
    return EXIT_OK


def cmd_gold(args: argparse.Namespace) -> int:
    from .datasets import freeze_gold_test

    paths = _paths(args)
    ids = [a.strip() for a in args.artifacts.split(",") if a.strip()]
    e = freeze_gold_test(paths, args.task, ids, frozen_by=args.by, reason=args.reason, commit=args.commit,
                         acknowledge_encoder_exposure=args.acknowledge_encoder_exposure)
    if not args.commit:
        print(f"DRY RUN (every check passed): would add {e['added_artifact_ids']} -> {len(e['artifact_ids'])} gold "
              f"artifacts in total; add --commit")
        return EXIT_OK
    print(f"frozen {e['entry_id']}: +{len(e['added_artifact_ids'])} -> {len(e['artifact_ids'])} artifacts, "
          f"fingerprint {e['fingerprint'][:12]}")
    return EXIT_OK


def cmd_partition_migrate(args: argparse.Namespace) -> int:
    from .datasets import record_partition_migration

    ids = [a.strip() for a in args.artifacts.split(",") if a.strip()]
    if not args.commit:
        print(f"DRY RUN: would record a reviewed migration of {ids} to {args.to} (applied by the next dataset "
              "version); add --commit")
        return EXIT_OK
    m = record_partition_migration(_paths(args), args.task, ids, args.to, by=args.by, reason=args.reason)
    print(f"recorded {m['migration_id']}: {m['artifact_ids']} -> {m['to']}")
    return EXIT_OK


def cmd_regate(args: argparse.Namespace) -> int:
    from .incremental import regate_version
    from .service import load_catalog

    paths = _paths(args)
    r = regate_version(paths, load_catalog(paths).items, args.version)
    g = r["gate"]
    print(f"re-gated {r['version_id']} against {r['against'] or 'no model'}: {'PASSED' if g['passed'] else 'FAILED'}")
    for x in g["reasons"]:
        print(f"  - {x}")
    return EXIT_OK


def cmd_record_provenance(args: argparse.Namespace) -> int:
    from .service import record_encoder_provenance

    if not args.commit:
        print(f"DRY RUN: would derive {args.version}'s data domain and exposure from its run.json; add --commit")
        return EXIT_OK
    e = record_encoder_provenance(_paths(args), args.version, by=args.by, reason=args.reason)
    ex = e["exposure"]
    print(f"recorded provenance of {e['version_id']}: {e['data_domain']}; saw {len(ex['image_ids'])} images of "
          f"{len(ex['artifact_ids'])} artifacts (source {e['source']}, sha256 {e['source_sha256'][:12]})")
    return EXIT_OK


def cmd_dataset(args: argparse.Namespace) -> int:
    from .service import build_dataset

    r = build_dataset(_paths(args), args.task, commit=args.commit, group_by=args.group_by, note=args.note or "")
    _dump(r)
    if not r["items"]:
        print("No verified items: nothing to version yet (awaiting expert review).")
        return EXIT_AWAITING
    if not args.commit and not r.get("unchanged"):
        print("DRY RUN: add --commit to write this dataset version.")
    return EXIT_OK


def cmd_train(args: argparse.Namespace) -> int:
    from . import AWAITING_DATA
    from .incremental import train_version
    from .service import load_catalog

    paths = _paths(args)
    cat = load_catalog(paths)
    experiment = ({"approved_by": args.experiment_approved_by, "reason": args.experiment_reason or ""}
                  if args.experiment_approved_by else None)
    r = train_version(paths, cat.items, args.task, strategy=args.strategy, ssl_encoder=args.ssl_encoder,
                      operator=args.operator, experiment=experiment)
    if r["status"] == AWAITING_DATA:
        print(f"AWAITING DATA: {r['reason']}\nNext: {r['next_step']}")
        return EXIT_AWAITING
    g = r["gate"]
    print(f"registered candidate {r['version_id']}; gate {'PASSED' if g['passed'] else 'FAILED'}")
    for x in g["reasons"]:
        print(f"  - {x}")
    print(f"checks: {g['checks']}")
    print("Promotion is a separate human decision: python -m src.learning promote --version ... --approver ...")
    return EXIT_OK


def cmd_verify_evaluation(args: argparse.Namespace) -> int:
    from .incremental import verify_evaluation
    from .service import load_catalog

    paths = _paths(args)
    r = verify_evaluation(paths, load_catalog(paths).items, args.version, by=args.by)
    print(f"{r['event']}: evaluation {r['evaluation_id']} of {r['version_id']} "
          f"({'reproduced' if r['match'] else 'did NOT reproduce'} from the weights on {r['device']})")
    return EXIT_OK if r["match"] else EXIT_USAGE


def cmd_promote(args: argparse.Namespace) -> int:
    from .incremental import verify_evaluation
    from .registry import Registry
    from .service import load_catalog

    paths = _paths(args)
    v = Registry(paths).get(args.version)
    if v["kind"] == "recognizer":
        # re-compute the evidence from the weights now; the registry then re-checks every reference and the gate
        r = verify_evaluation(paths, load_catalog(paths).items, args.version, by=args.approver)
        print(f"{r['event']}: evaluation {r['evaluation_id']} "
              f"{'reproduced' if r['match'] else 'did NOT reproduce'} from the weights")
    e = Registry(paths).promote(args.version, approver=args.approver, note=args.note or "")
    print(f"promoted {e['version_id']} for {e['task']} (approver {e['approver']})")
    return EXIT_OK


def cmd_audit_promotions(args: argparse.Namespace) -> int:
    from .incremental import audit_promotions
    from .service import load_catalog

    paths = _paths(args)
    rows = audit_promotions(paths, load_catalog(paths).items, getattr(args, "task", None))
    if not rows:
        print("no promotions recorded")
    for r in rows:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['version_id']} evaluation {r['evaluation_id']}"
              + (f": {r['problem']}" if r.get("problem") else ""))
    return EXIT_OK if all(r["ok"] for r in rows) else EXIT_USAGE


def cmd_reject(args: argparse.Namespace) -> int:
    from .registry import Registry

    e = Registry(_paths(args)).reject(args.version, by=args.by, reasons=[args.reason])
    print(f"rejected {e['version_id']}")
    return EXIT_OK


def cmd_rollback(args: argparse.Namespace) -> int:
    from .registry import Registry

    e = Registry(_paths(args)).rollback(args.task, to_version=args.to, by=args.by, reason=args.reason)
    print(f"rolled back {e['task']}: {e['from_version']} -> {e['to_version']}")
    return EXIT_OK


def cmd_experiments(args: argparse.Namespace) -> int:
    from .simulate import run_all

    out = run_all(Path(args.out) if args.out else None, quick=args.quick)
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    print(rep["marker"])
    print(rep["note"])
    print("\nA. SSL vs no SSL (gold-test top-1, mean over seeds)")
    for s in rep["A"]["summary"]:
        print(f"   {s['labels_per_class']:3d}/class  {s['arm']:12s} {s['gold_top1_mean']:.3f} ± {s['gold_top1_std']:.3f}")
    print("\nB. Active vs random (gold-test top-1 by verified labels)")
    for c in rep["B"]["comparison"]:
        print(f"   {c['verified_labels']:4d} labels  active {c['active_gold_top1']}  random {c['random_gold_top1']}  delta {c['delta']}")
    print("\nC. Incremental (phase 2 adds six classes)")
    for k, a in rep["C"]["arms"].items():
        print(f"   {k:12s} {a['decision']:9s} old-class {a.get('v2_gold_old_class_accuracy')}  new-class {a.get('v2_gold_new_class_accuracy')}"
              + (f"  gate: {'; '.join(a['gate']['reasons'])}" if a.get("gate") and a["gate"]["reasons"] else ""))
    print(f"\nreport: {out / 'report.json'}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.learning", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn: Any, domain: bool = True, task: bool = False) -> argparse.ArgumentParser:
        sp = sub.add_parser(name)
        sp.set_defaults(fn=fn, cmd_name=name)
        if domain:
            sp.add_argument("--domain", choices=("research", "synthetic"), default="research")
        if task:
            sp.add_argument("--task", choices=("glyph", "region"), default="glyph")
        return sp

    s = add("status", cmd_status)
    s.add_argument("--json", action="store_true")
    add("validate", cmd_validate)
    s = add("integrity-check", cmd_integrity_check)
    s.add_argument("--backups")
    s = add("adopt-queues", cmd_adopt_queues)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--commit", action="store_true")
    s = add("backup-manifest", cmd_backup_manifest, domain=False)
    s.add_argument("--backup", required=True)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--commit", action="store_true")
    s = add("variants", cmd_variants, domain=False)
    s.add_argument("image")
    s.add_argument("--max-side", type=int, default=1600)
    s.add_argument("--out")
    add("reviewers", cmd_reviewers)
    roles = ("project_annotator", "expert", "senior_expert")
    s = add("reviewer-bootstrap", cmd_reviewer_bootstrap)
    for a in ("--id", "--qualification", "--reference", "--reason"):
        s.add_argument(a, required=True)
    s.add_argument("--i-understand-unauthenticated", action="store_true")
    s.add_argument("--commit", action="store_true")
    for a in ("--recovery-request", "--inventory-fingerprint", "--reviewed-by", "--recovery-reference"):
        s.add_argument(a)
    s = add("bootstrap-recovery-request", cmd_bootstrap_recovery_request)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--commit", action="store_true")
    s = add("bootstrap-identity", cmd_bootstrap_identity)
    s.add_argument("--id", required=True)
    s = add("bootstrap-recovery-approve", cmd_bootstrap_recovery_approve)
    for a in ("--by", "--request", "--inventory-fingerprint", "--reference"):
        s.add_argument(a, required=True)
    s.add_argument("--commit", action="store_true")
    s = add("reviewer-enrolment-code", cmd_enrolment_code)
    for a in ("--id", "--by"):
        s.add_argument(a, required=True)
    s = add("reviewer-enrol", cmd_enrol)
    s.add_argument("--id", required=True)
    add("project-status", cmd_project_status)
    s = add("reviewer-add", cmd_reviewer_add)
    for a in ("--id", "--granted-by", "--reference", "--by", "--reason"):
        s.add_argument(a, required=True)
    s.add_argument("--role", required=True, choices=roles)
    s.add_argument("--qualification")
    s.add_argument("--permissions", help="comma-separated subset of the role's permissions")
    s.add_argument("--commit", action="store_true")
    s = add("reviewer-role", cmd_reviewer_role)
    for a in ("--id", "--by", "--reason"):
        s.add_argument(a, required=True)
    s.add_argument("--role", required=True, choices=roles)
    s.add_argument("--qualification")
    s.add_argument("--permissions")
    s.add_argument("--commit", action="store_true")
    for name, fn in (("reviewer-deactivate", cmd_reviewer_deactivate), ("reviewer-reactivate", cmd_reviewer_reactivate)):
        s = add(name, fn)
        for a in ("--id", "--by", "--reason"):
            s.add_argument(a, required=True)
        s.add_argument("--commit", action="store_true")
    s = add("propose", cmd_propose, domain=False)
    s.add_argument("--limit", type=int)
    s.add_argument("--operator", help="who ran the proposer (may not accept its proposals, rule L13)")
    s = add("ssl", cmd_ssl, task=True)
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--steps", type=int, default=40)
    s.add_argument("--batch", type=int, default=128)
    s.add_argument("--arch", choices=("small_cnn", "resnet18"), default="small_cnn")
    s.add_argument("--init", choices=("random", "imagenet"), default="random")
    s.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    s.add_argument("--include-supporting", action="store_true")
    s.add_argument("--resume", help="an interrupted run directory to continue (same options)")
    s = add("queue", cmd_queue, task=True)
    s.add_argument("--strategy", choices=("active", "random"), default="active")
    s.add_argument("--batch", type=int, default=20)
    s.add_argument("--show", type=int, default=10)
    s = add("review", cmd_review)
    s.add_argument("--item", required=True)
    s.add_argument("--decision", required=True, choices=("accepted", "corrected", "rejected", "disputed", "unreadable"))
    s.add_argument("--reviewer", required=True)
    s.add_argument("--role", choices=("project_annotator", "expert", "senior_expert", "synthetic_oracle"),
                   help="research: optional, must match the registry; synthetic: synthetic_oracle")
    s.add_argument("--qualification")
    s.add_argument("--prediction")
    s.add_argument("--label")
    s.add_argument("--reading", action="append")
    s.add_argument("--evidence", action="append")
    s.add_argument("--notes")
    s.add_argument("--seconds", type=float)
    s.add_argument("--supersedes")
    s.add_argument("--commit", action="store_true")
    s = add("gold-freeze", cmd_gold, task=True)
    s.add_argument("--artifacts", required=True)
    s.add_argument("--acknowledge-encoder-exposure", action="store_true",
                   help="allow artifacts only a self-supervised encoder has seen (recorded; never declared unseen)")
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--commit", action="store_true")
    s = add("partition-migrate", cmd_partition_migrate, task=True)
    s.add_argument("--artifacts", required=True)
    s.add_argument("--to", required=True, choices=("train", "val", "gold_test"))
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--commit", action="store_true")
    s = add("dataset", cmd_dataset, task=True)
    s.add_argument("--group-by", choices=("artifact", "site"), default="artifact")
    s.add_argument("--note")
    s.add_argument("--commit", action="store_true")
    s = add("train", cmd_train, task=True)
    s.add_argument("--strategy", choices=("from_scratch", "replay", "naive"), default="from_scratch")
    s.add_argument("--ssl-encoder")
    s.add_argument("--operator", help="who runs this training (required for research)")
    s.add_argument("--experiment-approved-by", help="approve a mixed-domain experiment (reported separately)")
    s.add_argument("--experiment-reason")
    s = add("regate", cmd_regate)
    s.add_argument("--version", required=True)
    s = add("record-provenance", cmd_record_provenance)
    s.add_argument("--version", required=True)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s.add_argument("--commit", action="store_true")
    s = add("verify-evaluation", cmd_verify_evaluation)
    s.add_argument("--version", required=True)
    s.add_argument("--by", required=True)
    s = add("audit-promotions", cmd_audit_promotions, task=True)
    s = add("promote", cmd_promote)
    s.add_argument("--version", required=True)
    s.add_argument("--approver", required=True)
    s.add_argument("--note")
    s = add("reject", cmd_reject)
    s.add_argument("--version", required=True)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s = add("rollback", cmd_rollback, task=True)
    s.add_argument("--to", required=True)
    s.add_argument("--by", required=True)
    s.add_argument("--reason", required=True)
    s = add("experiments", cmd_experiments, domain=False)
    s.add_argument("--quick", action="store_true")
    s.add_argument("--out")
    return p


def main(argv: list[str] | None = None) -> int:
    utf8_console()
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    from . import LearningError

    actor = None
    try:
        actor = _authenticate(args)
        return int(args.fn(args))
    except LearningError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_USAGE
    finally:
        if actor is not None:
            from src.governance import auth

            auth.logout(actor.token)


if __name__ == "__main__":
    raise SystemExit(main())
