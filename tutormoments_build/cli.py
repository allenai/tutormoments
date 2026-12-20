"""Maintainer CLI for tutormoments dataset construction (`tutormoments-build`).

Subcommands:
  dataset build-ground-truth  raw human annotations -> per-conversation GT JSON
  dataset build               GT + transcripts + ids -> release dir with moments.jsonl
  dataset validate            check a release dir's moments.jsonl against its manifest
  dataset build-action-taxonomy
                              released dataset @ revision -> facet-level A-M
                              classifications (action_taxonomy.jsonl + manifest)
  viewer                      annotation review site (maintainer-local, never committed)
  release snapshot            freeze the release inputs in the bucket
  release build               snapshot -> checked release build + manifest, in the bucket
  release verify              re-check a finished build against its manifest

These create or package the benchmark; the runtime `tutormoments` CLI only
consumes released datasets.
"""

import argparse
import logging
import os
import sys

from tutormoments.logging_setup import (
    logging_args_parent,
    per_run_log_file,
    setup_logging,
)

# Fixed name (not __name__): under `python -m tutormoments_build.cli` this module
# is "__main__", which would fall outside the "tutormoments_build" logger level.
logger = logging.getLogger("tutormoments_build.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tutormoments-build",
        description="Tutormoments dataset construction (maintainer-only)",
    )
    subs = parser.add_subparsers(dest="command")
    log_parent = logging_args_parent()

    # -- viewer ----------------------------------------------------------------
    viewer_p = subs.add_parser(
        "viewer",
        help="Build the annotation review site (contains real names; keep it out of git)",
        parents=[log_parent],
    )
    viewer_p.add_argument(
        "--annotations",
        nargs="+",
        default=[
            "data/v2_annotations/source/tutoring_provider_a_annotations.jsonl",
            "data/v2_annotations/source/tutoring_provider_c_annotations.jsonl",
        ],
        metavar="FILE",
        help="Raw annotations JSONL, one per provider (<provider>_annotations.jsonl) "
        "(default: %(default)s)",
    )
    viewer_p.add_argument(
        "--transcripts",
        nargs="+",
        default=[
            "data/v2_annotations/source/tutoring_provider_a.jsonl",
            "data/v2_annotations/source/tutoring_provider_c.jsonl",
        ],
        metavar="FILE",
        help="Transcripts JSONL, one per --annotations file and in the same order "
        "(default: %(default)s)",
    )
    viewer_p.add_argument(
        "--out",
        default="data/annotation_viewer/index.html",
        metavar="FILE",
        help="Where to write the page; must stay under data/ (default: %(default)s)",
    )
    viewer_p.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        metavar="ANNOTATOR",
        help="Annotator ids whose annotations are dropped",
    )

    dataset_p = subs.add_parser(
        "dataset",
        help="Build, validate, and package benchmark datasets",
    )
    dataset_subs = dataset_p.add_subparsers(dest="dataset_command")

    # -- dataset build ---------------------------------------------------------
    build_p = dataset_subs.add_parser(
        "build",
        help="Build a release dir (moments.jsonl + manifest) from ground truth",
        parents=[log_parent],
    )
    build_p.add_argument(
        "--set", required=True, metavar="NAME", help="Set name, e.g. balanced_520"
    )
    build_p.add_argument(
        "--ids", required=True, metavar="FILE", help="Path to JSON list of moment ids"
    )
    build_p.add_argument(
        "--ground-truth",
        required=True,
        dest="ground_truth",
        metavar="DIR",
        help="Ground truth directory",
    )
    build_p.add_argument(
        "--transcripts", required=True, metavar="DIR", help="Transcripts directory"
    )
    build_p.add_argument(
        "--tutoring-provider-a-jsonl",
        default=None,
        dest="tutoring_provider_a_jsonl",
        metavar="FILE",
        help="Normalized JSONL transcript file (optional)",
    )
    build_p.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="Release directory to write moments.jsonl + moments.manifest.json",
    )
    build_p.add_argument(
        "--created",
        default="",
        metavar="DATE",
        help="ISO date string for manifest (default: empty)",
    )
    build_p.add_argument(
        "--version",
        default="0",
        metavar="VERSION",
        help="Dataset version string for manifest (default: 0)",
    )

    # -- dataset build-from-run --------------------------------------------------
    bfr_p = dataset_subs.add_parser(
        "build-from-run",
        help="Rebuild the frozen moments set from a published benchmark run "
        "(the canonical record of the benchmark-time detections)",
        parents=[log_parent],
    )
    bfr_p.add_argument(
        "--set", required=True, metavar="NAME", help="Set name, e.g. balanced_520"
    )
    bfr_p.add_argument(
        "--reference-run",
        required=True,
        dest="reference_run",
        metavar="FILE",
        help="Published run JSONL (one row per replay)",
    )
    bfr_p.add_argument(
        "--transcripts",
        default=None,
        metavar="DIR",
        help="Transcripts directory (optional if JSONL given)",
    )
    bfr_p.add_argument(
        "--tutoring-provider-a-jsonl",
        default=None,
        dest="tutoring_provider_a_jsonl",
        metavar="FILE",
        help="Normalized JSONL transcript file (optional)",
    )
    bfr_p.add_argument(
        "--ids",
        default=None,
        metavar="FILE",
        help="Optional canonical id list to cross-check coverage against",
    )
    bfr_p.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="Release directory to write moments.jsonl + moments.manifest.json",
    )
    bfr_p.add_argument(
        "--created",
        default="",
        metavar="DATE",
        help="ISO date string for manifest (default: empty)",
    )
    bfr_p.add_argument(
        "--version",
        default="0",
        metavar="VERSION",
        help="Dataset version string for manifest (default: 0)",
    )

    # -- dataset validate ------------------------------------------------------
    val_p = dataset_subs.add_parser(
        "validate",
        help="Validate a release dir's moments.jsonl against its manifest",
        parents=[log_parent],
    )
    val_p.add_argument(
        "--data_path",
        required=True,
        dest="data_path",
        metavar="DIR",
        help="Release directory containing moments.jsonl + moments.manifest.json",
    )

    # -- dataset build-ground-truth ---------------------------------------------
    gt_p = dataset_subs.add_parser(
        "build-ground-truth",
        help="Build ground truth from raw human annotations (LLM batch pipeline)",
        parents=[log_parent],
    )
    gt_p.add_argument(
        "--input",
        default=None,
        metavar="FILE",
        help="Annotations JSONL (default: packaged release path)",
    )
    gt_p.add_argument(
        "--out-dir",
        default=None,
        dest="out_dir",
        metavar="DIR",
        help="Output directory (default: data/ground_truth_<labeller>)",
    )
    gt_p.add_argument(
        "--labeller",
        default="hybrid",
        metavar="NAME",
        help="Labeller template name (default: hybrid)",
    )
    gt_p.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Plan only; no LLM calls or writes",
    )
    gt_p.add_argument(
        "--scaffolding-only",
        action="store_true",
        dest="scaffolding_only",
        help="Restrict to scaffolding records (merge-preserve rapport)",
    )
    gt_p.add_argument(
        "--refresh-agg",
        nargs="?",
        const="both",
        default=None,
        choices=["action", "result", "both"],
        dest="refresh_agg",
        help="Reclassify action/result aggregations",
    )
    gt_p.add_argument(
        "--refresh-decomp",
        nargs="?",
        const="both",
        default=None,
        choices=["action", "result", "both"],
        dest="refresh_decomp",
        help="Re-decompose action/result facets (cache keys on text, not prompt)",
    )
    gt_p.add_argument(
        "--refresh-overscaffold",
        action="store_true",
        dest="refresh_overscaffold",
        help="Re-decompose over-scaffolding for all scaffolding moments",
    )
    gt_p.add_argument(
        "--consolidate",
        action="store_true",
        help="Also write a consolidated <out-dir>.jsonl after building",
    )

    # -- dataset build-action-taxonomy ------------------------------------------
    at_p = dataset_subs.add_parser(
        "build-action-taxonomy",
        help="Classify the released human + benchmark_520 tutor actions (A-M) "
        "into an action_taxonomy release config",
        parents=[log_parent],
    )
    at_p.add_argument(
        "--revision",
        required=True,
        metavar="SHA",
        help="Hugging Face dataset commit SHA to read inputs from (no floating HEAD)",
    )
    at_p.add_argument(
        "--out",
        default="data/action_taxonomy_release",
        metavar="DIR",
        help="Output dir: classify/ sidecars + upload/ release files "
        "(default: data/action_taxonomy_release)",
    )
    at_p.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Build the pools and print counts + estimated cost; no API calls or writes",
    )
    at_p.add_argument(
        "--max-batches",
        type=int,
        default=None,
        dest="max_batches",
        metavar="N",
        help="Cap classifier batches per pool this run (a small paid probe)",
    )
    at_p.add_argument(
        "--created",
        default="",
        metavar="DATE",
        help="ISO date string for manifest (default: empty)",
    )
    at_p.add_argument(
        "--version",
        default="0",
        metavar="VERSION",
        help="Release version string for manifest (default: 0)",
    )

    _add_release_parser(subs, log_parent)
    return parser


def _add_release_parser(subs, log_parent) -> None:
    release_p = subs.add_parser(
        "release",
        help="Snapshot, build, verify and pull the public data release (works in the bucket)",
    )
    release_subs = release_p.add_subparsers(dest="release_command")
    common = argparse.ArgumentParser(add_help=False, parents=[log_parent])
    common.add_argument(
        "--root",
        default=None,
        help="s3://<bucket> of the de-identified bucket, or a local dir "
        "(default: $TUTORMOMENTS_RELEASE_ROOT)",
    )
    common.add_argument(
        "--release",
        default="release-v2",
        help="Release prefix inside the root (default: %(default)s)",
    )

    snap_p = release_subs.add_parser(
        "snapshot", help="Freeze the release inputs", parents=[common]
    )
    snap_p.add_argument(
        "--id",
        dest="snapshot_id",
        default=None,
        help="Snapshot id (default: UTC minute)",
    )
    snap_p.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="List what would be frozen; copy nothing",
    )

    build_p = release_subs.add_parser(
        "build", help="Build and check a release from a snapshot", parents=[common]
    )
    build_p.add_argument("--snapshot", required=True, dest="snapshot_id")
    build_p.add_argument(
        "--allow-dirty",
        action="store_true",
        dest="allow_dirty",
        help="Build from uncommitted code (recorded in the manifest)",
    )

    verify_p = release_subs.add_parser(
        "verify",
        help="Re-check a finished build against its manifest",
        parents=[common],
    )
    verify_p.add_argument("--build", required=True, dest="build_id")

    pull_p = release_subs.add_parser(
        "pull",
        help="Fetch the build the v2 research code is pinned to into a local folder",
        parents=[common],
    )
    pull_p.add_argument(
        "--build",
        dest="build_id",
        default=None,
        help="Build to fetch (default: the one tutormoments_build/v2/common/release.json "
        "pins; another build is fetched without a manifest hash to check)",
    )
    pull_p.add_argument(
        "--dest",
        default=None,
        help="Local folder holding builds/<build_id>/ (default: temp/release)",
    )
    pull_p.add_argument(
        "--only",
        nargs="+",
        default=None,
        metavar="PREFIX",
        help="Fetch only files under these release paths, e.g. benchmark/ transcripts/",
    )
    pull_p.add_argument(
        "--prune",
        action="store_true",
        help="Delete every other local build afterwards",
    )


def _cmd_release(args) -> None:
    from tutormoments_build.release.build import run_build, verify_build
    from tutormoments_build.release.snapshot import create_snapshot
    from tutormoments_build.release.store import open_store, resolve_root

    store = open_store(resolve_root(args.root))
    if args.release_command == "snapshot":
        record = create_snapshot(
            store,
            release=args.release,
            snapshot_id=args.snapshot_id,
            dry_run=args.dry_run,
        )
        for key in record["inputs"]:
            logger.info("  %s", key)
    elif args.release_command == "build":
        manifest = run_build(
            store, args.snapshot_id, release=args.release, allow_dirty=args.allow_dirty
        )
        logger.info("build id: %s", manifest["build_id"])
    elif args.release_command == "pull":
        _cmd_release_pull(args, store)
    else:
        problems = verify_build(store, args.build_id, release=args.release)
        for problem in problems:
            logger.error("%s", problem)
        if problems:
            raise SystemExit(f"build {args.build_id}: {len(problems)} problem(s)")
        logger.info("build %s verified", args.build_id)


def _cmd_release_pull(args, store) -> None:
    from pathlib import Path

    from tutormoments_build.release.pull import pull_build
    from tutormoments_build.v2.common import release_data

    pinned = release_data.pinned_build()
    build_id = args.build_id or pinned["build_id"]
    sha = pinned["manifest_sha256"] if build_id == pinned["build_id"] else None
    pull_build(
        store,
        build_id,
        Path(args.dest or release_data.LOCAL_ROOT),
        manifest_sha256=sha,
        release=args.release,
        only=args.only,
        prune=args.prune,
    )


def _cmd_build_action_taxonomy(args, command_line: str) -> None:
    """Dispatch to action_taxonomy; --dry-run writes nothing, not even a log."""
    from contextlib import nullcontext

    from tutormoments_build.action_taxonomy import _cli_build_action_taxonomy

    log_ctx = (
        nullcontext()
        if args.dry_run
        else per_run_log_file(
            os.path.join(args.out, "build.log"),
            current_thread_only=False,
            header=command_line,
        )
    )
    with log_ctx:
        _cli_build_action_taxonomy(args)


def _cmd_build_ground_truth(args, command_line: str) -> None:
    """Dispatch to groundtruth.build_ground_truth."""
    from contextlib import nullcontext

    from tutormoments_build import groundtruth

    input_path = args.input or groundtruth.ANNOTATIONS_JSONL
    out_dir = args.out_dir or groundtruth.default_out_dir(args.labeller)
    # --dry-run promises no writes, so it gets no build.log either.
    log_ctx = (
        nullcontext()
        if args.dry_run
        else per_run_log_file(
            os.path.join(str(out_dir), "build.log"),
            current_thread_only=False,
            header=command_line,
        )
    )
    with log_ctx:
        groundtruth.build_ground_truth(
            input_path=input_path,
            out_dir=out_dir,
            labeller=args.labeller,
            dry_run=args.dry_run,
            scaffolding_only=args.scaffolding_only,
            refresh_agg=args.refresh_agg,
            refresh_decomp=args.refresh_decomp,
            refresh_overscaffold=args.refresh_overscaffold,
            consolidate=args.consolidate,
        )


def _cmd_viewer(args) -> None:
    """Build the annotation review site.

    The page embeds real annotator names and student transcript text, so it is written
    under data/ (gitignored) and must never be committed or shared outside the team.
    """
    from tutormoments_build.annotation_viewer import build_site

    if len(args.annotations) != len(args.transcripts):
        raise SystemExit(
            "viewer: give one --transcripts file per --annotations file, in the same order"
        )
    payload = build_site(
        list(zip(args.annotations, args.transcripts)),
        args.out,
        excluded=set(args.exclude),
    )
    logger.info(
        "Wrote %s: %d moments over %d transcripts, %d annotators, %d 'no key moments' verdicts",
        args.out,
        len(payload["moments"]),
        len(payload["transcripts"]),
        len(payload["annotators"]),
        len(payload["no_key_moments"]),
    )
    # A span whose end precedes its start covers no dialogue turn at all, so the page
    # can only draw it as an empty stretch. Said here rather than patched over: it is
    # the export to fix, not the drawing.
    inverted = [
        m["id"]
        for m in payload["moments"]
        if m["boundaries"]["end_turn"] < m["boundaries"]["start_turn"]
    ]
    if inverted:
        logger.warning(
            "%d moment(s) carry an end turn before their start and highlight nothing: %s",
            len(inverted),
            ", ".join(inverted),
        )


def main(argv=None) -> None:
    """Parse args and dispatch subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if (
        args.command is None
        or (args.command == "dataset" and not getattr(args, "dataset_command", None))
        or (args.command == "release" and not getattr(args, "release_command", None))
    ):
        parser.print_help()
        sys.exit(0 if args.command is None else 1)

    setup_logging(level=args.log_level, log_file=args.log_file)
    command_line = "Command: tutormoments-build " + " ".join(
        argv if argv is not None else sys.argv[1:]
    )
    logger.info("%s", command_line)

    if args.command == "viewer":
        _cmd_viewer(args)
        return
    if args.command == "release":
        _cmd_release(args)
        return

    from tutormoments_build.moments_build import (
        _cli_build,
        _cli_build_from_run,
        _cli_validate,
    )

    if args.dataset_command == "build":
        with per_run_log_file(
            os.path.join(args.out, "build.log"),
            current_thread_only=False,
            header=command_line,
        ):
            _cli_build(args)
    elif args.dataset_command == "build-from-run":
        with per_run_log_file(
            os.path.join(args.out, "build.log"),
            current_thread_only=False,
            header=command_line,
        ):
            _cli_build_from_run(args)
    elif args.dataset_command == "validate":
        _cli_validate(args)
    elif args.dataset_command == "build-ground-truth":
        _cmd_build_ground_truth(args, command_line)
    elif args.dataset_command == "build-action-taxonomy":
        _cmd_build_action_taxonomy(args, command_line)
    else:
        raise SystemExit(
            "Choose a dataset subcommand: build, build-from-run, "
            "build-ground-truth, build-action-taxonomy, or validate"
        )


if __name__ == "__main__":
    main()
