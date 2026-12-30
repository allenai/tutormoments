"""Runs the whole replay loop for one or more tutors in one command.

For each tutor arm and tutor prompt, in order:

1. `replays` -- the LM tutor / simulated student loop.
2. `classify_replays` -- action_direction, then over-scaffolding.
3. `taxonomy_replays` -- fine-grained action types.

Then `scoring` runs once on all of them, with the human reference for both splits at
the same scorer settings, so everything is scored on the same moments.

This module only chains the scripts. Settings it has no option for stay at the scripts'
defaults; to change one of those, run the scripts one by one.

Rerunning picks up where a run stopped:

- Replays resume, and classification and taxonomy files that already cover their
  input's moments are kept.
- A file covering different moments (e.g. from a pilot) stops that run, unless
  `--overwrite-stale` replaces it.
- An interrupted batch is resubmitted from scratch. To resume it instead, run that
  script with its `--batch-id`.

If a step fails, its run stops and the others go on.

Usage:
    python -m tutormoments_build.v2.replays.replay_pipeline --tutor gpt-6-astra --tutor-prompt plain --turns 3 --dry-run
    python -m tutormoments_build.v2.replays.replay_pipeline --tutor gpt-6-astra --tutor-prompt plain --turns 3
    python -m tutormoments_build.v2.replays.replay_pipeline \\
        --tutor gemini-4-carbon gpt-6-astra claude-sonnet-5-5 \\
        --tutor-prompt plain scaffolding_rigor --turns 3
"""

import argparse
import os
import sys
from dataclasses import dataclass

from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments_build.v2.common import jsonl_runs
from tutormoments_build.v2.replays import (
    classify_replays,
    finetuned_student,
    replay_config,
    replay_prompts,
    replays,
    scoring,
    taxonomy_replays,
)
from tutormoments_build.v2.scorer import classify_excerpts as C
from tutormoments_build.v2.scorer import taxonomy as T

SPLITS = C.SPLIT_STEMS


@dataclass(frozen=True)
class Run:
    """One tutor arm x tutor prompt, and the files its steps write."""

    arm: str
    prompt: str
    replays: str
    classification: str
    taxonomy: str


def plan(
    arms,
    prompts,
    turns: int,
    out_dir: str = replays.DEFAULT_OUT_DIR,
    student_prompt: str = "oracle",
):
    """The runs, with every file path resolved from the scripts' defaults."""
    from tutormoments.config import resolve_arm

    student = replay_config.role_spec("student")
    tutor_prompts = replay_prompts.load_tutor_prompts(None)
    student_prompts = replay_prompts.load_student_prompts(None)
    finetuned = (
        finetuned_student.load_settings()
        if student_prompt == replay_prompts.FINETUNED
        else None
    )
    scorer = classify_replays.scorer_spec()
    scorer_version = C.latest_prompt_version()
    taxonomy_model = C.phase_config().model
    taxonomy_version = T.default_prompt_version()

    runs = []
    for name in arms:
        arm = resolve_arm(name)
        for prompt in prompts:
            settings = replays.settings_for(
                arm,
                prompt,
                tutor_prompts,
                student,
                student_prompts,
                turns,
                student_prompt,
                finetuned,
            )
            replay_file = replays.replay_path(out_dir, settings)
            classification = classify_replays.classification_path(
                replay_file, scorer.model, scorer_version
            )
            taxonomy = taxonomy_replays.output_path(
                classification, taxonomy_model, taxonomy_version
            )
            runs.append(Run(name, prompt, replay_file, classification, taxonomy))
    return runs


def human_reference() -> tuple[list[str], list[str]]:
    """The human reference files at the replay scorer's settings, for both splits."""
    width = classify_replays.WIDTH
    scorer = classify_replays.scorer_spec().model.replace("/", "_")
    taxonomy = C.phase_config().model.replace("/", "_")
    decisions = [
        os.path.join(
            C.DEFAULT_OUT_DIR, scorer, C.latest_prompt_version(), width, f"{s}.jsonl"
        )
        for s in SPLITS
    ]
    actions = [
        os.path.join(
            T.DEFAULT_OUT_DIR, taxonomy, T.default_prompt_version(), width, f"{s}.jsonl"
        )
        for s in SPLITS
    ]
    return decisions, actions


def coverage(output: str, source: str) -> str:
    """'missing', 'current' (same moments as `source`), or 'stale'."""
    if not os.path.exists(output):
        return "missing"
    same = set(jsonl_runs.load_by_id(output)) == set(jsonl_runs.load_by_id(source))
    return "current" if same else "stale"


def run_step(name: str, output: str, source: str, main, argv, args) -> bool:
    """Run the classify or taxonomy step unless its output is current.

    Returns True if the step succeeded or wasn't needed.
    """
    state = coverage(output, source)
    if state == "current":
        print(f"[{name}] {output} is current; skipped")
        return True
    if state == "stale":
        if not args.overwrite_stale:
            print(
                f"[{name}] {output} covers different moments than {source}; "
                "pass --overwrite-stale to replace it",
                file=sys.stderr,
            )
            return False
        argv = [*argv, "--overwrite"]
    if args.dry_run:
        argv = [*argv, "--dry-run"]
    return main(argv) == 0


def log_args(args) -> list[str]:
    out = []
    if args.log_level:
        out += ["--log-level", args.log_level]
    if args.log_file:
        out += ["--log-file", args.log_file]
    return out


def run_one(run: Run, args) -> bool:
    """The three generation steps for one run; True if all of them finished."""
    print(f"===== {run.arm} / {run.prompt} / N={args.turns} =====")
    argv = [
        "--tutor",
        run.arm,
        "--tutor-prompt",
        run.prompt,
        "--turns",
        str(args.turns),
        "--student-prompt",
        args.student_prompt,
        "--concurrency",
        str(args.concurrency),
        *log_args(args),
    ]
    if args.limit is not None:
        argv += ["--limit", str(args.limit)]
    if args.dry_run:
        argv.append("--dry-run")
    if replays.main(argv) != 0:
        print(
            f"[replays] {run.arm} / {run.prompt} incomplete; stopped", file=sys.stderr
        )
        return False
    if args.dry_run and not jsonl_runs.load_by_id(run.replays):
        print("[classify, taxonomy] nothing to dry-run until replays exist")
        return True

    if not run_step(
        "classify",
        run.classification,
        run.replays,
        classify_replays.main,
        [run.replays, *log_args(args)],
        args,
    ):
        return False
    if args.dry_run and not jsonl_runs.load_by_id(run.classification):
        print("[taxonomy] nothing to dry-run until the classification exists")
        return True
    return run_step(
        "taxonomy",
        run.taxonomy,
        run.classification,
        taxonomy_replays.main,
        [run.classification, *log_args(args)],
        args,
    )


def score(done: list[Run], args) -> int:
    """`scoring` on every finished run, with the human reference if it's there."""
    argv = [r.classification for r in done]
    argv += ["--taxonomy", *[r.taxonomy for r in done]]
    decisions, actions = human_reference()
    for flag, files in (("--human", decisions), ("--human-taxonomy", actions)):
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            print(f"[scoring] no human reference ({missing[0]} missing)")
        else:
            argv += [flag, *files]
    if args.json_out:
        argv += ["--json", args.json_out]
    print("===== scoring =====")
    return scoring.main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.replays.replay_pipeline",
        description="Replays, classification, taxonomy and scoring in one command",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
    )
    parser.add_argument(
        "--tutor",
        nargs="+",
        required=True,
        metavar="ARM",
        help="benchmark_models arm(s)",
    )
    parser.add_argument(
        "--tutor-prompt",
        nargs="+",
        default=["plain"],
        choices=replay_prompts.TUTOR_MODES,
    )
    parser.add_argument("--turns", type=int, default=replays.DEFAULT_TURNS, metavar="N")
    parser.add_argument(
        "--student-prompt",
        default=replays.DEFAULT_STUDENT_PROMPT,
        choices=replay_prompts.STUDENT_MODES,
        help="The simulated student (see replays --student-prompt)",
    )
    parser.add_argument("--concurrency", type=int, default=4, metavar="N")
    parser.add_argument(
        "--limit", type=int, default=None, metavar="N", help="First N moments only"
    )
    parser.add_argument(
        "--overwrite-stale",
        action="store_true",
        help="Replace classification/taxonomy files that cover different moments",
    )
    parser.add_argument(
        "--json", dest="json_out", default=None, metavar="FILE", help="Also write JSON"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)
    runs = plan(
        args.tutor, args.tutor_prompt, args.turns, student_prompt=args.student_prompt
    )
    done, failed = [], []
    for run in runs:
        (done if run_one(run, args) else failed).append(run)
    if not args.dry_run and done:
        if score(done, args) != 0:
            return 1
    for run in failed:
        print(f"failed: {run.arm} / {run.prompt}; rerun to retry", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
