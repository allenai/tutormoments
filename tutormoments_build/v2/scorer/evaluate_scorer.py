"""Score v2 predictions against the gold labels: precision, recall, F1.

Reads the predictions ``classify_excerpts.py`` writes to
``<pred-dir>/<model>/<prompt version>/<excerpt width>/<split>.jsonl``. Each record
carries the gold ``labels`` it was made against.

Three binary tasks are scored, positive class = True:

  scaffolding        action_direction.scaffolding      vs labels.scaffolding_present
  rigor              action_direction.rigor            vs labels.rigor_present
  over-scaffolding   over_scaffolding.over_scaffolding vs labels.over_scaffolding_present

Each is reported in up to three blocks:

  all moments      every moment with a usable prediction
  agreed           moments whose annotators agreed on that label
  short moments    moments with at most ``--short-tutor-turns`` tutor turns after the
                   cut (default 3, a replay's length)

**Agreed.** Needs per-label ``agreement`` flags in the ground truth
(``--ground-truth-dir``), joined on ``moment_id``. The current build
(``build_ground_truth.py``) doesn't write them, so this block is skipped with a note.

**Short moments.** Turns are counted by ``excerpts.count_tutor_turns`` over the
annotated moment in the transcripts (``--transcripts``). The block therefore holds the
same moments whichever excerpts the predictions read.

**Not scored.** A moment with no usable prediction (never classified, not asked, a
failed request, an unparsed response) is left out and counted by reason. Treating it as
"no" would reward failures, since most gold answers on some tasks are "no".
Over-scaffolding is asked only where gold marks scaffolding.

**Mismatched data.** Predictions from a different release build than the ground truth
are not scored unless ``--allow-build-mismatch`` is given. If a moment's gold labels
have changed since it was classified, the run says so.

Usage::

    python -m tutormoments_build.v2.scorer.evaluate_scorer
    python -m tutormoments_build.v2.scorer.evaluate_scorer --model claude-opus-5
    python -m tutormoments_build.v2.scorer.evaluate_scorer --prompt-version 1
    python -m tutormoments_build.v2.scorer.evaluate_scorer --context-turns 20
    python -m tutormoments_build.v2.scorer.evaluate_scorer --splits dev test
    python -m tutormoments_build.v2.scorer.evaluate_scorer --short-tutor-turns 2
    python -m tutormoments_build.v2.scorer.evaluate_scorer --ground-truth-dir temp/release/builds/<build_id>/benchmark

By default every prompt version and excerpt width found is scored, for comparison.
"""

import argparse
import json
import logging
import os
import sys
from collections import Counter

from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments_build.v2.common import excerpts, release_data
from tutormoments_build.v2.scorer.classify_excerpts import (
    DEFAULT_OUT_DIR,
    DEFAULT_SPLITS,
    PASSES,
)

logger = logging.getLogger("tutormoments_build.v2.scorer.evaluate_scorer")

DEFAULT_GROUND_TRUTH_DIR = excerpts.DEFAULT_GROUND_TRUTH_DIR

# Moments with at most this many tutor turns after the cut get their own report
# block. Replays and the truncated human excerpts run 3 tutor turns, so this
# block is the human moments of the same length.
SHORT_TUTOR_TURNS = 3
DEFAULT_TRANSCRIPTS = excerpts.DEFAULT_TRANSCRIPTS

# (task name, prediction pass, field in that pass, gold field in labels)
TASKS = (
    ("scaffolding", "action_direction", "scaffolding", "scaffolding_present"),
    ("rigor", "action_direction", "rigor", "rigor_present"),
    (
        "over-scaffolding",
        "over_scaffolding",
        "over_scaffolding",
        "over_scaffolding_present",
    ),
)


# Why a moment has no (gold, predicted) pair for a task, in the order they are
# checked, with the report's column header for each. A missing gold label has no
# column: it should not happen, so it gets a line of its own when it does.
NOT_SCORED_COLUMNS = {
    "not_run": "not run",
    "no_post_cut_content": "empty post-cut",
    "not_asked": "not asked",
    "response_failed": "response failed",
    "unparsed": "response parse failed",
}


# ===========================================================================
# Metrics
# ===========================================================================


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def score(pairs: list[tuple[bool, bool]]) -> dict:
    """Confusion counts and precision/recall/F1 over (gold, predicted) pairs."""
    tp = sum(1 for gold, pred in pairs if gold and pred)
    fp = sum(1 for gold, pred in pairs if not gold and pred)
    fn = sum(1 for gold, pred in pairs if gold and not pred)
    tn = sum(1 for gold, pred in pairs if not gold and not pred)

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {
        "n": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support": tp + fn,  # gold positives
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * precision * recall, precision + recall),
        "accuracy": _ratio(tp + tn, len(pairs)),
    }


def not_scored_reason(record: dict, pass_name: str, field: str, gold_field: str):
    """Why ``record`` can't be scored for one task, or None if it can.

    One of the ``NOT_SCORED_COLUMNS`` keys, or ``"no_gold"``:

      not_asked        gold marks no scaffolding, so over-scaffolding wasn't asked
      response_failed  the request errored, or its result is missing from the file
      not_run          the pass was excluded with --passes (records without a ``passes``
                       field ran every pass)
    """
    if pass_name not in record.get("passes", PASSES):
        return "not_run"
    result = record.get(pass_name)
    if result is None:
        if record.get("skipped"):
            return "no_post_cut_content"
        if pass_name == "over_scaffolding" and not record.get("over_scaffolding_asked"):
            return "not_asked"
        return "response_failed"
    if result.get(field) is None:
        return "response_failed" if result.get("error") else "unparsed"
    if (record.get("labels") or {}).get(gold_field) is None:
        return "no_gold"
    return None


def collect(records: list[dict], pass_name: str, field: str, gold_field: str) -> tuple:
    """Return ([(gold, predicted), ...], Counter of not-scored reasons) for one task."""
    pairs, not_scored = [], Counter()
    for record in records:
        reason = not_scored_reason(record, pass_name, field, gold_field)
        if reason:
            not_scored[reason] += 1
            continue
        pairs.append(
            (bool(record["labels"][gold_field]), bool(record[pass_name][field]))
        )
    return pairs, not_scored


def _not_scored(reasons: Counter) -> dict:
    """The per-block not-scored fields: the total and its breakdown by reason."""
    return {"missing": sum(reasons.values()), "not_scored": dict(reasons)}


def agreed_records(
    records: list[dict], agreement: dict[str, dict], gold_field: str
) -> tuple[list[dict], int]:
    """Records whose annotators agreed on one label. Returns (kept, n_unknown).

    ``n_unknown`` counts moments with no agreement flags, which have left the ground
    truth since they were classified. They are dropped.

    For over-scaffolding, the flag is agreement on the declared scaffolding amount,
    which is what the gold label is built from.
    """
    kept, unknown = [], 0
    for record in records:
        flags = agreement.get(record.get("moment_id"))
        if flags is None:
            unknown += 1
            continue
        if flags.get(gold_field):
            kept.append(record)
    return kept, unknown


def short_records(
    records: list[dict], tutor_turns: dict[str, int], max_turns: int
) -> tuple[list[dict], int]:
    """Records whose moment has at most ``max_turns`` tutor turns after the cut.

    ``tutor_turns`` is ``excerpts.tutor_turns_by_moment``. Returns (kept, n_unknown);
    ``n_unknown`` counts moments with no turn count (not in the ground truth, or no
    transcript found), which are dropped.
    """
    kept, unknown = [], 0
    for record in records:
        turns = tutor_turns.get(record["moment_id"])
        if turns is None:
            unknown += 1
            continue
        if turns <= max_turns:
            kept.append(record)
    return kept, unknown


# ===========================================================================
# Reading
# ===========================================================================


def read_predictions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_ground_truth(ground_truth_dir: str, split: str) -> list[dict] | None:
    """One split's ground-truth records, or None if the file is missing.

    Not an error, because the all-moments block doesn't need the ground truth.
    """
    path = os.path.join(ground_truth_dir, f"{split}.jsonl")
    if not os.path.exists(path):
        logger.warning(
            "no ground truth at %s; reporting all moments only, without the "
            "annotator-agreement subset",
            path,
        )
        return None
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def agreement_by_moment(ground_truth: list[dict]) -> dict[str, dict] | None:
    """{moment_id: whether the annotators agreed, per label}.

    None if no record carries ``agreement`` (the majority-vote build doesn't write it),
    so the agreed block is skipped, not reported as zeros.
    """
    if not any("agreement" in r for r in ground_truth):
        return None
    return {r["moment_id"]: (r.get("agreement") or {}) for r in ground_truth}


# Shared with the replay and taxonomy scorers (see release_data).
prediction_builds = release_data.record_builds
build_mismatch = release_data.build_mismatch


def stale_moments(predictions: list[dict], ground_truth: list[dict]) -> list[str]:
    """Moments whose gold labels have changed since the predictions were made.

    These should be classified again. Scoring still goes ahead, with a warning.
    """
    gold = {r["moment_id"]: r.get("labels") or {} for r in ground_truth}
    return sorted(
        record["moment_id"]
        for record in predictions
        if record["moment_id"] in gold
        and (record.get("labels") or {}) != gold[record["moment_id"]]
    )


def _subdirectories(path: str) -> list[str]:
    return sorted(
        name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))
    )


def find_models(pred_dir: str, model: str | None) -> list[str]:
    """Model subdirectory names to evaluate: the one asked for, or all present."""
    if model:
        return [model.replace("/", "_")]
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(
            f"no predictions at {pred_dir}; run "
            "`python -m tutormoments_build.v2.scorer.classify_excerpts` first"
        )
    return _subdirectories(pred_dir)


def find_prompt_versions(model_dir: str, prompt_version: str | None) -> list[str]:
    """Prompt versions to score under one model: the one asked for, or all present.

    Sorted numerically, so v10 comes after v9.
    """
    if prompt_version:
        return [prompt_version]
    if not os.path.isdir(model_dir):
        return []
    return sorted(
        _subdirectories(model_dir),
        key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else n),
    )


def find_widths(version_dir: str, width: str | None) -> list[str]:
    """Excerpt widths to score under one prompt version: the one asked for, or all.

    Sorted widest first. Directories that aren't width keys are skipped.
    """
    if width:
        return [width]
    if not os.path.isdir(version_dir):
        return []
    return excerpts.sort_widths(
        name
        for name in _subdirectories(version_dir)
        if name == excerpts.FULL_KEY or name.isdigit()
    )


def evaluate(
    records: list[dict],
    agreement: dict[str, dict] | None = None,
    tutor_turns: dict[str, int] | None = None,
    short_turns: int = SHORT_TUTOR_TURNS,
) -> list[dict]:
    """Score every task over one split's prediction records.

    Each row has three subsets, described in the module docstring: ``all``, ``agreed``
    (None without agreement flags) and ``short`` (at most ``short_turns`` turns; without
    ``tutor_turns``, every moment counts as unknown).
    """
    short, short_unknown = short_records(records, tutor_turns or {}, short_turns)

    rows = []
    for name, pass_name, field, gold_field in TASKS:
        pairs, reasons = collect(records, pass_name, field, gold_field)
        row = {"task": name, "all": {**_not_scored(reasons), **score(pairs)}}

        if agreement is None:
            row["agreed"] = None
        else:
            kept, unknown = agreed_records(records, agreement, gold_field)
            pairs, reasons = collect(kept, pass_name, field, gold_field)
            row["agreed"] = {
                **_not_scored(reasons),
                "unknown": unknown,
                "contested": len(records) - len(kept) - unknown,
                **score(pairs),
            }

        pairs, reasons = collect(short, pass_name, field, gold_field)
        row["short"] = {
            **_not_scored(reasons),
            "unknown": short_unknown,
            "turns": short_turns,
            "moments": len(short),
            "of_moments": len(records) - short_unknown,
            **score(pairs),
        }
        rows.append(row)
    return rows


# ===========================================================================
# Reporting
# ===========================================================================


def _score_line(task: str, scores: dict) -> str:
    return (
        f"  {task:<18}{scores['n']:>6}{scores['support']:>10}"
        f"{scores['tp']:>5}{scores['fp']:>5}{scores['fn']:>5}{scores['tn']:>5}"
        f"{scores['precision']:>8.2f}{scores['recall']:>7.2f}{scores['f1']:>7.2f}"
    ) + "".join(
        f"{scores['not_scored'].get(key, 0):>{len(header) + 2}}"
        for key, header in NOT_SCORED_COLUMNS.items()
    )


def _no_gold_lines(rows: list[dict], block: str) -> list[str]:
    """A warning per task whose ``block`` has moments with no gold label."""
    return [
        f"  {row['task']}: {row[block]['not_scored']['no_gold']} moment(s) have "
        "no gold label and were not scored"
        for row in rows
        if row[block]["not_scored"].get("no_gold")
    ]


def report(
    model: str, prompt_version: str, width: str, split: str, rows: list[dict]
) -> str:
    """The text report for one split: one block per subset."""
    header = (
        f"  {'task':<18}{'n':>6}{'gold yes':>10}{'TP':>5}{'FP':>5}{'FN':>5}{'TN':>5}"
        f"{'prec':>8}{'rec':>7}{'F1':>7}"
    ) + "".join(
        f"{header:>{len(header) + 2}}" for header in NOT_SCORED_COLUMNS.values()
    )
    lines = [
        "",
        f"  {model}  --  prompts v{prompt_version}  --  @{width} excerpt  --  {split}",
        "",
        header,
        f"  {'-' * (len(header) - 2)}",
        "  all moments",
    ]
    lines += [_score_line(row["task"], row["all"]) for row in rows]
    lines += _no_gold_lines(rows, "all")

    scored = [row for row in rows if row["agreed"] is not None]
    if scored:
        lines += ["", "  annotators agreed on the construct (ground-truth flags)"]
        lines += [_score_line(row["task"], row["agreed"]) for row in scored]
        lines += _no_gold_lines(scored, "agreed")
        dropped = ",  ".join(
            f"{row['task']} {row['agreed']['contested']}" for row in scored
        )
        lines.append(f"  contested moments left out:  {dropped}")
        unknown = max(row["agreed"]["unknown"] for row in scored)
        if unknown:
            lines.append(
                f"  {unknown} moment(s) are not in the ground truth and are in "
                "neither block"
            )
    else:
        lines += [
            "",
            "  no agreement flags in the ground truth; the agreement subset was skipped",
        ]

    short = rows[0]["short"]
    lines += ["", f"  {short['turns']} or fewer tutor turns after the cut"]
    lines += [_score_line(row["task"], row["short"]) for row in rows]
    lines += _no_gold_lines(rows, "short")
    lines.append(
        f"  {short['moments']} of {short['of_moments']} moment(s); tutor turns "
        "in the annotated moment, consecutive tutor rows counted as one"
    )
    if short["unknown"]:
        lines.append(
            f"  {short['unknown']} moment(s) have no tutor-turn count (not in "
            "the ground truth or transcripts) and are left out of this block"
        )

    lines += [
        "",
        f"  positive class = True; moments in the last {len(NOT_SCORED_COLUMNS)} "
        "columns have no prediction and are left out of n, not counted as 'no'",
    ]
    lines.append(
        "  the short block slices the moments, not the labels, so it drops "
        "positives and negatives alike"
    )
    lines.append("")
    return "\n".join(lines)


def load_tutor_turns(ground_truth_dir: str, transcripts: list[str]) -> dict[str, int]:
    """``excerpts.tutor_turns_by_moment``, or {} if an input file is missing.

    Every moment is then reported as having no count, and the run goes on.
    """
    try:
        return excerpts.tutor_turns_by_moment(ground_truth_dir, transcripts)
    except FileNotFoundError as error:
        logger.warning("%s; the short-moment block will be empty", error)
        return {}


# ===========================================================================
# CLI
# ===========================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.scorer.evaluate_scorer",
        description="Score v2 predictions against the gold labels",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
    )
    parser.add_argument("--pred-dir", default=DEFAULT_OUT_DIR, metavar="DIR")
    parser.add_argument(
        "--ground-truth-dir",
        default=DEFAULT_GROUND_TRUTH_DIR,
        metavar="DIR",
        help="Ground truth to check the predictions' gold labels against, and "
        "to read per-construct agreement flags from where its records carry them.",
    )
    parser.add_argument(
        "--allow-build-mismatch",
        action="store_true",
        help="Score predictions made from a release build other than the "
        "ground truth's (refused by default)",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="Model whose predictions to score. Default: every model found "
        "under --pred-dir.",
    )
    parser.add_argument(
        "--prompt-version",
        default=None,
        metavar="VERSION",
        help="Prompt version whose predictions to score. Default: every "
        "version found under each model.",
    )
    parser.add_argument(
        "--context-turns",
        default=None,
        metavar="WIDTH",
        help="Excerpt width whose predictions to score (`full` or a turn "
        "count). Default: every width found under each prompt version.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="Which prediction splits to score",
    )
    parser.add_argument(
        "--transcripts",
        nargs="+",
        default=list(DEFAULT_TRANSCRIPTS),
        metavar="FILE",
        help="One transcripts file per provider, to count each moment's tutor "
        "turns after the cut for the short block",
    )
    parser.add_argument(
        "--short-tutor-turns",
        type=int,
        default=SHORT_TUTOR_TURNS,
        metavar="N",
        help="Report a separate block over the moments with N or fewer tutor "
        "turns after the cut point",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        metavar="FILE",
        help="Also write the scores as JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)

    # One read per split, shared across every model and prompt version: they are
    # all scored against the same gold.
    agreement, ground_truths, gold_builds = {}, {}, {}
    for split in args.splits:
        ground_truth = read_ground_truth(args.ground_truth_dir, split)
        if ground_truth is not None:
            gold_builds[split] = release_data.provenance(
                [os.path.join(args.ground_truth_dir, f"{split}.jsonl")]
            )["build_id"]
        agreement[split] = (
            agreement_by_moment(ground_truth) if ground_truth is not None else None
        )
        if ground_truth is not None:
            ground_truths[split] = ground_truth
            if agreement[split] is None:
                logger.info(
                    "%s ground truth carries no agreement flags; skipping the "
                    "agreement subset",
                    split,
                )

    tutor_turns = load_tutor_turns(args.ground_truth_dir, args.transcripts)

    results = []
    refused = 0
    for model in find_models(args.pred_dir, args.model):
        model_dir = os.path.join(args.pred_dir, model)
        versions = find_prompt_versions(model_dir, args.prompt_version)
        if not versions:
            logger.warning("no prompt-version directories under %s", model_dir)
            continue
        for version in versions:
            version_dir = os.path.join(model_dir, version)
            widths = find_widths(version_dir, args.context_turns)
            if not widths:
                logger.warning("no excerpt-width directories under %s", version_dir)
                continue
            for width in widths:
                for split in args.splits:
                    path = os.path.join(version_dir, width, f"{split}.jsonl")
                    if not os.path.exists(path):
                        logger.warning("no predictions at %s; skipping", path)
                        continue
                    predictions = read_predictions(path)
                    if split in gold_builds:
                        others = build_mismatch(predictions, gold_builds[split])
                        if others and not args.allow_build_mismatch:
                            logger.error(
                                "%s was made from release build(s) %s, not the "
                                "ground truth's %s; not scored (re-run excerpts and "
                                "classify_excerpts, or pass --allow-build-mismatch)",
                                path,
                                ", ".join(map(str, others)),
                                gold_builds[split],
                            )
                            refused += 1
                            continue
                    if split in ground_truths:
                        stale = stale_moments(predictions, ground_truths[split])
                        if stale:
                            logger.warning(
                                "%d moment(s) in %s carry gold labels that differ "
                                "from the current ground truth (e.g. %s); re-run "
                                "classify_excerpts to score against today's gold",
                                len(stale),
                                path,
                                ", ".join(stale[:3]),
                            )
                    rows = evaluate(
                        predictions,
                        agreement[split],
                        tutor_turns,
                        args.short_tutor_turns,
                    )
                    results.append(
                        {
                            "model": model,
                            "prompt_version": version,
                            "context_turns": width,
                            "split": split,
                            "release_builds": prediction_builds(predictions),
                            "tasks": rows,
                        }
                    )
                    print(report(model, version, width, split, rows))

    if not results and not refused:
        logger.error("no prediction files found under %s", args.pred_dir)
        return 1

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)
            fh.write("\n")
        logger.info("wrote %s", args.json_out)

    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
