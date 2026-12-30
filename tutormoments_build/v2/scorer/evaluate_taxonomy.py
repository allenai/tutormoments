"""Compare ``taxonomy.py``'s predicted action labels with the adjudicators' gold.

Reports these per model, prompt version, excerpt width and split, and alongside them
how well the first and second pass annotators agree on the same moments:

  jaccard    mean per-moment |A & B| / |A | B| (1.0 where both sets are empty)
  micro      precision, recall and F1 over all label decisions pooled
  macro      F1 averaged over labels, each weighted equally (the labels
             either side used)
  weighted   F1 averaged over labels, each weighted by its reference count
  labels     mean labels per moment on each side
  per label  precision, recall and F1 for each category
  confusion  a multi-label confusion matrix (``confusion``, in --json only)

Metrics cover all compared moments, then each family (scaffolding, rigor) on its own,
with both sides cut to that family's labels. A moment comparing both families is in
both rows. Per-label scores and confusion matrices use the same per-family sets.

**Which families are compared.** For the model, those the gold ``scaffolding_present``
/ ``rigor_present`` labels mark, which is also what the prompt was told. The
adjudicators' strategies in an unmarked family are ignored; this can happen because the
labels are a majority over every annotator.

**Gold.** Read from the release build's ``annotations/<provider>.jsonl``. A moment's
gold set is the union of its adjudicators' ``scaffolding_strategies`` and
``rigor_strategies``. Adjudicators who threw the moment out or left the action section
blank contribute nothing; a moment none of them answered has no gold.

**Label names.** Gold names are mapped to the prompt's (``GOLD_ALIASES``):

  re_explain, re_explain_procedure    re_explain
  simpler_language                    re_explain
  different_representation            diff_rep

Only gold is mapped, so a predicted ``simpler_language`` never matches. A prompt version
whose labels group the annotators' strategies has its own map (``GOLD_GROUPS``, e.g.
version 7 maps ``guiding_questions`` to ``guided_solving``). History is in
``prompts/v2/classify_action/README.md``. Free-text "other" strategies are not compared,
and predicted labels the prompt doesn't list are counted separately.

**Short moments.** The model is also scored on only the moments with at most
``--short-tutor-turns`` tutor turns after the cut (default 3, a replay's length),
counted as in ``evaluate_scorer``. Moments with no count are left out and reported.

**First vs second pass.** Compares the selector's strategies with the reannotator's,
over the split's ground-truth moments (``--ground-truth-dir``). A family is compared
only where both marked it present; a moment with no such family is left out. Uses the
newest prompt's labels and gold map.

**Mismatched builds.** Predictions from a different release build than the gold are
scored with a warning. ``--no-allow-build-mismatch`` refuses them.

Usage::

    python -m tutormoments_build.v2.scorer.evaluate_taxonomy
    python -m tutormoments_build.v2.scorer.evaluate_taxonomy --model claude-opus-5
    python -m tutormoments_build.v2.scorer.evaluate_taxonomy --splits dev test
    python -m tutormoments_build.v2.scorer.evaluate_taxonomy --json scores.json
    python -m tutormoments_build.v2.scorer.evaluate_taxonomy --prompt-version 1
    python -m tutormoments_build.v2.scorer.evaluate_taxonomy --short-tutor-turns 2

Predictions are read from ``<pred-dir>/<model>/<prompt-version>/<width>/``. By default
every version present is scored, each with its own labels.
"""

import argparse
import json
import logging
import os
import statistics
import sys
from collections import Counter

from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments_build.v2.common import excerpts, release_data
from tutormoments_build.v2.ground_truth.build_ground_truth import (
    adjudications,
    answered_payload,
)
from tutormoments_build.v2.scorer.classify_excerpts import DEFAULT_SPLITS
from tutormoments_build.v2.scorer.evaluate_scorer import (
    DEFAULT_TRANSCRIPTS,
    SHORT_TUTOR_TURNS,
    find_prompt_versions,
    find_widths,
    load_tutor_turns,
    read_ground_truth,
    short_records,
)
from tutormoments_build.v2.scorer.taxonomy import (
    ACTION_WORDING,
    DEFAULT_OUT_DIR,
    PROMPT_ROOT,
    default_prompt_version,
    load_template,
    parse_categories,
)

logger = logging.getLogger("tutormoments_build.v2.scorer.evaluate_taxonomy")

DEFAULT_GROUND_TRUTH_DIR = excerpts.DEFAULT_GROUND_TRUTH_DIR
# The release build's annotations, one file per provider.
DEFAULT_ANNOTATIONS_FILES = tuple(
    release_data.build_path("annotations", f"{provider}.jsonl")
    for provider in ("tutoring_provider_a", "tutoring_provider_c")
)

# Gold strategy name -> the prompt's category name. Gold only: predictions are
# not remapped. Keep prompts/v2/classify_action/README.md in sync.
GOLD_ALIASES = {
    "re_explain_procedure": "re_explain",
    "different_representation": "diff_rep",
    # Annotators file "simpler alternative" moves under re_explain.
    "simpler_language": "re_explain",
}

# Prompt version -> its own gold map, for a prompt whose scaffolding labels
# group the annotators' strategies. Versions not listed use GOLD_ALIASES. Every
# gold scaffolding name is listed; rigor names pass through unchanged unless
# listed (version 11 folds define_term into justify_explain). Gold
# only, like GOLD_ALIASES. Keep prompts/v2/classify_action/README.md in sync.
GOLD_GROUPS = {
    "7": {
        "guiding_questions": "guided_solving",
        "break_into_steps": "guided_solving",
        "co_solve": "guided_solving",
        "re_explain": "explaining_and_modeling",
        "re_explain_procedure": "explaining_and_modeling",
        "simpler_language": "explaining_and_modeling",
        "different_representation": "explaining_and_modeling",
        "draw_diagram": "explaining_and_modeling",
        "model_example": "explaining_and_modeling",
        "hint": "cue",
        "highlight_problem_text": "cue",
        "reduce_options": "cue",
        "remind_prior_problem": "cue",
        "give_answer": "give_answer",
        "state_correction": "state_correction",
    },
}
# Version 8 has the same groups as version 7.
GOLD_GROUPS["8"] = GOLD_GROUPS["7"]
# Version 9 has three scaffolding groups. It differs from version 7 in putting the
# cue strategies in guided_solving, and give_answer and state_correction in telling.
GOLD_GROUPS["9"] = {
    **GOLD_GROUPS["7"],
    "hint": "guided_solving",
    "highlight_problem_text": "guided_solving",
    "reduce_options": "guided_solving",
    "remind_prior_problem": "guided_solving",
    "give_answer": "telling",
    "state_correction": "telling",
}
# Version 10 has the same groups as version 9, but calls telling
# answer_or_correction.
GOLD_GROUPS["10"] = {
    **GOLD_GROUPS["9"],
    "give_answer": "answer_or_correction",
    "state_correction": "answer_or_correction",
}
# Version 11 has the same groups as version 10, and counts the rigor label
# define_term as justify_explain.
GOLD_GROUPS["11"] = {**GOLD_GROUPS["10"], "define_term": "justify_explain"}

# (gold list key, free-text key, family) in an adjudicator's final.action.
GOLD_STRATEGY_FIELDS = (
    ("scaffolding_strategies", "scaffolding_strategy_other", "scaffolding"),
    ("rigor_strategies", "rigor_strategy_other", "rigor"),
)

# Strategy family -> the gold label that marks it present.
FAMILY_LABELS = {
    "scaffolding": "scaffolding_present",
    "rigor": "rigor_present",
}

# Why a moment drops out of the gold/prediction pairing.
NO_GOLD = "no_answered_adjudicator"
NOT_ASKED = "not_asked"
UNPARSED = "prediction_unparsed"

# The two passes compared with each other.
FIRST_PASS = "selector"
SECOND_PASS = "reannotator"

# Why a moment drops out of the first/second pass pairing.
MISSING_PASS = "missing_pass"
PASS_ABSTAINED = "pass_abstained"
NO_AGREED_FAMILY = "no_family_both_marked_present"

# The confusion matrix's row / column for "no label to pair with".
NONE = "(none)"

ALL = "all"


# ===========================================================================
# Gold
# ===========================================================================


def gold_aliases(version: str | None) -> dict[str, str]:
    """A prompt version's gold map: its ``GOLD_GROUPS`` entry, else ``GOLD_ALIASES``."""
    return GOLD_GROUPS.get(version, GOLD_ALIASES)


def gold_label(name: str, aliases: dict[str, str] = GOLD_ALIASES) -> str:
    """A gold strategy name in the prompt's vocabulary."""
    name = name.strip().lower()
    return aliases.get(name, name)


def annotation_actions(
    annotation: dict, aliases: dict[str, str] = GOLD_ALIASES
) -> dict | None:
    """One annotator's action labels, or None if they answered nothing.

    Works for any role. Returns ``{"actions": set, "by_family": {family: set},
    "present": {family: bool}, "other": {family: text}}``, with names mapped through
    ``aliases``.
    """
    payload = answered_payload(annotation)
    if payload is None:
        return None
    action = payload["action"]
    by_family: dict[str, set[str]] = {}
    other: dict[str, str] = {}
    for list_key, other_key, family in GOLD_STRATEGY_FIELDS:
        by_family[family] = {gold_label(name, aliases) for name in action.get(list_key) or []}
        text = str(action.get(other_key) or "").strip()
        if text:
            other[family] = text
    actions = set().union(*by_family.values())
    present = {
        family: bool(action.get(label)) for family, label in FAMILY_LABELS.items()
    }
    return {
        "actions": actions,
        "by_family": by_family,
        "present": present,
        "other": other,
    }


def moment_gold(
    annotations: list[dict], aliases: dict[str, str] = GOLD_ALIASES
) -> dict | None:
    """The union of a moment's answered adjudicators' labels, or None if none.

    ``annotations`` are a release row's entries: one per annotator and role.
    """
    answered = []
    for annotation in adjudications(annotations):
        found = annotation_actions(annotation, aliases)
        if found is not None:
            answered.append((annotation["annotator"], found))
    if not answered:
        return None
    return {
        # Every family, before the gold labels select which ones count.
        "actions": frozenset().union(*(found["actions"] for _, found in answered)),
        "by_family": {
            family: frozenset().union(
                *(found["by_family"][family] for _, found in answered)
            )
            for _, _, family in GOLD_STRATEGY_FIELDS
        },
        "adjudicators": [label for label, _ in answered],
        # Per adjudicator, so a disagreement between the two stays readable.
        "per_adjudicator": {
            label: sorted(found["actions"]) for label, found in answered
        },
        "other": {label: found["other"] for label, found in answered if found["other"]},
    }


def load_annotations(
    annotations_paths=DEFAULT_ANNOTATIONS_FILES,
) -> dict[str, list[dict]]:
    """Return {moment_id: annotations} from release annotation files.

    Rows for transcripts with no key moments are skipped.
    """
    release_data.require_local(annotations_paths)
    out: dict[str, list[dict]] = {}
    for path in annotations_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("moment"):
                    out[row["moment"]["moment_id"]] = row.get("annotations") or []
    return out


def gold_by_moment(
    annotations: dict[str, list[dict]], aliases: dict[str, str] = GOLD_ALIASES
) -> dict[str, dict]:
    """Return {moment_id: gold record} for every moment an adjudicator answered."""
    out: dict[str, dict] = {}
    for moment_id, moment_annotations in annotations.items():
        gold = moment_gold(moment_annotations, aliases)
        if gold is not None:
            out[moment_id] = gold
    return out


def load_gold(
    annotations_paths=DEFAULT_ANNOTATIONS_FILES, aliases: dict[str, str] = GOLD_ALIASES
) -> dict[str, dict]:
    """``gold_by_moment``, read straight from release annotation files."""
    return gold_by_moment(load_annotations(annotations_paths), aliases)


# ===========================================================================
# Predictions
# ===========================================================================


def prediction_actions(record: dict) -> dict | None:
    """One taxonomy.py record's predicted labels, or None if it has none to use.

    None means the moment wasn't asked (``record["skipped"]``) or its response didn't
    parse (``record["taxonomy"]["parse_error"]``). Labels the prompt doesn't list go to
    ``unknown``.
    """
    taxonomy = record.get("taxonomy")
    if not taxonomy or taxonomy.get("actions") is None:
        return None
    known = {a["category"] for a in taxonomy["actions"] if a.get("family")}
    unknown = {a["category"] for a in taxonomy["actions"] if not a.get("family")}
    return {"actions": frozenset(known), "unknown": frozenset(unknown)}


def load_predictions(path: str) -> dict[str, dict]:
    """Return {moment_id: taxonomy.py record} from one predictions JSONL."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no predictions at {path}; run `python -m tutormoments_build.v2.scorer.taxonomy`"
        )
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                record = json.loads(line)
                out[record["moment_id"]] = record
    return out


# ===========================================================================
# Pairing
# ===========================================================================


def present_gold(moment: dict, labels: dict) -> frozenset:
    """The union of the families' strategies whose gold label is present."""
    return frozenset().union(
        *(
            moment["by_family"][family]
            for family, label in FAMILY_LABELS.items()
            if labels.get(label)
        )
    )


def pair(
    gold: dict[str, dict], predictions: dict[str, dict]
) -> tuple[list[dict], Counter]:
    """Join gold and predicted label sets per predicted moment.

    Returns (pairs, dropped). Each pair has ``moment_id``, ``split``, the ``action``
    wording the prompt was told, ``gold`` / ``pred`` frozensets and ``pred_unknown``.
    ``gold`` holds only the families marked present (``present_gold``). Moments that
    can't be compared are counted by reason in ``dropped``.
    """
    pairs: list[dict] = []
    dropped: Counter = Counter()
    for moment_id, record in predictions.items():
        if not record.get("asked"):
            dropped[NOT_ASKED] += 1
            continue
        pred = prediction_actions(record)
        if pred is None:
            dropped[UNPARSED] += 1
            continue
        moment = gold.get(moment_id)
        if moment is None:
            dropped[NO_GOLD] += 1
            continue
        pairs.append(
            {
                "moment_id": moment_id,
                "split": record.get("split"),
                "action": record.get("action"),
                "gold": present_gold(moment, record.get("labels") or {}),
                "pred": pred["actions"],
                "pred_unknown": pred["unknown"],
                "n_adjudicators": len(moment["adjudicators"]),
            }
        )
    return pairs, dropped


# ===========================================================================
# First vs second pass
# ===========================================================================


def _role(annotations: list[dict], role: str) -> dict | None:
    for annotation in annotations:
        if annotation.get("role") == role:
            return annotation
    return None


def pass_pairs(
    annotations: dict[str, list[dict]],
    moment_ids,
    aliases: dict[str, str] = GOLD_ALIASES,
) -> tuple[list[dict], Counter]:
    """Join the first and second pass's strategies on each of ``moment_ids``.

    Returns (pairs, dropped). Each pair has ``moment_id``, ``action`` (the
    ``ACTION_WORDING`` of the families compared), and ``first`` / ``second`` frozensets
    with only the families both passes marked present. ``dropped`` counts moments by
    reason, plus ``disagreed_<family>`` where the passes disagreed on a family's
    presence.
    """
    pairs: list[dict] = []
    dropped: Counter = Counter()
    for moment_id in moment_ids:
        moment_annotations = annotations.get(moment_id) or []
        first = _role(moment_annotations, FIRST_PASS)
        second = _role(moment_annotations, SECOND_PASS)
        if first is None or second is None:
            dropped[MISSING_PASS] += 1
            continue
        first = annotation_actions(first, aliases)
        second = annotation_actions(second, aliases)
        if first is None or second is None:
            dropped[PASS_ABSTAINED] += 1
            continue
        families = []
        for family in FAMILY_LABELS:
            if first["present"][family] and second["present"][family]:
                families.append(family)
            elif first["present"][family] != second["present"][family]:
                dropped[f"disagreed_{family}"] += 1
        if not families:
            dropped[NO_AGREED_FAMILY] += 1
            continue
        pairs.append(
            {
                "moment_id": moment_id,
                "action": ACTION_WORDING[
                    ("scaffolding" in families, "rigor" in families)
                ],
                "first": frozenset().union(*(first["by_family"][f] for f in families)),
                "second": frozenset().union(
                    *(second["by_family"][f] for f in families)
                ),
            }
        )
    return pairs, dropped


# ===========================================================================
# Metrics
# ===========================================================================


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _f1(tp: int, fp: int, fn: int) -> float | None:
    """F1, or None where neither side used the label."""
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else None


def jaccard(a: frozenset, b: frozenset) -> float:
    """|a & b| / |a | b|; two empty sets agree perfectly."""
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def confusion(sets: list[tuple[frozenset, frozenset]]) -> dict[str, Counter]:
    """{reference label: Counter(compared label)} over (reference, compared) sets.

    A label on both sides goes on the diagonal. Within a moment, each reference label
    the compared side missed is paired with every label it added. A miss with nothing
    added goes in the ``NONE`` column; an addition with nothing missed goes in the
    ``NONE`` row. So a row's off-diagonal cells show what the compared side said
    instead.
    """
    matrix: dict[str, Counter] = {}
    for reference, compared in sets:
        for label in reference & compared:
            matrix.setdefault(label, Counter())[label] += 1
        missed, added = reference - compared, compared - reference
        for row in missed or {NONE}:
            for column in added or {NONE}:
                if row != NONE or column != NONE:
                    matrix.setdefault(row, Counter())[column] += 1
    return matrix


def set_metrics(sets: list[tuple[frozenset, frozenset]]) -> dict:
    """Every set metric over (reference, compared) label sets.

    Jaccard, micro precision/recall/F1, macro and weighted F1, and label counts.
    """
    per_label: dict[str, Counter] = {}
    for reference, compared in sets:
        for label in reference | compared:
            counts = per_label.setdefault(label, Counter())
            counts[
                "tp"
                if label in reference and label in compared
                else "fn"
                if label in reference
                else "fp"
            ] += 1
    totals = Counter()
    for counts in per_label.values():
        totals.update(counts)
    label_scores = {
        label: {
            "precision": _ratio(c["tp"], c["tp"] + c["fp"]),
            "recall": _ratio(c["tp"], c["tp"] + c["fn"]),
            "f1": _f1(c["tp"], c["fp"], c["fn"]),
        }
        for label, c in sorted(per_label.items())
    }

    return {
        "n": len(sets),
        "jaccard": statistics.fmean(jaccard(r, c) for r, c in sets) if sets else None,
        "micro_precision": _ratio(totals["tp"], totals["tp"] + totals["fp"]),
        "micro_recall": _ratio(totals["tp"], totals["tp"] + totals["fn"]),
        "micro_f1": _f1(totals["tp"], totals["fp"], totals["fn"]),
        # Unweighted mean over the labels either side used, so a rare label
        # counts as much as a common one.
        "macro_f1": (
            statistics.fmean(s["f1"] for s in label_scores.values())
            if label_scores
            else None
        ),
        # Mean over labels weighted by reference count (tp + fn), so a label
        # only the compared side used carries no weight.
        "weighted_f1": (
            sum(
                (per_label[label]["tp"] + per_label[label]["fn"]) * s["f1"]
                for label, s in label_scores.items()
            )
            / (totals["tp"] + totals["fn"])
            if totals["tp"] + totals["fn"]
            else None
        ),
        "mean_reference_labels": (
            statistics.fmean(len(r) for r, _ in sets) if sets else None
        ),
        "mean_compared_labels": (
            statistics.fmean(len(c) for _, c in sets) if sets else None
        ),
        "per_label": {
            label: {**dict(per_label[label]), **scores}
            for label, scores in label_scores.items()
        },
    }


def families_compared(action: str) -> list[str]:
    """The families an ``ACTION_WORDING`` value names, e.g. "scaffold" -> scaffolding."""
    flags = next(key for key, wording in ACTION_WORDING.items() if wording == action)
    return [family for family, flag in zip(FAMILY_LABELS, flags) if flag]


def family_sets(
    pairs: list[dict],
    family: str,
    reference: str,
    compared: str,
    categories: dict[str, str],
) -> list[tuple[frozenset, frozenset]]:
    """(reference, compared) sets for the pairs that compare ``family``.

    Both sides are cut to that family's labels, so a miss in one family is never paired
    with an addition in the other.
    """
    return [
        tuple(
            frozenset(label for label in p[side] if categories.get(label) == family)
            for side in (reference, compared)
        )
        for p in pairs
        if family in families_compared(p["action"])
    ]


def off_family_labels(
    pairs: list[dict], compared: str, categories: dict[str, str]
) -> Counter:
    """Counts of compared labels from a family the moment does not compare.

    For example, a rigor strategy predicted on a moment the prompt was told was
    scaffolding only. These are left out of every metric and confusion matrix, and
    reported only here.
    """
    out: Counter = Counter()
    for p in pairs:
        families = families_compared(p["action"])
        out.update(l for l in p[compared] if categories.get(l) not in families)
    return out


def _compared_families_only(
    labels: frozenset, action: str, categories: dict[str, str]
) -> frozenset:
    """``labels`` cut to the families ``action`` compares."""
    families = families_compared(action)
    return frozenset(label for label in labels if categories.get(label) in families)


def grouped_metrics(
    pairs: list[dict], reference: str, compared: str, categories: dict[str, str]
) -> dict:
    """``set_metrics`` over every pair, then per family with its confusion matrix.

    Families are keyed by gold label, e.g. ``scaffolding_present``. Labels from a family
    the moment does not compare are left out of every row; see ``off_family_labels``.
    """
    groups = {
        ALL: set_metrics(
            [
                tuple(
                    _compared_families_only(p[side], p["action"], categories)
                    for side in (reference, compared)
                )
                for p in pairs
            ]
        )
    }
    for family, label in FAMILY_LABELS.items():
        sets = family_sets(pairs, family, reference, compared, categories)
        groups[label] = {
            **set_metrics(sets),
            "family": family,
            "confusion": {
                row: dict(columns) for row, columns in confusion(sets).items()
            },
        }
    return groups


# ===========================================================================
# Reporting
# ===========================================================================


def _fmt(value: float | None, width: int) -> str:
    return f"{'-':>{width}}" if value is None else f"{value:>{width}.2f}"


_PRF = ("precision", "recall", "f1")


def _metrics_table(groups: dict, reference: str, compared: str) -> list[str]:
    """Precision and recall read ``compared`` against ``reference``."""
    header = (
        f"  {'':<22}{'n':>6}{'jaccard':>9}"
        + "".join(f"{h:>11}" for h in ("micro-P", "micro-R", "micro-F1", "macro-F1", "wtd-F1"))
        + f"{reference + '/moment':>16}{compared + '/moment':>16}"
    )
    lines = [header, f"  {'-' * (len(header) - 2)}"]
    for name, m in groups.items():
        lines.append(
            f"  {name:<22}{m['n']:>6}{_fmt(m['jaccard'], 9)}"
            + "".join(_fmt(m[f"micro_{k}"], 11) for k in _PRF)
            + _fmt(m["macro_f1"], 11)
            + _fmt(m["weighted_f1"], 11)
            + f"{_fmt(m['mean_reference_labels'], 16)}"
            f"{_fmt(m['mean_compared_labels'], 16)}"
        )
    lines.append(f"  P and R read {compared} against {reference}")
    return lines


def _per_label_table(groups: dict, vocabulary: list[str], reference: str) -> list[str]:
    """Precision, recall and F1 per label, one section per family.

    The first column, headed ``reference``'s value, is the label's count on that side.
    Labels are in the prompt's order, then any others alphabetically.
    """
    lines: list[str] = []
    for name, m in groups.items():
        if "family" not in m or not m["per_label"]:
            continue
        per_label = m["per_label"]
        labels = [label for label in vocabulary if label in per_label]
        labels += sorted(set(per_label) - set(labels))
        lines += [
            "",
            f"  {name} per label",
            f"  {'':<26}{reference:>6}{'P':>8}{'R':>8}{'F1':>8}",
        ]
        for label in labels:
            c = per_label[label]
            lines.append(
                f"  {label:<26}{c.get('tp', 0) + c.get('fn', 0):>6}"
                + "".join(_fmt(c[k], 8) for k in _PRF)
            )
    return lines


def _dropped_line(dropped: Counter) -> str:
    return ",  ".join(f"{reason} {n}" for reason, n in sorted(dropped.items()))


def _block(
    title: str,
    groups: dict,
    dropped: Counter,
    vocabulary: list[str],
    reference: str,
    compared: str,
    notes: list[str] | None = None,
) -> list[str]:
    lines = ["", title, ""]
    lines += _metrics_table(groups, reference, compared)
    if dropped:
        lines.append(f"  not compared:  {_dropped_line(dropped)}")
    lines += notes or []
    lines += _per_label_table(groups, vocabulary, reference)
    return lines


def _off_family_lines(counts: dict) -> list[str]:
    if not counts:
        return []
    return [
        f"  labels from a family not compared, left out ({sum(counts.values())}):  "
        + ",  ".join(f"{k} {n}" for k, n in counts.items())
    ]


def report_model(result: dict, vocabulary: list[str]) -> str:
    title = (
        f"  {result['model']}  --  prompt v{result['prompt_version']}  --  "
        f"@{result['context_turns']} excerpt  --  "
        f"{result['split']}  --  model vs adjudicator gold"
    )
    lines = _block(
        title,
        result["groups"],
        Counter(result["dropped"]),
        vocabulary,
        "gold",
        "model",
        notes=_off_family_lines(result["off_family_labels"]),
    )
    if result["unknown_labels"]:
        lines.append(
            "  labels not in the prompt, left out:  "
            + ",  ".join(f"{k} {n}" for k, n in result["unknown_labels"].items())
        )

    short = result["short"]
    lines += ["", f"  {short['turns']} or fewer tutor turns after the cut", ""]
    lines += _metrics_table(short["groups"], "gold", "model")
    if short["dropped"]:
        lines.append(f"  not compared:  {_dropped_line(Counter(short['dropped']))}")
    lines += _off_family_lines(short["off_family_labels"])
    lines.append(
        f"  {short['moments']} of {short['of_moments']} moment(s); tutor turns "
        "in the annotated moment, consecutive tutor rows counted as one"
    )
    if short["unknown"]:
        lines.append(
            f"  {short['unknown']} moment(s) have no tutor-turn count (not in "
            "the ground truth or transcripts) and are left out of this block"
        )
    lines += _per_label_table(short["groups"], vocabulary, "gold")
    lines.append("")
    return "\n".join(lines)


def report_passes(result: dict, vocabulary: list[str]) -> str:
    title = (
        f"  {result['split']}  --  first pass ({FIRST_PASS}) vs second pass "
        f"({SECOND_PASS}), families both marked present"
    )
    lines = _block(
        title,
        result["groups"],
        Counter(result["dropped"]),
        vocabulary,
        "first",
        "second",
    )
    lines.append("")
    return "\n".join(lines)


# ===========================================================================
# Evaluation
# ===========================================================================


def evaluate_predictions(
    gold: dict[str, dict],
    predictions: dict[str, dict],
    categories: dict[str, str],
    tutor_turns: dict[str, int] | None = None,
    short_turns: int = SHORT_TUTOR_TURNS,
) -> dict:
    pairs, dropped = pair(gold, predictions)
    unknown = Counter(label for p in pairs for label in p["pred_unknown"])
    short, short_unknown = short_records(
        list(predictions.values()), tutor_turns or {}, short_turns
    )
    short_pairs, short_dropped = pair(gold, {r["moment_id"]: r for r in short})
    return {
        "short": {
            "turns": short_turns,
            "moments": len(short),
            "of_moments": len(predictions) - short_unknown,
            "unknown": short_unknown,
            "groups": grouped_metrics(short_pairs, "gold", "pred", categories),
            "dropped": dict(short_dropped),
            "off_family_labels": dict(
                off_family_labels(short_pairs, "pred", categories).most_common()
            ),
        },
        "groups": grouped_metrics(pairs, "gold", "pred", categories),
        "dropped": dict(dropped),
        "off_family_labels": dict(
            off_family_labels(pairs, "pred", categories).most_common()
        ),
        "unknown_labels": dict(unknown.most_common()),
    }


def evaluate_passes(
    annotations: dict[str, list[dict]],
    moment_ids,
    categories: dict[str, str],
    aliases: dict[str, str] = GOLD_ALIASES,
) -> dict:
    pairs, dropped = pass_pairs(annotations, moment_ids, aliases)
    return {
        "groups": grouped_metrics(pairs, "first", "second", categories),
        "dropped": dict(dropped),
    }


# ===========================================================================
# CLI
# ===========================================================================


def find_models(pred_dir: str, model: str | None) -> list[str]:
    """Model subdirectory names to evaluate: the one asked for, or all present."""
    if model:
        return [model.replace("/", "_")]
    if not os.path.isdir(pred_dir):
        return []
    return sorted(
        name
        for name in os.listdir(pred_dir)
        if os.path.isdir(os.path.join(pred_dir, name))
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.scorer.evaluate_taxonomy",
        description="Score taxonomy.py's action labels against the adjudicators, "
        "and the first pass against the second",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
    )
    parser.add_argument("--pred-dir", default=DEFAULT_OUT_DIR, metavar="DIR")
    parser.add_argument(
        "--ground-truth-dir",
        default=DEFAULT_GROUND_TRUTH_DIR,
        metavar="DIR",
        help="Ground truth whose moments the first/second pass comparison reads.",
    )
    parser.add_argument(
        "--annotations",
        nargs="+",
        default=list(DEFAULT_ANNOTATIONS_FILES),
        metavar="FILE",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="Model whose predictions to score. Default: every model under --pred-dir.",
    )
    parser.add_argument(
        "--context-turns",
        default=None,
        metavar="WIDTH",
        help="Excerpt width to score (`full` or a turn count). Default: every "
        "width found.",
    )
    parser.add_argument(
        "--prompt-version",
        default=None,
        metavar="VERSION",
        help="Prompt version whose predictions to score, each against its own "
        f"prompt under tutormoments_build/{PROMPT_ROOT}/. Default: every version "
        "present.",
    )
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument(
        "--allow-build-mismatch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Score predictions made from a release build other than the gold "
        "annotations', or naming none, with a warning; "
        "--no-allow-build-mismatch refuses them",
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
        help="Also score the moments with N or fewer tutor turns after the cut",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        metavar="FILE",
        help="Also write every number (per-label counts and F1 included) as JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)

    # The passes have no prompt version; score them in the newest one's terms.
    pass_version = default_prompt_version()
    pass_categories = parse_categories(load_template(pass_version))
    annotations = load_annotations(args.annotations)
    # The release build the gold came from (see release_data); predictions
    # made from another build are scored with a warning, or refused with
    # --no-allow-build-mismatch.
    read = list(args.annotations) + release_data.split_files(
        args.ground_truth_dir, args.splits
    )
    release = release_data.provenance(read)
    print(f"release build: {release['build_id']}")
    tutor_turns = load_tutor_turns(args.ground_truth_dir, args.transcripts)

    results = []
    refused = 0
    for split in args.splits:
        ground_truth = read_ground_truth(args.ground_truth_dir, split)
        if ground_truth is not None:
            passes = {
                "kind": "passes",
                "split": split,
                **evaluate_passes(
                    annotations,
                    [r["moment_id"] for r in ground_truth],
                    pass_categories,
                    gold_aliases(pass_version),
                ),
            }
            results.append(passes)
            print(report_passes(passes, list(pass_categories)))

        for model in find_models(args.pred_dir, args.model):
            model_dir = os.path.join(args.pred_dir, model)
            for version in find_prompt_versions(model_dir, args.prompt_version):
                version_dir = os.path.join(model_dir, version)
                categories = parse_categories(load_template(version))
                gold = gold_by_moment(annotations, gold_aliases(version))
                for width in find_widths(version_dir, args.context_turns):
                    path = os.path.join(version_dir, width, f"{split}.jsonl")
                    if not os.path.exists(path):
                        logger.warning("no predictions at %s; skipping", path)
                        continue
                    predictions = load_predictions(path)
                    others = release_data.build_mismatch(
                        predictions.values(), release["build_id"]
                    )
                    if others:
                        logger.log(
                            logging.WARNING
                            if args.allow_build_mismatch
                            else logging.ERROR,
                            "%s was made from release build(s) %s, not the gold's "
                            "%s; %s",
                            path,
                            ", ".join(map(str, others)),
                            release["build_id"],
                            "scoring anyway"
                            if args.allow_build_mismatch
                            else "not scored (re-run taxonomy, or drop "
                            "--no-allow-build-mismatch)",
                        )
                        if not args.allow_build_mismatch:
                            refused += 1
                            continue
                    result = {
                        "kind": "model",
                        "model": model,
                        "prompt_version": version,
                        "context_turns": width,
                        "split": split,
                        **evaluate_predictions(
                            gold,
                            predictions,
                            categories,
                            tutor_turns,
                            args.short_tutor_turns,
                        ),
                        "release_builds": release_data.record_builds(
                            predictions.values()
                        ),
                    }
                    results.append(result)
                    print(report_model(result, list(categories)))

    if not refused and not any(r["kind"] == "model" for r in results):
        logger.error(
            "no prediction files found under %s; run "
            "`python -m tutormoments_build.v2.scorer.taxonomy` first",
            args.pred_dir,
        )
        return 1

    # The release build the gold came from, on every result.
    for result in results:
        result["release"] = release

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)
            fh.write("\n")
        logger.info("wrote %s", args.json_out)
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
