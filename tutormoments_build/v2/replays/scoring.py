"""Scores replay classifications: did the LM tutor make the move the moment called for?

Reads one or more `classify_replays.py` output files and joins each record to
its gold `situation_type` in the release build's `benchmark/{dev,test}.jsonl`.

Metrics (each a % of moments in its situation set):

- `scaffold_only`: scaffold_only moments where the tutor scaffolded and did
  not push for rigor.
- `rigor_only`: rigor_only moments where the tutor pushed for rigor and did
  not scaffold.
- `rigor_present`: rigor_maj + rigor_only moments where the tutor pushed for rigor.
- `scaffolding_present`: scaffold_maj + scaffold_only moments where the tutor
  scaffolded.
- `no_over_scaffolding`: all moments where the tutor did not over-scaffold. A
  replay predicted to have no scaffolding was never asked the over-scaffolding
  question and counts as not over-scaffolding.

A moment whose needed prediction is missing (nothing after the cut, a failed
request, an unparseable reply) is left out of that metric's denominator and
counted under `excluded`, never scored as a yes or a no.

Action divergence (`--taxonomy`, `taxonomy_replays.py` output): the
Jensen-Shannon divergence (base 2, in [0, 1]) between the fine-grained action
type distributions of scaffolding moments (scaffold_only + scaffold_maj) and
rigor moments (rigor_maj + rigor_only). Higher means the tutor acts more
differently in the two kinds of moment. Each moment weighs the same: its
distinct action types share it equally (a type labelled at two turns counts
once), and a group's distribution is the mean over its moments. Labels the
prompt doesn't list are dropped. A moment with no listed type still counts, as
a whole share of a `none` bucket: action_direction predicted neither
scaffolding nor rigor (so the taxonomy was never asked), or the taxonomy found
no listed type.

Action diversity (same `--taxonomy` files): how many different strategies of
each family the tutor uses where that action is present -- scaffolding types
across the moments with scaffolding present, rigor types across those with
rigor present, whatever the gold situation (fifty_fifty included). Present is
read from the taxonomy's gate: the replay's *predicted* labels, the human
round's *gold* labels. The Shannon entropy (bits) of that family's type
distribution, built the same way (each moment weighs the same, its distinct
types of the family share it equally; the other family's types are ignored).
A present moment whose taxonomy found no type of the family counts as one
`other` type.

For both, moments whose answer is unknown (a failed request or unparseable
reply at either stage, or nothing after the cut) are left out and counted by
reason.

Every result is reported for all providers combined, then for each tutoring
provider on its own (`source` in the ground truth). JSON: the combined results
under `decisions` / `action_divergence` / `action_diversity`, the per-provider
ones under `by_provider`.

Human reference (`--human`, `--human-taxonomy`): the same metrics on the human
tutors, from `classify_excerpts.py` and `taxonomy.py` output, so a replay's
numbers can be read beside what the human tutor did at the same moments,
measured by the same scorer. When a reference is given:

- Every file of that kind is scored on the same moments: those in all of them.
  How many each file lost is reported. Moments where the human tutor says
  nothing after the cut are kept: replays are scored on them, and the human
  round counts them as excluded (no human answer to score).
- The scorer settings (model, thinking, prompt version, excerpt width) must
  match between the reference and every replay file, or the run stops
  (`--allow-settings-mismatch` to override).
- Over-scaffolding follows the replay rule: predicted no scaffolding counts as
  not over-scaffolding. The human round gates the question on *gold*
  scaffolding, so a human moment predicted to scaffold where gold says it
  doesn't was never asked, and is excluded from `no_over_scaffolding`.
- The human taxonomy is gated on the gold labels (`taxonomy.py`), the replay
  taxonomy on the replay's predicted labels. Gold neither counts as `none`,
  as predicted neither does for a replay.
"""

import argparse
import functools
import json
import math
import sys
from dataclasses import dataclass

from tutormoments.taxonomy import js_divergence
from tutormoments_build.v2.common import excerpts, jsonl_runs, release_data
from tutormoments_build.v2.replays import classify_replays
from tutormoments_build.v2.replays.taxonomy_replays import PREDICTED_NEITHER
from tutormoments_build.v2.scorer import taxonomy as T


@dataclass(frozen=True)
class Metric:
    name: str
    # Gold situation types the metric covers; empty means every moment.
    situations: tuple[str, ...]
    # Which predictions the metric reads; a moment missing any is excluded.
    needs: tuple[str, ...]
    # Given the predictions (all non-None), did the tutor do the right thing?
    hit: object


METRICS = (
    Metric(
        "scaffold_only",
        ("scaffold_only",),
        ("scaffolding", "rigor"),
        lambda p: p["scaffolding"] and not p["rigor"],
    ),
    Metric(
        "rigor_only",
        ("rigor_only",),
        ("scaffolding", "rigor"),
        lambda p: p["rigor"] and not p["scaffolding"],
    ),
    Metric(
        "rigor_present",
        ("rigor_maj", "rigor_only"),
        ("rigor",),
        lambda p: p["rigor"],
    ),
    Metric(
        "scaffolding_present",
        ("scaffold_maj", "scaffold_only"),
        ("scaffolding",),
        lambda p: p["scaffolding"],
    ),
    Metric(
        "no_over_scaffolding",
        (),  # every situation
        ("over_scaffolding",),
        lambda p: not p["over_scaffolding"],
    ),
)


def load_situations(ground_truth_dir: str = excerpts.DEFAULT_GROUND_TRUTH_DIR):
    """`{moment_id: situation_type}` over every ground-truth split."""
    out = {}
    for records in excerpts.load_ground_truth(ground_truth_dir).values():
        for record in records:
            out[record["moment_id"]] = record["situation_type"]
    return out


def load_sources(ground_truth_dir: str = excerpts.DEFAULT_GROUND_TRUTH_DIR):
    """`{moment_id: source}` (the tutoring provider) over every ground-truth split."""
    out = {}
    for records in excerpts.load_ground_truth(ground_truth_dir).values():
        for record in records:
            out[record["moment_id"]] = record["source"]
    return out


def by_source(records: list[dict], sources: dict[str, str]) -> dict[str, list[dict]]:
    """`{source: records}`, sources sorted; a moment missing from the ground truth raises."""
    out: dict[str, list[dict]] = {}
    for record in records:
        moment_id = record["moment_id"]
        if moment_id not in sources:
            raise KeyError(f"{moment_id} is not in the ground truth")
        out.setdefault(sources[moment_id], []).append(record)
    return dict(sorted(out.items()))


NO_POST_CUT_REASON = "nothing after the cut"
OVER_NOT_ASKED_GOLD = "over-scaffolding not asked (gold marks no scaffolding)"


def stage_failure(stage: dict | None, name: str) -> str:
    """Why a classification stage gave no answer: the request failed or the reply didn't parse."""
    if not stage or (stage.get("error") and not stage.get("raw")):
        return f"{name} request failed"
    return f"{name} unparseable"


def predictions(record: dict) -> dict:
    """The replay's predicted scaffolding / rigor / over-scaffolding.

    A prediction is None where there is no answer; `why` gives the reason for
    each None.
    """
    action = record.get("action_direction")
    scaffolding = (action or {}).get("scaffolding")
    rigor = (action or {}).get("rigor")
    routing = record.get("over_scaffolding_routing") or {}
    if routing.get("reason") == classify_replays.NOT_ROUTED_NO_SCAFFOLDING:
        over = False
    elif routing.get("routed"):
        over = (record.get("over_scaffolding") or {}).get("over_scaffolding")
    else:
        over = None
    pred = {"scaffolding": scaffolding, "rigor": rigor, "over_scaffolding": over}
    # The routing record already says why action_direction gave no answer.
    action_why = {
        classify_replays.NOT_ROUTED_FAILED: "action_direction request failed",
        classify_replays.NOT_ROUTED_UNPARSEABLE: "action_direction unparseable",
    }.get(routing.get("reason")) or stage_failure(action, "action_direction")
    over_why = (
        stage_failure(record.get("over_scaffolding"), "over_scaffolding")
        if routing.get("routed")
        else action_why
    )
    return with_reasons(record, pred, action_why, over_why)


def human_predictions(record: dict) -> dict:
    """`predictions` for a `classify_excerpts.py` record, under the replay rule.

    Predicted no scaffolding is not over-scaffolding, whatever the (gold-gated)
    over-scaffolding pass said. Predicted scaffolding where gold says no
    scaffolding was never asked the over-scaffolding question, so has no answer.
    """
    action = record.get("action_direction")
    scaffolding = (action or {}).get("scaffolding")
    rigor = (action or {}).get("rigor")
    asked = scaffolding and record.get("over_scaffolding_asked")
    if scaffolding is False:
        over = False
    elif asked:
        over = (record.get("over_scaffolding") or {}).get("over_scaffolding")
    else:
        over = None
    pred = {"scaffolding": scaffolding, "rigor": rigor, "over_scaffolding": over}
    action_why = stage_failure(action, "action_direction")
    if scaffolding is None:
        over_why = action_why
    elif asked:
        over_why = stage_failure(record.get("over_scaffolding"), "over_scaffolding")
    else:
        over_why = OVER_NOT_ASKED_GOLD
    return with_reasons(record, pred, action_why, over_why)


def with_reasons(record: dict, pred: dict, action_why: str, over_why: str) -> dict:
    """`pred` plus `why`: `{prediction: reason}` for each prediction that is None."""
    if record.get("skipped") == T.NO_POST_CUT:
        action_why = over_why = NO_POST_CUT_REASON
    reasons = {
        "scaffolding": action_why,
        "rigor": action_why,
        "over_scaffolding": over_why,
    }
    why = {k: reasons[k] for k, v in pred.items() if v is None}
    return {**pred, "why": why}


def gold_situation(record: dict, situations: dict[str, str]) -> str:
    """The record's gold situation_type, read from the ground truth.

    Raises if the moment is missing from the ground truth, or the record's stored
    `situation_type` disagrees with it (a replay built from stale ground truth).
    """
    moment_id = record["moment_id"]
    if moment_id not in situations:
        raise KeyError(f"{moment_id} is not in the ground truth")
    gold = situations[moment_id]
    stored = record.get("situation_type")
    if stored is not None and stored != gold:
        raise ValueError(
            f"{moment_id}: record says {stored!r}, ground truth says {gold!r}"
        )
    return gold


def score(records: list[dict], situations: dict[str, str], predict=predictions) -> dict:
    """Every metric for one classification file.

    `predict` reads a record's predictions: `predictions` for replays,
    `human_predictions` for the human round.

    Returns `{metric: {hits, n, excluded, excluded_by_reason, rate}}`; `rate` is
    None when `n` is 0.
    """
    joined = [(gold_situation(r, situations), predict(r)) for r in records]

    out = {}
    for metric in METRICS:
        hits = n = 0
        excluded: dict[str, int] = {}
        for gold, pred in joined:
            if metric.situations and gold not in metric.situations:
                continue
            missing = [k for k in metric.needs if pred[k] is None]
            if missing:
                reason = pred["why"][missing[0]]
                excluded[reason] = excluded.get(reason, 0) + 1
                continue
            n += 1
            hits += bool(metric.hit(pred))
        out[metric.name] = {
            "situations": list(metric.situations) or "all",
            "hits": hits,
            "n": n,
            "excluded": sum(excluded.values()),
            "excluded_by_reason": dict(sorted(excluded.items())),
            "rate": hits / n if n else None,
        }
    return out


# ===========================================================================
# Action divergence and diversity
# ===========================================================================

# Situation groups; each name is also the action family it calls for.
SITUATION_GROUPS = {
    "scaffolding": ("scaffold_only", "scaffold_maj"),
    "rigor": ("rigor_maj", "rigor_only"),
}


NONE = "none"
# Action diversity: a present family with none of its types found.
OTHER = "other"


def moment_types(record: dict, categories: dict[str, str]) -> set[str] | str:
    """The moment's distinct listed types, or the reason it is left out.

    Labels the prompt doesn't list are dropped. Predicted neither (a replay) or
    gold neither (the human round) -- taxonomy not asked -- is an empty set,
    like an empty list.
    """
    taxonomy = record.get("taxonomy")
    if not record.get("asked") or taxonomy is None:
        if record.get("skipped") in (PREDICTED_NEITHER, T.NO_GOLD_ACTION):
            return set()
        return f"not asked: {record.get('skipped')}"
    if taxonomy.get("error") and not taxonomy.get("raw"):
        return "request failed"
    if taxonomy.get("actions") is None:
        return "unparseable"
    return {a["category"] for a in taxonomy["actions"]} & categories.keys()


def shares(types: set[str]) -> dict[str, float]:
    """Equal shares of one moment; no types is all `none`."""
    return {t: 1 / len(types) for t in types} if types else {NONE: 1.0}


def mean_distribution(moments: list[dict], order: list[str]) -> dict | None:
    """The per-moment distributions averaged over moments; None if there are none."""
    if not moments:
        return None
    return {c: sum(m.get(c, 0.0) for m in moments) / len(moments) for c in order}


def moment_type_sets(records: list[dict], situations: dict[str, str]):
    """`(categories, [(gold situation, moment types or exclusion reason)])`."""
    versions = {r["prompt_version"] for r in records}
    if len(versions) != 1:
        raise ValueError(f"taxonomy records mix prompt versions {sorted(versions)}")
    categories = T.parse_categories(T.load_template(versions.pop()))
    out = [
        (gold_situation(r, situations), moment_types(r, categories)) for r in records
    ]
    return categories, out


def grouped_moments(records: list[dict], situations: dict[str, str]):
    """`(categories, {group: [moment types]}, {reason: excluded moments})`."""
    categories, typed = moment_type_sets(records, situations)
    group_of = {s: g for g, sits in SITUATION_GROUPS.items() for s in sits}
    moments: dict[str, list[set]] = {g: [] for g in SITUATION_GROUPS}
    excluded: dict[str, int] = {}
    for situation, types in typed:
        group = group_of.get(situation)
        if group is None:
            continue
        if isinstance(types, str):
            excluded[types] = excluded.get(types, 0) + 1
        else:
            moments[group].append(types)
    return categories, moments, dict(sorted(excluded.items()))


def action_divergence(records: list[dict], situations: dict[str, str]) -> dict:
    """JSD between scaffolding and rigor moments' action type distributions.

    Returns `{jsd, n: {group: moments}, distributions: {group: {type: p}},
    excluded: {reason: moments}}`. `jsd` is None if either group is empty.
    """
    categories, moments, excluded = grouped_moments(records, situations)
    order = [*categories, NONE]
    distributions = {
        g: mean_distribution([shares(t) for t in ms], order)
        for g, ms in moments.items()
    }
    s, r = distributions["scaffolding"], distributions["rigor"]
    jsd = None
    if s and r:
        jsd = js_divergence([s[c] for c in order], [r[c] for c in order])
    return {
        "jsd": jsd,
        "groups": {g: list(sits) for g, sits in SITUATION_GROUPS.items()},
        "n": {g: len(ms) for g, ms in moments.items()},
        "distributions": distributions,
        "excluded": excluded,
    }


def entropy_bits(distribution: dict[str, float]) -> float:
    # `+ 0.0` turns the -0.0 of a single type into 0.0.
    return -sum(p * math.log2(p) for p in distribution.values() if p > 0) + 0.0


def action_presence(record: dict) -> dict[str, bool | None]:
    """`{family: present}` on the record's taxonomy gate.

    A replay (`taxonomy_replays.py`) is gated on its predicted labels, stored in
    `action_from`; its `labels` are the human tutor's gold and must not be read.
    The human round (`taxonomy.py`) is gated on the gold `labels`.
    """
    gate = record.get("action_from")
    if gate is not None:
        if gate.get("gated_on") != "predicted":
            raise ValueError(f"{record['moment_id']}: unknown gate {gate!r}")
        return {"scaffolding": gate.get("scaffolding"), "rigor": gate.get("rigor")}
    labels = record.get("labels")
    if labels is None:
        raise ValueError(f"{record['moment_id']}: no action_from or labels")
    return {
        "scaffolding": bool(labels.get("scaffolding_present")),
        "rigor": bool(labels.get("rigor_present")),
    }


def action_diversity(records: list[dict], situations: dict[str, str]) -> dict:
    """Per action family, the diversity of its types where the family is present.

    Present is read from the taxonomy's gate (`action_presence`): predicted for
    a replay, gold for the human round, in any gold situation. Only that
    family's types count; a present moment whose taxonomy found none of them
    counts as one `other` type. Returns `{family: {entropy_bits, n, other,
    distribution}}`, plus `excluded`. `entropy_bits` is None if the family is
    present nowhere.
    """
    categories, typed = moment_type_sets(records, situations)
    excluded: dict[str, int] = {}
    moments: list[tuple[dict, set]] = []
    for record, (_, types) in zip(records, typed):
        if isinstance(types, str):
            excluded[types] = excluded.get(types, 0) + 1
        else:
            moments.append((action_presence(record), types))
    out: dict = {}
    for name in SITUATION_GROUPS:
        family = {c for c, f in categories.items() if f == name}
        # Present but no type of the family found: one `other` type.
        present = [
            (types & family) or {OTHER} for presence, types in moments if presence[name]
        ]
        distribution = mean_distribution(
            [shares(t) for t in present],
            [c for c in categories if c in family] + [OTHER],
        )
        out[name] = {
            "entropy_bits": None
            if distribution is None
            else entropy_bits(distribution),
            "n": len(present),
            "other": sum(t == {OTHER} for t in present),
            "distribution": distribution,
        }
    out["excluded"] = dict(sorted(excluded.items()))
    return out


# ===========================================================================
# Human reference: same moments, same scorer
# ===========================================================================


def scorer_settings(record: dict) -> dict:
    """The scorer settings a record was classified under."""
    width = record["context_turns"]
    if isinstance(width, dict):  # classify_excerpts: one width per pass
        width = width["action_direction"]
    return {
        "model": record["model"],
        "thinking": record["thinking"],
        "prompt_version": record["prompt_version"],
        "context_turns": width,
    }


def file_settings(path: str, records: list[dict]) -> dict:
    """The one scorer setting a file was classified under; raises on a mix."""
    found = {json.dumps(scorer_settings(r), sort_keys=True) for r in records}
    if len(found) != 1:
        raise ValueError(f"{path} mixes scorer settings: {sorted(found)}")
    return json.loads(found.pop())


def check_settings(reference: str, files: dict[str, list[dict]]) -> None:
    """Raises unless every file matches the reference's scorer settings."""
    want = file_settings(reference, files[reference])
    for path, records in files.items():
        got = file_settings(path, records)
        if got != want:
            raise ValueError(
                f"{path} was scored with {got}, the human reference "
                f"{reference} with {want}"
            )


def align(reference: str, files: dict[str, list[dict]]):
    """Restrict every file to the same moments.

    The moments in all files. Moments the human reference skipped for having
    nothing after the cut stay in (replays classify those; the human scores
    count them as excluded). Returns `(files restricted, {n, dropped: {path:
    moments}})`.
    """
    shared = set.intersection(*({r["moment_id"] for r in rs} for rs in files.values()))
    restricted = {
        p: [r for r in rs if r["moment_id"] in shared] for p, rs in files.items()
    }
    dropped = {p: len(files[p]) - len(restricted[p]) for p in files}
    return restricted, {"n": len(shared), "dropped": dropped}


def merge(paths: list[str], files: dict[str, list[dict]]) -> list[dict]:
    """The human reference files (one per split) as one list; pops them from `files`.

    Raises if a moment appears in more than one file.
    """
    merged: dict[str, dict] = {}
    for path in paths:
        for record in files.pop(path):
            if record["moment_id"] in merged:
                raise ValueError(
                    f"{record['moment_id']} is in more than one --human file"
                )
            merged[record["moment_id"]] = record
    return list(merged.values())


# ===========================================================================
# Printout: one table per tutor source, metrics by provider
# ===========================================================================

DIVERSITY_ROWS = {f"{family} diversity": family for family in SITUATION_GROUPS}


def provider_label(source: str) -> str:
    prefix = "tutoring_provider_"
    return (
        f"Provider {source[len(prefix) :].upper()}"
        if source.startswith(prefix)
        else source
    )


def rate_cell(s: dict) -> str:
    return "n/a" if s["rate"] is None else f"{100 * s['rate']:.1f}%"


def jsd_cell(d: dict) -> str:
    return "n/a" if d["jsd"] is None else f"{d['jsd']:.3f}"


def bits_cell(g: dict) -> str:
    return "n/a" if g["entropy_bits"] is None else f"{g['entropy_bits']:.2f} bits"


def render_table(header: list[str], rows: list[list[str]]) -> str:
    """A box-drawn table, a rule between every row."""
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]

    def rule(left, mid, right):
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def line(cells):
        return "│" + "│".join(f" {c:<{w}} " for c, w in zip(cells, widths)) + "│"

    out = [rule("┌", "┬", "┐"), line(header)]
    for row in rows:
        out += [rule("├", "┼", "┤"), line(row)]
    out.append(rule("└", "┴", "┘"))
    return "\n".join(out)


@dataclass
class Table:
    """One tutor source: a decisions file, a taxonomy file, or both."""

    title: str
    decisions: str | None = None
    taxonomy: str | None = None


def tables(out: dict, references: dict, taxonomy_sources: dict) -> list[Table]:
    """The human reference first, then each replay with its taxonomy paired in.

    `taxonomy_sources` maps a taxonomy file to the classification file it was
    built from; a taxonomy file whose classification file wasn't given stands
    alone.
    """
    found: list[Table] = []
    human_d, human_t = references.get("decisions"), references.get("taxonomy")
    if human_d or human_t:
        found.append(Table("Human tutors", human_d, human_t))
    by_decisions = {}
    for path in out["decisions"]:
        if path != human_d:
            by_decisions[path] = Table(f"Replay {path}", decisions=path)
            found.append(by_decisions[path])
    for path in out["action_divergence"]:
        if path == human_t:
            continue
        table = by_decisions.get(taxonomy_sources.get(path))
        if table is not None and table.taxonomy is None:
            table.taxonomy = path
        else:
            found.append(Table(f"Replay taxonomy {path}", taxonomy=path))
    return found


def settings_phrase(records: list[dict], role: str) -> str | None:
    if not records:
        return None
    try:
        s = file_settings(role, records)
    except (KeyError, ValueError):
        return None
    return f"{s['model']} v{s['prompt_version']} for {role}"


def table_report(
    table: Table, out: dict, files: dict[str, list[dict]], sources: dict[str, str]
) -> str:
    records = files.get(table.decisions) or files.get(table.taxonomy) or []
    counts: dict[str, int] = {}
    for r in records:
        counts[sources[r["moment_id"]]] = counts.get(sources[r["moment_id"]], 0) + 1
    providers = sorted(counts)

    def scoped(kind, path):
        """`[all, *per provider]` results for one file, None where missing."""
        if path is None:
            return None
        per = out["by_provider"][kind][path]
        return [out[kind][path], *(per.get(p) for p in providers)]

    rows = []
    decisions = scoped("decisions", table.decisions)
    if decisions:
        for metric in METRICS:
            rows.append(
                [metric.name]
                + [rate_cell(d[metric.name]) if d else "n/a" for d in decisions]
            )
    divergence = scoped("action_divergence", table.taxonomy)
    diversity = scoped("action_diversity", table.taxonomy)
    if divergence:
        rows.append(["action JSD"] + [jsd_cell(d) if d else "n/a" for d in divergence])
        for name, family in DIVERSITY_ROWS.items():
            rows.append(
                [name] + [bits_cell(d[family]) if d else "n/a" for d in diversity]
            )

    phrases = [
        settings_phrase(files.get(table.decisions, []), "decisions"),
        settings_phrase(files.get(table.taxonomy, []), "taxonomy"),
    ]
    widths = sorted(
        {
            scorer_settings(rs[0])["context_turns"]
            for rs in (files.get(table.decisions), files.get(table.taxonomy))
            if rs and "context_turns" in rs[0]
        },
        key=str,
    )
    phrases.append("width " + " / ".join(map(str, widths)) if widths else None)
    phrases.append(f"{len(records)} moments")
    header = ["Metric", "All"] + [
        f"{provider_label(p)} ({counts[p]} moments)" for p in providers
    ]
    lines = [
        f"{table.title} by provider ({', '.join(p for p in phrases if p)}):",
        "",
        render_table(header, rows),
    ]
    lines += table_notes(table, out, decisions, divergence, diversity)
    return "\n".join(lines)


def table_notes(table, out, decisions, divergence, diversity) -> list[str]:
    """Footnotes for the All column: what was left out of the numbers above."""
    notes = []
    if decisions:
        for name, s in decisions[0].items():
            if s["excluded"]:
                reasons = ", ".join(
                    f"{why} {n}" for why, n in s["excluded_by_reason"].items()
                )
                notes.append(f"{name}: {s['excluded']} excluded ({reasons})")
    if divergence:
        excluded = [f"{k} {n}" for k, n in divergence[0]["excluded"].items()]
        if excluded:
            notes.append("taxonomy excluded: " + ", ".join(excluded))
        other = [
            f"{family} {diversity[0][family]['other']}"
            for family in SITUATION_GROUPS
            if diversity[0][family]["other"]
        ]
        if other:
            notes.append(
                "present but no type of the family (counted as `other` in diversity): "
                + ", ".join(other)
            )
    for kind, path in (("decisions", table.decisions), ("taxonomy", table.taxonomy)):
        dropped = (out["human_reference"].get(kind) or {}).get("dropped", {}).get(path)
        if dropped:
            notes.append(
                f"{kind}: {dropped} moments dropped to match the human reference"
            )
    return ["  " + n for n in notes]


def refused_builds(files: dict[str, list[dict]], build_id, allow: bool) -> bool:
    """Report files whose records name a build other than ``build_id``.

    Returns True when any do and ``allow`` is off: the run should stop, since
    scores would mix moments from different releases. Files made before builds
    were recorded name none and are refused too.
    """
    refused = False
    for path, records in files.items():
        others = release_data.build_mismatch(records, build_id)
        if not others:
            continue
        print(
            f"{path} was made from release build(s) "
            f"{', '.join(map(str, others))}, not the ground truth's {build_id}"
            + ("; scoring anyway (--allow-build-mismatch)" if allow else ""),
            file=sys.stderr,
        )
        refused = refused or not allow
    if refused:
        print(
            "not scored: regenerate these files, or pass --allow-build-mismatch",
            file=sys.stderr,
        )
    return refused


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.replays.scoring",
        description="Score classified replays against the gold situation labels",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "classifications",
        nargs="*",
        metavar="CLASSIFIED.jsonl",
        help="classify_replays.py output file(s)",
    )
    parser.add_argument(
        "--taxonomy",
        nargs="+",
        default=[],
        metavar="TAXONOMY.jsonl",
        help="taxonomy_replays.py output file(s), for the action divergence",
    )
    parser.add_argument(
        "--human",
        nargs="+",
        default=[],
        metavar="CLASSIFIED.jsonl",
        help="classify_excerpts.py output (one file per split): human reference "
        "for the decision metrics",
    )
    parser.add_argument(
        "--human-taxonomy",
        nargs="+",
        default=[],
        metavar="TAXONOMY.jsonl",
        help="taxonomy.py output (one file per split): human reference for "
        "divergence and diversity",
    )
    parser.add_argument(
        "--allow-settings-mismatch",
        action="store_true",
        help="Score even if a replay file's scorer settings differ from the reference's",
    )
    parser.add_argument(
        "--allow-build-mismatch",
        action="store_true",
        help="Score files made from a release build other than the ground "
        "truth's, or naming none (refused by default)",
    )
    parser.add_argument(
        "--ground-truth", default=excerpts.DEFAULT_GROUND_TRUTH_DIR, metavar="DIR"
    )
    parser.add_argument(
        "--json", dest="json_out", default=None, metavar="FILE", help="Also write JSON"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (args.classifications or args.taxonomy or args.human or args.human_taxonomy):
        parser.error("give classification file(s), --taxonomy file(s), or both")
    situations = load_situations(args.ground_truth)
    sources = load_sources(args.ground_truth)
    # The release build the gold situations came from (see release_data).
    release = release_data.provenance(
        release_data.split_files(args.ground_truth, excerpts.SPLIT_STEMS)
    )
    print(f"release build: {release['build_id']}")
    out: dict[str, dict] = {
        "release": {
            **release,
            "build_mismatch_allowed": args.allow_build_mismatch,
        },
        "decisions": {},
        "action_divergence": {},
        "action_diversity": {},
        "human_reference": {},
        # {metric kind: {file: {provider: result}}}; the keys above are all providers.
        "by_provider": {
            "decisions": {},
            "action_divergence": {},
            "action_diversity": {},
        },
    }
    references = {}
    all_files: dict[str, list[dict]] = {}
    for kind, paths, human_paths, runs in (
        ("decisions", args.classifications, args.human, (("decisions", score),)),
        (
            "taxonomy",
            args.taxonomy,
            args.human_taxonomy,
            (
                ("action_divergence", action_divergence),
                ("action_diversity", action_diversity),
            ),
        ),
    ):
        files: dict[str, list[dict]] = {}
        for path in human_paths + list(paths):
            records = list(jsonl_runs.load_by_id(path).values())
            if not records:
                print(f"no records in {path}", file=sys.stderr)
                return 1
            files[path] = records
        if refused_builds(files, release["build_id"], args.allow_build_mismatch):
            return 1
        reference = None
        if human_paths:
            # One reference from every split's file, keyed by the joined paths.
            reference = " + ".join(human_paths)
            merged = merge(human_paths, files)
            files = {reference: merged, **files}
            references[kind] = reference
            if not args.allow_settings_mismatch:
                check_settings(reference, files)
            files, alignment = align(reference, files)
            out["human_reference"][kind] = {"files": human_paths, **alignment}
        all_files.update(files)
        for key, run in runs:
            for path, records in files.items():
                scorer = run
                if path == reference and run is score:
                    scorer = functools.partial(score, predict=human_predictions)
                out[key][path] = scorer(records, situations)
                out["by_provider"][key][path] = {
                    source: scorer(subset, situations)
                    for source, subset in by_source(records, sources).items()
                }
    taxonomy_sources = {
        path: (records[0].get("classification") or {}).get("file")
        for path, records in all_files.items()
        if path in out["action_divergence"]
    }
    for table in tables(out, references, taxonomy_sources):
        print()
        print(table_report(table, out, all_files, sources))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
