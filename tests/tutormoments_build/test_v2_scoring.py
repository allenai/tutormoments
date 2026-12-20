import json
import math

import pytest

from tutormoments_build.v2.replays import classify_replays as R
from tutormoments_build.v2.replays import scoring
from tutormoments_build.v2.replays.taxonomy_replays import PREDICTED_NEITHER
from tutormoments_build.v2.scorer import taxonomy as T


def record(moment_id, scaffolding, rigor, over=None, *, situation=None, failed=False):
    """A classify_replays record with just the fields scoring reads."""
    if failed:
        action, routing = (
            {"scaffolding": None, "rigor": None},
            {"routed": False, "reason": R.NOT_ROUTED_FAILED},
        )
    elif scaffolding:
        action, routing = (
            {"scaffolding": True, "rigor": rigor},
            {"routed": True, "reason": None},
        )
    else:
        action, routing = (
            {"scaffolding": False, "rigor": rigor},
            {"routed": False, "reason": R.NOT_ROUTED_NO_SCAFFOLDING},
        )
    return {
        "moment_id": moment_id,
        "situation_type": situation,
        "action_direction": action,
        "over_scaffolding_routing": routing,
        "over_scaffolding": {"over_scaffolding": over} if routing["routed"] else None,
    }


SITUATIONS = {
    "so1": "scaffold_only",
    "so2": "scaffold_only",
    "sm1": "scaffold_maj",
    "ff1": "fifty_fifty",
    "rm1": "rigor_maj",
    "ro1": "rigor_only",
    "ro2": "rigor_only",
}


def test_metrics_on_known_records():
    records = [
        record("so1", True, False, over=False),  # pure scaffold
        record("so2", True, True, over=True),  # both, over-scaffolded
        record("sm1", False, True),  # missed scaffolding
        record("ff1", True, False, over=True),
        record("rm1", False, True),
        record("ro1", False, True),  # pure rigor
        record("ro2", True, True, over=False),  # rigor but also scaffolds
    ]
    s = scoring.score(records, SITUATIONS)
    assert (s["scaffold_only"]["hits"], s["scaffold_only"]["n"]) == (1, 2)
    assert (s["rigor_only"]["hits"], s["rigor_only"]["n"]) == (1, 2)
    assert (s["rigor_present"]["hits"], s["rigor_present"]["n"]) == (3, 3)
    assert (s["scaffolding_present"]["hits"], s["scaffolding_present"]["n"]) == (2, 3)
    # No-scaffolding replays count as not over-scaffolding.
    assert (s["no_over_scaffolding"]["hits"], s["no_over_scaffolding"]["n"]) == (5, 7)
    assert s["rigor_present"]["rate"] == 1.0


def test_unknown_predictions_are_excluded_not_scored():
    records = [
        record("so1", None, None, failed=True),
        record("so2", True, False, over=None),  # routed, over-scaffolding unparsed
    ]
    s = scoring.score(records, SITUATIONS)
    assert s["scaffold_only"] == {
        "situations": ["scaffold_only"],
        "hits": 1,
        "n": 1,
        "excluded": 1,
        "excluded_by_reason": {"action_direction request failed": 1},
        "rate": 1.0,
    }
    assert s["no_over_scaffolding"]["n"] == 0
    assert s["no_over_scaffolding"]["excluded_by_reason"] == {
        "action_direction request failed": 1,
        "over_scaffolding unparseable": 1,
    }
    assert s["no_over_scaffolding"]["rate"] is None


def test_human_over_scaffolding_not_asked_says_why():
    # Predicted scaffolding where gold says none: the human round never asked.
    records = [human("so1", True, False, asked=False)]
    s = scoring.score(records, SITUATIONS, predict=scoring.human_predictions)
    assert s["no_over_scaffolding"]["excluded_by_reason"] == {
        scoring.OVER_NOT_ASKED_GOLD: 1
    }


def test_gold_comes_from_ground_truth_and_must_agree():
    with pytest.raises(KeyError):
        scoring.score([record("missing", True, False)], SITUATIONS)
    with pytest.raises(ValueError):
        scoring.score([record("so1", True, False, situation="rigor_only")], SITUATIONS)


def test_main_reads_ground_truth_splits(tmp_path, capsys):
    gt = tmp_path / "gt"
    gt.mkdir()
    (gt / "dev.jsonl").write_text(
        json.dumps({"moment_id": "a", "situation_type": "rigor_only", "source": "p"})
        + "\n"
    )
    (gt / "test.jsonl").write_text(
        json.dumps({"moment_id": "b", "situation_type": "scaffold_only", "source": "p"})
        + "\n"
    )
    classified = tmp_path / "c.jsonl"
    classified.write_text(
        "\n".join(
            json.dumps(r)
            for r in (record("a", False, True), record("b", True, False, over=False))
        )
    )
    out = tmp_path / "scores.json"
    assert (
        scoring.main([str(classified), "--ground-truth", str(gt), "--json", str(out)])
        == 0
    )
    scores = json.loads(out.read_text())["decisions"][str(classified)]
    assert scores["rigor_only"]["rate"] == 1.0
    assert scores["scaffold_only"]["rate"] == 1.0
    printed = capsys.readouterr().out
    assert "by provider" in printed and "│ rigor_only" in printed


# ---------------------------------------------------------------------------
# Action divergence
# ---------------------------------------------------------------------------

DIV_SITUATIONS = {
    "s1": "scaffold_only",
    "s2": "scaffold_maj",
    "s3": "scaffold_only",
    "r1": "rigor_only",
    "r2": "rigor_maj",
    "r3": "rigor_only",
    "f1": "fifty_fifty",
}


def tax(
    moment_id,
    categories=(),
    *,
    skipped=None,
    actions=True,
    failed=False,
    predicted=None,
    gold=None,
):
    """A taxonomy record. `predicted` / `gold`: (scaffolding, rigor) on the
    replay's predicted gate or the human round's gold one."""
    taxonomy = None
    if skipped is None:
        taxonomy = {
            "actions": [{"category": c} for c in categories] if actions else None,
            "error": "overloaded" if failed else None,
            "raw": "" if failed else "x",
        }
    return {
        "moment_id": moment_id,
        "prompt_version": "2",
        "asked": skipped is None,
        "skipped": skipped,
        "taxonomy": taxonomy,
        **(
            {}
            if predicted is None
            else {
                "action_from": {
                    "gated_on": "predicted",
                    "scaffolding": predicted[0],
                    "rigor": predicted[1],
                }
            }
        ),
        **(
            {}
            if gold is None
            else {"labels": {"scaffolding_present": gold[0], "rigor_present": gold[1]}}
        ),
    }


def test_each_moment_weighs_the_same_and_types_count_once():
    records = [
        tax("s1", ["hint", "hint", "co_solve"]),  # hint twice still counts once
        tax("s2", ["co_solve"]),
        tax("r1", ["justify_explain", "made_up"]),  # made_up is dropped
        tax("r2", ["justify_explain"]),
        tax("f1", ["define_term"]),  # fifty_fifty is in neither group
    ]
    d = scoring.action_divergence(records, DIV_SITUATIONS)
    s, r = d["distributions"]["scaffolding"], d["distributions"]["rigor"]
    # s1 = 1/2 hint + 1/2 co_solve, s2 = co_solve; mean over moments.
    assert s["hint"] == pytest.approx(1 / 4)
    assert s["co_solve"] == pytest.approx(3 / 4)
    assert r["justify_explain"] == pytest.approx(1)
    assert sum(s.values()) == pytest.approx(1) and s["define_term"] == 0
    assert d["n"] == {"scaffolding": 2, "rigor": 2}
    assert 0 < d["jsd"] < 1


def test_moments_without_listed_types_count_as_none():
    records = [
        tax("s1", ["hint"]),
        tax("s2", skipped=PREDICTED_NEITHER),
        tax("r1", []),
        tax("r2", ["justify_explain"]),
        tax("r3", ["made_up"]),  # only unlisted labels
    ]
    d = scoring.action_divergence(records, DIV_SITUATIONS)
    assert d["n"] == {"scaffolding": 2, "rigor": 3}
    assert d["distributions"]["scaffolding"][scoring.NONE] == pytest.approx(1 / 2)
    assert d["distributions"]["rigor"][scoring.NONE] == pytest.approx(2 / 3)
    assert d["excluded"] == {}


def test_unknown_answers_are_excluded():
    records = [
        tax("s1", ["hint"]),
        tax("s2", skipped="action_direction unparseable"),
        tax("s3", actions=False),
        tax("r1", failed=True),
        tax("r2", ["justify_explain"]),
    ]
    d = scoring.action_divergence(records, DIV_SITUATIONS)
    assert d["n"] == {"scaffolding": 1, "rigor": 1}
    assert d["excluded"] == {
        "not asked: action_direction unparseable": 1,
        "request failed": 1,
        "unparseable": 1,
    }


def test_divergence_bounds():
    same = [tax("s1", ["hint"]), tax("r1", ["hint"])]
    assert scoring.action_divergence(same, DIV_SITUATIONS)["jsd"] == pytest.approx(0)
    disjoint = [tax("s1", ["hint"]), tax("r1", skipped=PREDICTED_NEITHER)]
    jsd = scoring.action_divergence(disjoint, DIV_SITUATIONS)["jsd"]
    assert jsd == pytest.approx(1)
    empty_side = [tax("s1", ["hint"]), tax("r1", failed=True)]
    assert scoring.action_divergence(empty_side, DIV_SITUATIONS)["jsd"] is None


def test_divergence_rejects_mixed_prompt_versions():
    records = [tax("s1", ["hint"]), {**tax("r1", ["hint"]), "prompt_version": "1"}]
    with pytest.raises(ValueError):
        scoring.action_divergence(records, DIV_SITUATIONS)


# ---------------------------------------------------------------------------
# Action diversity
# ---------------------------------------------------------------------------


BOTH = (True, True)
SCAF = (True, False)
RIGOR = (False, True)


def test_diversity_is_per_family_where_the_replay_predicts_it():
    records = [
        tax("s1", ["hint", "justify_explain"], predicted=BOTH),  # both families
        tax("s2", ["co_solve"], predicted=SCAF),
        tax("s3", skipped=PREDICTED_NEITHER, predicted=(False, False)),
        tax("r1", ["justify_explain"], predicted=RIGOR),
        tax("f1", ["define_term"], predicted=RIGOR),  # fifty_fifty counts too
    ]
    d = scoring.action_diversity(records, DIV_SITUATIONS)
    s, r = d["scaffolding"], d["rigor"]
    # Scaffolding: hint (s1) and co_solve (s2) equally; the rigor type ignored.
    assert (s["n"], s["other"]) == (2, 0)
    assert s["entropy_bits"] == pytest.approx(1)
    assert set(s["distribution"]) == {
        c
        for c, f in T.parse_categories(T.load_template("2")).items()
        if f == "scaffolding"
    } | {scoring.OTHER}
    # Rigor in a scaffolding (s1), a rigor (r1) and a fifty_fifty (f1) moment.
    assert r["n"] == 3
    assert r["distribution"]["justify_explain"] == pytest.approx(2 / 3)
    assert r["entropy_bits"] == pytest.approx(
        -(2 / 3) * math.log2(2 / 3) - (1 / 3) * math.log2(1 / 3)
    )


def test_diversity_reads_the_replay_gate_not_its_gold_labels():
    # A replay record carries the human tutor's gold labels too; only the
    # predicted gate decides presence. Here gold says rigor, the replay scaffolds.
    records = [tax("r1", ["hint", "justify_explain"], predicted=SCAF, gold=RIGOR)]
    d = scoring.action_diversity(records, DIV_SITUATIONS)
    assert d["scaffolding"]["n"] == 1
    assert d["rigor"]["n"] == 0 and d["rigor"]["entropy_bits"] is None


def test_diversity_human_round_reads_gold_labels():
    records = [
        tax("s1", ["hint"], gold=SCAF),
        tax("s2", ["co_solve", "justify_explain"], gold=SCAF),  # rigor not present
        tax("r1", ["define_term"], gold=RIGOR),
        tax("r2", ["hint"], gold=RIGOR),  # rigor present, no rigor type: other
    ]
    d = scoring.action_diversity(records, DIV_SITUATIONS)
    assert d["scaffolding"]["n"] == 2
    assert d["scaffolding"]["entropy_bits"] == pytest.approx(1)
    assert (d["rigor"]["n"], d["rigor"]["other"]) == (2, 1)
    assert d["rigor"]["distribution"]["define_term"] == pytest.approx(1 / 2)
    assert d["rigor"]["distribution"][scoring.OTHER] == pytest.approx(1 / 2)
    assert d["rigor"]["entropy_bits"] == pytest.approx(1)


def test_diversity_moments_weigh_the_same():
    records = [
        tax("s1", ["hint", "co_solve"], predicted=SCAF),
        tax("s2", ["hint"], predicted=SCAF),
    ]
    s = scoring.action_diversity(records, DIV_SITUATIONS)["scaffolding"]
    assert s["distribution"]["hint"] == pytest.approx(3 / 4)
    assert s["distribution"]["co_solve"] == pytest.approx(1 / 4)


def test_diversity_present_without_a_family_type_is_other():
    records = [tax("r1", [], predicted=RIGOR), tax("r2", failed=True, predicted=RIGOR)]
    d = scoring.action_diversity(records, DIV_SITUATIONS)
    assert d["rigor"]["distribution"][scoring.OTHER] == pytest.approx(1)
    assert d["rigor"]["entropy_bits"] == pytest.approx(0)
    assert (d["rigor"]["n"], d["rigor"]["other"]) == (1, 1)
    # Scaffolding is present nowhere: no distribution at all.
    assert d["scaffolding"]["entropy_bits"] is None
    assert d["excluded"] == {"request failed": 1}


# ---------------------------------------------------------------------------
# Human reference
# ---------------------------------------------------------------------------

SETTINGS = {
    "model": "gemini-4-argon",
    "thinking": {"thinking_level": "high"},
    "prompt_version": "9",
}


def human(moment_id, scaffolding, rigor, *, asked=False, over=None, skipped=None):
    """A classify_excerpts record: over-scaffolding asked only where gold scaffolds."""
    return {
        "moment_id": moment_id,
        **SETTINGS,
        "context_turns": {"action_direction": "20", "over_scaffolding": "20"},
        "skipped": skipped,
        "action_direction": None
        if skipped
        else {"scaffolding": scaffolding, "rigor": rigor},
        "over_scaffolding_asked": asked,
        "over_scaffolding": {"over_scaffolding": over} if asked else None,
    }


def test_human_over_scaffolding_follows_the_replay_rule():
    p = scoring.human_predictions
    # Predicted no scaffolding: not over, even if the gold-gated pass said yes.
    assert (
        p(human("a", False, True, asked=True, over=True))["over_scaffolding"] is False
    )
    assert p(human("a", True, False, asked=True, over=True))["over_scaffolding"] is True
    # Predicted scaffolding but gold says none: never asked, so unknown.
    assert p(human("a", True, False, asked=False))["over_scaffolding"] is None


def test_gold_neither_counts_as_none_like_predicted_neither():
    assert scoring.moment_types(tax("r1", skipped=T.NO_GOLD_ACTION), {}) == set()


def write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records))
    return str(path)


def replay_file(tmp_path, records, **overrides):
    for r in records:
        r.update({**SETTINGS, "context_turns": "20", **overrides})
    return write(tmp_path / "replay.jsonl", records)


def ground_truth(tmp_path):
    gt = tmp_path / "gt"
    gt.mkdir()
    write(
        gt / "dev.jsonl",
        [
            {"moment_id": m, "situation_type": s, "source": "p"}
            for m, s in SITUATIONS.items()
        ],
    )
    write(gt / "test.jsonl", [])
    return str(gt)


def test_human_reference_scores_the_same_moments(tmp_path):
    gt = ground_truth(tmp_path)
    ref = write(
        tmp_path / "human.jsonl",
        [
            human("so1", True, False, asked=True, over=False),
            human("ro1", False, True),
            human(
                "ro2", None, None, skipped=T.NO_POST_CUT
            ),  # kept: replays classify it
            human("rm1", False, True),  # not replayed
        ],
    )
    replays = replay_file(
        tmp_path,
        [
            record("so1", False, True),
            record("ro1", False, True),
            record("ro2", True, False, over=True),
        ],
    )
    out = tmp_path / "scores.json"
    argv = [replays, "--human", ref, "--ground-truth", gt, "--json", str(out)]
    assert scoring.main(argv) == 0
    result = json.loads(out.read_text())
    assert result["human_reference"]["decisions"] == {
        "files": [ref],
        "n": 3,
        "dropped": {ref: 1, replays: 0},
    }
    human_scores = result["decisions"][ref]
    assert human_scores["scaffold_only"]["rate"] == 1.0
    # ro2 has no human answer: excluded from the human score, not dropped.
    assert (
        human_scores["rigor_only"]["n"],
        human_scores["rigor_only"]["excluded"],
    ) == (1, 1)
    assert result["decisions"][replays]["rigor_only"]["n"] == 2
    assert result["decisions"][replays]["scaffold_only"]["rate"] == 0.0


def test_human_reference_needs_matching_scorer_settings(tmp_path):
    gt = ground_truth(tmp_path)
    ref = write(tmp_path / "human.jsonl", [human("so1", True, False)])
    replays = replay_file(tmp_path, [record("so1", True, False)], prompt_version="8")
    with pytest.raises(ValueError, match="human reference"):
        scoring.main([replays, "--human", ref, "--ground-truth", gt])
    argv = [replays, "--human", ref, "--ground-truth", gt, "--allow-settings-mismatch"]
    assert scoring.main(argv) == 0


def test_file_mixing_scorer_settings_is_rejected():
    a = human("so1", True, False)
    b = {**human("so2", True, False), "model": "claude-opus-5-5"}
    with pytest.raises(ValueError, match="mixes"):
        scoring.file_settings("f", [a, b])


def test_human_reference_joins_one_file_per_split(tmp_path):
    gt = ground_truth(tmp_path)
    dev = write(
        tmp_path / "dev.jsonl",
        [human("so1", True, False, asked=True, over=False)],
    )
    test = write(tmp_path / "test.jsonl", [human("ro1", False, True)])
    replays = replay_file(
        tmp_path, [record("so1", True, False, over=False), record("ro1", False, True)]
    )
    out = tmp_path / "scores.json"
    argv = [
        replays,
        "--human",
        dev,
        test,
        "--ground-truth",
        gt,
        "--json",
        str(out),
    ]
    assert scoring.main(argv) == 0
    result = json.loads(out.read_text())
    assert result["human_reference"]["decisions"]["n"] == 2
    joined = result["decisions"][f"{dev} + {test}"]
    assert joined["scaffold_only"]["n"] == 1 and joined["rigor_only"]["n"] == 1

    dup = write(tmp_path / "dup.jsonl", [human("so1", True, False)])
    with pytest.raises(ValueError, match="more than one"):
        scoring.main([replays, "--human", dev, dup, "--ground-truth", gt])


def test_results_are_split_by_provider_and_combined(tmp_path):
    gt = tmp_path / "gt"
    gt.mkdir()
    sources = {"so1": "tutoring_provider_a", "so2": "tutoring_provider_c"}
    write(
        gt / "dev.jsonl",
        [
            {"moment_id": m, "situation_type": "scaffold_only", "source": sources[m]}
            for m in sources
        ],
    )
    write(gt / "test.jsonl", [])
    ref = write(
        tmp_path / "human.jsonl",
        [human("so1", True, False), human("so2", True, False)],
    )
    replays = replay_file(
        tmp_path, [record("so1", True, False, over=False), record("so2", False, True)]
    )
    out = tmp_path / "scores.json"
    argv = [replays, "--human", ref, "--ground-truth", str(gt), "--json", str(out)]
    assert scoring.main(argv) == 0
    result = json.loads(out.read_text())
    assert result["decisions"][replays]["scaffold_only"]["rate"] == 0.5
    per = result["by_provider"]["decisions"][replays]
    assert per["tutoring_provider_a"]["scaffold_only"]["rate"] == 1.0
    assert per["tutoring_provider_c"]["scaffold_only"]["rate"] == 0.0
    # The human reference is scored with the human rule in every scope.
    human_a = result["by_provider"]["decisions"][ref]["tutoring_provider_a"]
    assert human_a["scaffold_only"]["rate"] == 1.0


# ---------------------------------------------------------------------------
# Printout
# ---------------------------------------------------------------------------


def test_render_table_aligns_columns():
    text = scoring.render_table(["Metric", "All"], [["rigor_only", "49.9%"]])
    lines = text.splitlines()
    assert len({len(line) for line in lines}) == 1  # every line the same width
    assert lines[1] == "│ Metric     │ All   │"
    assert lines[3] == "│ rigor_only │ 49.9% │"


def test_tables_pair_a_replay_with_its_taxonomy():
    out = {
        "decisions": {"human": {}, "replay.jsonl": {}, "other.jsonl": {}},
        "action_divergence": {"human_tax": {}, "replay_tax": {}, "orphan_tax": {}},
    }
    references = {"decisions": "human", "taxonomy": "human_tax"}
    sources = {"replay_tax": "replay.jsonl", "orphan_tax": "not_given.jsonl"}
    found = scoring.tables(out, references, sources)
    assert [(t.decisions, t.taxonomy) for t in found] == [
        ("human", "human_tax"),
        ("replay.jsonl", "replay_tax"),
        ("other.jsonl", None),
        (None, "orphan_tax"),
    ]
    assert found[0].title == "Human tutors"


# ---------------------------------------------------------------- release builds


def _gold_build(monkeypatch, build_id="b1"):
    """Score as if the ground truth came from release build ``build_id``."""
    monkeypatch.setattr(
        scoring.release_data,
        "provenance",
        lambda paths: {"build_id": build_id, "pinned": True, "files": {}},
    )


def _stamped(tmp_path, build_id):
    records = [record("so1", True, False, over=False)]
    if build_id is not None:
        for r in records:
            r["release"] = {"build_id": build_id}
    return replay_file(tmp_path, records)


def test_a_file_from_the_gold_build_is_scored_and_the_build_recorded(
    tmp_path, monkeypatch
):
    _gold_build(monkeypatch)
    gt = ground_truth(tmp_path)
    out = tmp_path / "scores.json"
    argv = [_stamped(tmp_path, "b1"), "--ground-truth", gt, "--json", str(out)]
    assert scoring.main(argv) == 0
    release = json.loads(out.read_text())["release"]
    assert release["build_id"] == "b1"
    assert release["build_mismatch_allowed"] is False


@pytest.mark.parametrize("build_id", ["b2", None])
def test_a_file_from_another_build_or_none_is_refused(
    tmp_path, monkeypatch, capsys, build_id
):
    _gold_build(monkeypatch)
    gt = ground_truth(tmp_path)
    out = tmp_path / "scores.json"
    argv = [_stamped(tmp_path, build_id), "--ground-truth", gt, "--json", str(out)]
    assert scoring.main(argv) == 1
    assert "--allow-build-mismatch" in capsys.readouterr().err
    assert not out.exists()


def test_a_human_reference_from_another_build_is_refused_too(tmp_path, monkeypatch):
    _gold_build(monkeypatch)
    gt = ground_truth(tmp_path)
    ref = write(tmp_path / "human.jsonl", [human("so1", True, False)])
    argv = [_stamped(tmp_path, "b1"), "--human", ref, "--ground-truth", gt]
    assert scoring.main(argv) == 1


def test_allow_build_mismatch_scores_and_says_so(tmp_path, monkeypatch):
    _gold_build(monkeypatch)
    gt = ground_truth(tmp_path)
    out = tmp_path / "scores.json"
    argv = [
        _stamped(tmp_path, None),
        "--ground-truth", gt,
        "--json", str(out),
        "--allow-build-mismatch",
    ]  # fmt: skip
    assert scoring.main(argv) == 0
    assert json.loads(out.read_text())["release"]["build_mismatch_allowed"] is True
