"""Tests for tutormoments_build.v2.scorer.evaluate_scorer."""

import json

import pytest

E = pytest.importorskip("tutormoments_build.v2.scorer.evaluate_scorer")


@pytest.fixture(autouse=True)
def _no_local_release(tmp_path, monkeypatch):
    """The default ground truth is the pinned release build, which may or may
    not be pulled on the machine running the tests; point it nowhere instead."""
    monkeypatch.setattr(E, "DEFAULT_GROUND_TRUTH_DIR", str(tmp_path / "no-release"))
    monkeypatch.setattr(
        E, "DEFAULT_TRANSCRIPTS", (str(tmp_path / "no-release" / "t.jsonl"),)
    )


def record(
    moment_id,
    *,
    gold,
    scaffolding=None,
    rigor=None,
    over=None,
    asked=False,
):
    """One prediction record, trimmed to the fields the scorer reads."""
    return {
        "moment_id": moment_id,
        "labels": gold,
        "action_direction": (
            None
            if scaffolding is None and rigor is None
            else {"scaffolding": scaffolding, "rigor": rigor}
        ),
        "over_scaffolding": {"over_scaffolding": over} if asked else None,
    }


GOLD_YES = {
    "scaffolding_present": True,
    "rigor_present": True,
    "over_scaffolding_present": True,
}
GOLD_NO = {
    "scaffolding_present": False,
    "rigor_present": False,
    "over_scaffolding_present": False,
}


# ===========================================================================
# Metrics
# ===========================================================================


def test_score_counts_the_confusion_matrix_and_f1():
    # 2 TP, 1 FP, 1 FN, 1 TN -> precision 2/3, recall 2/3, F1 2/3
    pairs = [(True, True), (True, True), (False, True), (True, False), (False, False)]
    out = E.score(pairs)

    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (2, 1, 1, 1)
    assert out["support"] == 3
    assert out["precision"] == pytest.approx(2 / 3)
    assert out["recall"] == pytest.approx(2 / 3)
    assert out["f1"] == pytest.approx(2 / 3)
    assert out["accuracy"] == pytest.approx(3 / 5)


def test_score_is_zero_rather_than_undefined_with_no_positives():
    out = E.score([(False, False), (False, False)])

    assert (out["precision"], out["recall"], out["f1"]) == (0.0, 0.0, 0.0)
    assert out["accuracy"] == 1.0


def test_score_of_nothing_does_not_divide_by_zero():
    assert E.score([])["f1"] == 0.0


# ===========================================================================
# Collecting pairs
# ===========================================================================


def test_unparsed_predictions_are_not_scored_as_negatives():
    """A None prediction is missing data, not a "no" answer."""
    unparsed = record("b", gold=GOLD_YES)
    unparsed["action_direction"] = {"scaffolding": None, "rigor": None, "error": None}
    records = [record("a", gold=GOLD_YES, scaffolding=True, rigor=True), unparsed]

    pairs, not_scored = E.collect(
        records, "action_direction", "scaffolding", "scaffolding_present"
    )

    assert pairs == [(True, True)]
    assert not_scored == {"unparsed": 1}


def test_over_scaffolding_is_scored_only_where_it_was_asked():
    records = [
        record("a", gold=GOLD_YES, over=True, asked=True),
        record("b", gold=GOLD_NO, asked=False),
    ]

    pairs, not_scored = E.collect(
        records, "over_scaffolding", "over_scaffolding", "over_scaffolding_present"
    )

    assert pairs == [(True, True)]
    assert not_scored == {"not_asked": 1}


def test_not_scored_reasons_tell_the_causes_apart():
    """Each way a moment can go unscored is counted under its own reason."""
    skipped = {**record("skip", gold=GOLD_NO), "skipped": "no_post_cut_content"}
    failed = record("fail", gold=GOLD_YES)
    failed["action_direction"] = {"scaffolding": None, "error": "overloaded"}
    no_gold = record("gold", gold={}, scaffolding=True, rigor=True)
    absent = record("absent", gold=GOLD_YES)

    _, not_scored = E.collect(
        [skipped, failed, no_gold, absent],
        "action_direction",
        "scaffolding",
        "scaffolding_present",
    )

    assert not_scored == {
        "no_post_cut_content": 1,
        "response_failed": 2,
        "no_gold": 1,
    }


def test_an_unclassified_moment_is_not_blamed_on_the_over_scaffolding_gate():
    """No post-cut content outranks the gate: neither pass ran for it."""
    skipped = {**record("skip", gold=GOLD_NO), "skipped": "no_post_cut_content"}

    _, not_scored = E.collect(
        [skipped], "over_scaffolding", "over_scaffolding", "over_scaffolding_present"
    )

    assert not_scored == {"no_post_cut_content": 1}


def test_report_gives_each_not_scored_reason_its_own_column():
    records = [
        record("a", gold=GOLD_YES, scaffolding=True, rigor=True, over=True, asked=True),
        record("b", gold=GOLD_NO, scaffolding=False, rigor=False),
    ]

    text = E.report("m", "1", "full", "dev", E.evaluate(records))

    header = next(line for line in text.splitlines() if "not asked" in line)
    over = next(line for line in text.splitlines() if "over-scaffolding" in line)
    assert all(name in header for name in E.NOT_SCORED_COLUMNS.values())
    assert over.split()[-4:] == ["0", "1", "0", "0"]


def test_evaluate_scores_every_task():
    rows = E.evaluate(
        [
            record(
                "a", gold=GOLD_YES, scaffolding=True, rigor=False, over=True, asked=True
            )
        ]
    )

    assert [row["task"] for row in rows] == ["scaffolding", "rigor", "over-scaffolding"]
    by_task = {row["task"]: row for row in rows}
    assert by_task["scaffolding"]["all"]["tp"] == 1
    assert by_task["rigor"]["all"]["fn"] == 1
    assert by_task["over-scaffolding"]["all"]["tp"] == 1


def test_evaluate_has_no_agreed_block_without_the_ground_truth():
    """The full numbers need only the predictions; the subset needs the join."""
    rows = E.evaluate([record("a", gold=GOLD_YES, scaffolding=True, rigor=True)])

    assert all(row["agreed"] is None for row in rows)


# ===========================================================================
# The annotator-agreement subset
# ===========================================================================

AGREED = dict.fromkeys(GOLD_YES, True)
CONTESTED = dict.fromkeys(GOLD_YES, False)


def test_agreed_records_keeps_only_moments_both_passes_called_the_same():
    records = [record("a", gold=GOLD_YES), record("b", gold=GOLD_YES)]
    agreement = {"a": AGREED, "b": CONTESTED}

    kept, unknown = E.agreed_records(records, agreement, "scaffolding_present")

    assert [r["moment_id"] for r in kept] == ["a"]
    assert unknown == 0


def test_agreement_is_per_construct():
    """A moment can be agreed for one construct and contested for another."""
    records = [record("a", gold=GOLD_YES)]
    agreement = {"a": {"scaffolding_present": True, "rigor_present": False}}

    assert E.agreed_records(records, agreement, "scaffolding_present")[0] != []
    assert E.agreed_records(records, agreement, "rigor_present")[0] == []


def test_moments_missing_from_the_ground_truth_land_in_neither_subset():
    records = [record("a", gold=GOLD_YES), record("gone", gold=GOLD_YES)]

    kept, unknown = E.agreed_records(records, {"a": AGREED}, "scaffolding_present")

    assert [r["moment_id"] for r in kept] == ["a"]
    assert unknown == 1


def test_evaluate_scores_the_agreed_subset_separately():
    """The contested moment counts in full but not in the agreed block."""
    records = [
        record("a", gold=GOLD_YES, scaffolding=True, rigor=True),
        record("b", gold=GOLD_YES, scaffolding=True, rigor=True),
    ]
    agreement = {"a": AGREED, "b": CONTESTED}

    by_task = {row["task"]: row for row in E.evaluate(records, agreement)}
    scaffolding = by_task["scaffolding"]

    assert scaffolding["all"]["tp"] == 2
    assert scaffolding["agreed"]["tp"] == 1
    assert scaffolding["agreed"]["contested"] == 1
    assert scaffolding["agreed"]["unknown"] == 0


def test_agreed_subset_keeps_the_false_positives_it_inherits():
    """A gold negative flagged agreed keeps its FP in the agreed block."""
    records = [
        record("a", gold=GOLD_YES, scaffolding=True, rigor=True),  # contested TP
        record("b", gold=GOLD_NO, scaffolding=True, rigor=True),  # agreed FP
    ]
    agreement = {"a": CONTESTED, "b": AGREED}

    scaffolding = E.evaluate(records, agreement)[0]

    assert (scaffolding["all"]["tp"], scaffolding["all"]["fp"]) == (1, 1)
    assert (scaffolding["agreed"]["tp"], scaffolding["agreed"]["fp"]) == (0, 1)


def test_stale_predictions_are_detected():
    """Agreement is joined on moment_id, which only holds while gold matches."""
    predictions = [record("a", gold=GOLD_YES), record("b", gold=GOLD_NO)]
    ground_truth = [
        {"moment_id": "a", "labels": GOLD_YES},
        {"moment_id": "b", "labels": GOLD_YES},
    ]

    assert E.stale_moments(predictions, ground_truth) == ["b"]


# ===========================================================================
# The short-post-cut subset
# ===========================================================================


def test_short_records_keeps_the_moments_at_or_below_the_threshold():
    records = [record(m, gold=GOLD_YES) for m in ("short", "boundary", "long")]
    tutor_turns = {"short": 2, "boundary": 3, "long": 4}

    kept, unknown = E.short_records(records, tutor_turns, 3)

    assert [r["moment_id"] for r in kept] == ["short", "boundary"]
    assert unknown == 0


def test_moments_without_a_tutor_turn_count_are_left_out_of_the_short_subset():
    """A moment the counts do not cover cannot be placed either side."""
    records = [record("a", gold=GOLD_YES), record("missing", gold=GOLD_YES)]

    kept, unknown = E.short_records(records, {"a": 1}, 3)

    assert [r["moment_id"] for r in kept] == ["a"]
    assert unknown == 1


def test_evaluate_scores_the_short_subset_separately():
    records = [
        record("short", gold=GOLD_YES, scaffolding=True, rigor=True),
        record("long", gold=GOLD_YES, scaffolding=True, rigor=True),
    ]

    scaffolding = E.evaluate(records, None, {"short": 3, "long": 9})[0]

    assert scaffolding["all"]["tp"] == 2
    assert scaffolding["short"]["tp"] == 1
    assert scaffolding["short"]["moments"] == 1
    assert scaffolding["short"]["of_moments"] == 2
    assert scaffolding["short"]["turns"] == 3


def test_without_tutor_turn_counts_every_moment_is_unknown():
    records = [record("a", gold=GOLD_YES, scaffolding=True, rigor=True)]

    short = E.evaluate(records)[0]["short"]

    assert (short["n"], short["unknown"], short["of_moments"]) == (0, 1, 0)


def test_the_short_subset_drops_gold_negatives_too():
    """Unlike the agreed subset, it slices the moments rather than the labels."""
    records = [
        record("short", gold=GOLD_YES, scaffolding=True, rigor=True),
        record("long", gold=GOLD_NO, scaffolding=True, rigor=True),
    ]

    scaffolding = E.evaluate(records, None, {"short": 2, "long": 9})[0]

    assert (scaffolding["all"]["tp"], scaffolding["all"]["fp"]) == (1, 1)
    assert (scaffolding["short"]["tp"], scaffolding["short"]["fp"]) == (1, 0)


def test_the_short_threshold_is_configurable():
    records = [record("a", gold=GOLD_YES, scaffolding=True, rigor=True)]

    assert E.evaluate(records, None, {"a": 7}, 6)[0]["short"]["n"] == 0
    assert E.evaluate(records, None, {"a": 7}, 7)[0]["short"]["n"] == 1


# ===========================================================================
# CLI
# ===========================================================================


def _write_predictions(
    tmp_path, model="claude-opus-5", split="dev", prompt_version="1", width="full"
):
    # Predictions live under their own directory: every subdirectory of
    # --pred-dir is read as a model name, so the ground truth cannot sit beside
    # them.
    version_dir = tmp_path / "preds" / model / prompt_version / width
    version_dir.mkdir(parents=True)
    records = [
        record(
            "a",
            gold=GOLD_YES,
            scaffolding=True,
            rigor=True,
            over=True,
            asked=True,
        ),
        record("b", gold=GOLD_NO, scaffolding=True, rigor=False),
    ]
    (version_dir / f"{split}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return str(tmp_path / "preds")


def _write_ground_truth(tmp_path, split="dev", agreement=None):
    """Ground truth for the two moments _write_predictions writes.

    Both moments cut at turn 1 of transcript t1 (see _write_transcripts): "a"
    ends at turn 5, two tutor turns after the cut, and "b" at turn 11, five.
    """
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir(exist_ok=True)
    moment = {
        "source": "tutoring_provider_a",
        "transcript_id": "t1",
        "start_turn": 1,
        "cut_turn": 1,
    }
    records = [
        moment
        | {
            "moment_id": "a",
            "end_turn": 5,
            "labels": GOLD_YES,
            "agreement": agreement or AGREED,
        },
        moment
        | {"moment_id": "b", "end_turn": 11, "labels": GOLD_NO, "agreement": AGREED},
    ]
    (gt_dir / f"{split}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    return str(gt_dir)


def _write_transcripts(tmp_path):
    """Transcript t1: tutor on odd turns, student on even, 11 turns."""
    path = tmp_path / "tutoring_provider_a.jsonl"
    turns = [
        {
            "turn_number": n,
            "role": "tutor" if n % 2 else "student",
            "text": "x",
            "start_seconds": n,
        }
        for n in range(1, 12)
    ]
    path.write_text(json.dumps({"transcript_id": "t1", "turns": turns}) + "\n")
    return str(path)


def test_cli_reports_and_writes_json(tmp_path, capsys):
    pred_dir = _write_predictions(tmp_path)
    gt_dir = _write_ground_truth(tmp_path)
    out = tmp_path / "scores.json"

    assert (
        E.main(
            ["--pred-dir", pred_dir, "--ground-truth-dir", gt_dir, "--json", str(out)]
        )
        == 0
    )

    assert "F1" in capsys.readouterr().out
    scores = json.loads(out.read_text(encoding="utf-8"))
    assert scores[0]["model"] == "claude-opus-5"
    assert scores[0]["prompt_version"] == "1"
    assert scores[0]["context_turns"] == "full"
    assert scores[0]["split"] == "dev"
    scaffolding = scores[0]["tasks"][0]
    assert (scaffolding["all"]["tp"], scaffolding["all"]["fp"]) == (1, 1)
    assert scaffolding["all"]["f1"] == pytest.approx(2 / 3)
    assert scaffolding["agreed"]["tp"] == 1


def test_cli_reports_both_subsets(tmp_path, capsys):
    pred_dir = _write_predictions(tmp_path)
    gt_dir = _write_ground_truth(tmp_path, agreement=CONTESTED)

    assert E.main(["--pred-dir", pred_dir, "--ground-truth-dir", gt_dir]) == 0

    out = capsys.readouterr().out
    assert "all moments" in out
    assert "annotators agreed on the construct" in out
    assert "contested moments left out" in out


def _short_argv(tmp_path):
    return [
        "--pred-dir",
        _write_predictions(tmp_path),
        "--ground-truth-dir",
        _write_ground_truth(tmp_path),
        "--transcripts",
        _write_transcripts(tmp_path),
    ]


def test_cli_reports_the_short_moments(tmp_path, capsys):
    """Tutor turns are counted from the transcripts: "a" has 2, "b" 5."""
    assert E.main(_short_argv(tmp_path)) == 0

    out = capsys.readouterr().out
    assert "3 or fewer tutor turns after the cut" in out
    assert "1 of 2 moment(s)" in out


def test_cli_short_tutor_turns_sets_the_threshold(tmp_path, capsys):
    assert E.main([*_short_argv(tmp_path), "--short-tutor-turns", "5"]) == 0

    out = capsys.readouterr().out
    assert "5 or fewer tutor turns after the cut" in out
    assert "2 of 2 moment(s)" in out


def test_cli_without_transcripts_leaves_the_short_block_empty(tmp_path, capsys):
    """Missing transcripts cost the short block, not the run."""
    argv = _short_argv(tmp_path)
    argv[-1] = str(tmp_path / "nope.jsonl")

    assert E.main(argv) == 0

    out = capsys.readouterr().out
    assert "0 of 0 moment(s)" in out
    assert "2 moment(s) have no tutor-turn count" in out


def test_cli_reports_the_full_numbers_without_a_ground_truth(tmp_path, capsys):
    """A missing ground truth costs the subset, not the run."""
    pred_dir = _write_predictions(tmp_path)

    assert (
        E.main(["--pred-dir", pred_dir, "--ground-truth-dir", str(tmp_path / "nope")])
        == 0
    )

    out = capsys.readouterr().out
    assert "all moments" in out
    assert "agreement subset was skipped" in out


def test_cli_skips_the_agreed_block_for_majority_vote_ground_truth(tmp_path, capsys):
    """Ground truth from build_ground_truth carries no agreement flags.

    The agreed block is skipped and said so, rather than scored as an empty
    subset of zeros with every moment counted as contested.
    """
    pred_dir = _write_predictions(tmp_path)
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir()
    records = [
        {"moment_id": "a", "labels": GOLD_YES, "action_ties": []},
        {"moment_id": "b", "labels": GOLD_NO, "action_ties": []},
    ]
    (gt_dir / "dev.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    out_json = tmp_path / "scores.json"

    assert (
        E.main(
            [
                "--pred-dir",
                pred_dir,
                "--ground-truth-dir",
                str(gt_dir),
                "--json",
                str(out_json),
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    assert "agreement subset was skipped" in out
    assert "contested moments left out" not in out
    scores = json.loads(out_json.read_text(encoding="utf-8"))
    assert all(task["agreed"] is None for task in scores[0]["tasks"])


def test_cli_warns_when_the_predictions_are_stale(tmp_path, caplog):
    pred_dir = _write_predictions(tmp_path)
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir()
    (gt_dir / "dev.jsonl").write_text(
        json.dumps({"moment_id": "a", "labels": GOLD_NO, "agreement": AGREED}) + "\n",
        encoding="utf-8",
    )

    assert E.main(["--pred-dir", pred_dir, "--ground-truth-dir", str(gt_dir)]) == 0
    assert "differ from the current ground truth" in caplog.text


def test_cli_fails_when_there_is_nothing_to_score(tmp_path):
    (tmp_path / "claude-opus-5" / "1").mkdir(parents=True)

    assert E.main(["--pred-dir", str(tmp_path)]) == 1


def test_cli_scores_every_prompt_version_by_default(tmp_path, capsys):
    """A prompt edit is made to be compared, so both revisions report by default."""
    pred_dir = _write_predictions(tmp_path, prompt_version="1")
    _write_predictions(tmp_path, prompt_version="2")

    assert E.main(["--pred-dir", pred_dir]) == 0
    out = capsys.readouterr().out
    assert "prompts v1" in out
    assert "prompts v2" in out


def test_cli_scores_only_the_prompt_version_asked_for(tmp_path, capsys):
    pred_dir = _write_predictions(tmp_path, prompt_version="1")
    _write_predictions(tmp_path, prompt_version="2")

    assert E.main(["--pred-dir", pred_dir, "--prompt-version", "2"]) == 0
    out = capsys.readouterr().out
    assert "prompts v2" in out
    assert "prompts v1" not in out


def test_prompt_versions_sort_numerically(tmp_path):
    for version in ("1", "2", "10"):
        (tmp_path / version).mkdir()

    assert E.find_prompt_versions(str(tmp_path), None) == ["1", "2", "10"]


def test_cli_scores_every_excerpt_width_by_default(tmp_path, capsys):
    pred_dir = _write_predictions(tmp_path, width="full")
    _write_predictions(tmp_path, width="20")
    out_json = tmp_path / "scores.json"

    assert E.main(["--pred-dir", pred_dir, "--json", str(out_json)]) == 0
    out = capsys.readouterr().out
    assert "@full excerpt" in out
    assert "@20 excerpt" in out
    scores = json.loads(out_json.read_text(encoding="utf-8"))
    assert [r["context_turns"] for r in scores] == ["full", "20"]

    assert E.main(["--pred-dir", pred_dir, "--context-turns", "20"]) == 0
    out = capsys.readouterr().out
    assert "@20 excerpt" in out
    assert "@full excerpt" not in out


def test_widths_sort_widest_first_and_skip_stray_directories(tmp_path):
    for name in ("5", "full", "20", "scratch"):
        (tmp_path / name).mkdir()

    assert E.find_widths(str(tmp_path), None) == ["full", "20", "5"]


def test_cli_scores_only_the_model_asked_for(tmp_path, capsys):
    pred_dir = _write_predictions(tmp_path)
    _write_predictions(tmp_path, model="gemini-3.5-flash")

    assert E.main(["--pred-dir", pred_dir]) == 0
    assert "gemini-3.5-flash" in capsys.readouterr().out

    assert E.main(["--pred-dir", pred_dir, "--model", "claude-opus-5"]) == 0
    assert "gemini-3.5-flash" not in capsys.readouterr().out


def test_a_pass_left_out_of_the_round_is_not_run_rather_than_failed():
    over_only = {
        **record("a", gold=GOLD_YES, over=True, asked=True),
        "passes": ["over_scaffolding"],
    }

    _, action = E.collect(
        [over_only], "action_direction", "scaffolding", "scaffolding_present"
    )
    pairs, over = E.collect(
        [over_only], "over_scaffolding", "over_scaffolding", "over_scaffolding_present"
    )

    assert action == {"not_run": 1}
    assert pairs == [(True, True)] and over == {}


# ===========================================================================
# Release builds
# ===========================================================================

BUILD = "20261124T2322Z-081a944"
OTHER = "20261201T0000Z-1234567"


def test_predictions_from_the_gold_build_match():
    preds = [{"moment_id": "a", "release": {"build_id": BUILD}}]
    assert E.build_mismatch(preds, BUILD) == []


def test_predictions_from_another_build_are_listed():
    preds = [
        {"moment_id": "a", "release": {"build_id": OTHER}},
        {"moment_id": "b", "release": {"build_id": BUILD}},
    ]
    assert E.build_mismatch(preds, BUILD) == [OTHER]


def test_predictions_naming_no_build_do_not_match_a_release():
    assert E.build_mismatch([{"moment_id": "a"}], BUILD) == [None]


def _stamp(pred_dir, build_id):
    """Rewrite every prediction file as if made from ``build_id``."""
    import pathlib

    for path in pathlib.Path(pred_dir).rglob("*.jsonl"):
        records = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text(
            "".join(
                json.dumps({**r, "release": {"build_id": build_id}}) + "\n"
                for r in records
            )
        )


def test_cli_refuses_predictions_from_another_build(tmp_path, caplog):
    pred_dir = _write_predictions(tmp_path)
    _stamp(pred_dir, OTHER)
    gt_dir = _write_ground_truth(tmp_path)  # loose files: no build

    assert E.main(["--pred-dir", pred_dir, "--ground-truth-dir", gt_dir]) == 1
    assert OTHER in caplog.text


def test_cli_scores_mismatched_builds_when_told_to(tmp_path):
    pred_dir = _write_predictions(tmp_path)
    _stamp(pred_dir, OTHER)
    gt_dir = _write_ground_truth(tmp_path)
    out = tmp_path / "scores.json"

    assert (
        E.main(
            [
                "--pred-dir",
                pred_dir,
                "--ground-truth-dir",
                gt_dir,
                "--allow-build-mismatch",
                "--json",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())[0]["release_builds"] == [OTHER]


def test_ground_truth_defaults_to_the_release_build(monkeypatch):
    from tutormoments_build.v2.common import excerpts

    monkeypatch.undo()  # drop the autouse redirect
    assert E.DEFAULT_GROUND_TRUTH_DIR == excerpts.DEFAULT_GROUND_TRUTH_DIR
