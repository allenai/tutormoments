"""Tests for cutting human excerpts to at most N tutor turns after the cut."""

from tutormoments_build.v2.common import excerpts as X
from tutormoments_build.v2.scorer import truncate_human_excerpts as H


def _rows(spec):
    """Rows from (role, numbered) pairs; enrichments have no turn number."""
    rows, n = [], 1
    for role in spec:
        if role == "ENR":
            rows.append({"turn_number": None, "role": "", "text": "[PAUSE] 2s"})
        else:
            rows.append({"turn_number": n, "role": role, "text": "x"})
            n += 1
    return rows


def test_cuts_after_third_tutor_turn_counting_runs_not_rows():
    # cut at 0; tutor turns: (1,2) (4) (6,7); student 8 is after turn 3.
    roles = ["STUDENT", "TUTOR", "TUTOR", "STUDENT", "TUTOR", "STUDENT"]
    roles += ["TUTOR", "TUTOR", "STUDENT", "TUTOR"]
    rows = _rows(roles)
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 3) == 7


def test_enrichments_do_not_break_a_turn_and_trailing_ones_are_dropped():
    roles = ["STUDENT", "TUTOR", "ENR", "TUTOR", "ENR", "STUDENT", "TUTOR"]
    rows = _rows(roles)
    # One tutor turn: rows 1-3 (the pause inside it), not the pause at 4.
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 1) == 3


def test_a_multi_row_student_turn_is_one_turn():
    roles = ["STUDENT", "TUTOR", "STUDENT", "STUDENT", "TUTOR", "STUDENT"]
    rows = _rows(roles)
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 2) == 4


def test_unattributed_row_ends_a_tutor_turn():
    roles = ["STUDENT", "TUTOR", "UNATTRIBUTED", "TUTOR"]
    rows = _rows(roles)
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 1) == 1


def test_no_cut_when_moment_ends_inside_the_last_allowed_turn():
    rows = _rows(["STUDENT", "TUTOR", "STUDENT", "TUTOR", "TUTOR"])
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 2) is None
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 3) is None


def test_leading_student_rows_after_the_cut_are_kept():
    rows = _rows(["TUTOR", "STUDENT", "TUTOR", "STUDENT"])
    assert H.tutor_turn_end(rows, 0, len(rows) - 1, 1) == 2


def test_count_tutor_turns_matches_the_cut_rule():
    """The shared counter agrees with where the cut lands."""
    roles = ["STUDENT", "TUTOR", "ENR", "TUTOR", "STUDENT", "STUDENT", "TUTOR"]
    rows = _rows(roles)
    assert X.count_tutor_turns(rows, 0, len(rows) - 1) == 2
    assert X.count_tutor_turns(rows, 0, 0) == 0
    end = H.tutor_turn_end(rows, 0, len(rows) - 1, 1)
    assert X.count_tutor_turns(rows, 0, end) == 1


def test_as_replay_is_what_the_replay_scripts_read():
    record = {
        "moment_id": "m1",
        "source": "tutoring_provider_a",
        "transcript_id": "t1",
        "conversation_id": "c1",
        "split": "dev",
        "start_turn": 1,
        "cut_turn": 2,
        "end_turn": 5,
        "cut_index": 1,
        "end_index": 6,
        "labels": {"scaffolding_present": True},
        "situation_type": "scaffold_only",
        "post_cut_rows": 4,
        "post_cut_dialogue_rows": 3,
        "excerpts": {"20": {"excerpt": "x"}},
        "release": {"build_id": "b"},
        "truncated": {"max_tutor_turns": 3, "cut": False, "stop": "moment_end"},
    }
    out = H.as_replay(record, 2)
    assert out["settings"]["tutor"] == {"arm": "human", "model": "human"}
    assert out["excerpts"] is record["excerpts"]
    assert out["ended_via"] == H.MOMENT_END
    assert out["ended_early"] is True
    assert out["tutor_turns"] == 2


def _turn_rows(rows):
    out = {}
    for i, row in enumerate(rows):
        n = row["turn_number"]
        if n is not None:
            out[n] = (out.get(n, (i,))[0], i)
    return out


def test_runs_past_the_moment_end_to_reach_n_tutor_turns():
    # Moment ends at row 3 after one tutor turn; the transcript has two more.
    roles = ["STUDENT", "TUTOR", "ENR", "STUDENT", "TUTOR", "STUDENT", "TUTOR"]
    rows = _rows(roles + ["STUDENT"])
    record = {"cut_index": 0, "end_index": 3}
    tr = _turn_rows(rows)
    assert H.new_end(record, rows, tr, 3, past_moment_end=True) == (6, "turns")
    assert H.new_end(record, rows, tr, 3, past_moment_end=False) == (3, "moment_end")


def test_transcript_end_stops_the_extension():
    rows = _rows(["STUDENT", "TUTOR", "STUDENT", "TUTOR", "ENR"])
    record = {"cut_index": 0, "end_index": 2}
    assert H.new_end(record, rows, _turn_rows(rows), 3, True) == (3, "transcript_end")
