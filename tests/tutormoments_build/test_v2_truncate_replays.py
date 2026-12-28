"""Tests for cutting replays to their first N tutor turns."""

import json

from tutormoments_build.v2.replays import replay_prompts
from tutormoments_build.v2.replays import truncate_replays as T

ROWS = [
    {"turn_number": 5, "role": "TUTOR", "text": "Look at the ruler."},
    {"turn_number": 6, "role": "TUTOR", "text": "Where does it start?"},
    {"turn_number": 7, "role": "STUDENT", "text": "Zero."},
    {"turn_number": 8, "role": "TUTOR", "text": "Yes."},
    {"turn_number": 9, "role": "STUDENT", "text": "Eight."},
    {"turn_number": 10, "role": "TUTOR", "text": "Good."},
]


def _record(rows=ROWS, fmt=replay_prompts.CHAT):
    tail = "\n".join(f"Turn {r['turn_number']}. {r['role']}: {r['text']}" for r in rows)
    return {
        "moment_id": "m1",
        "settings": {"turns": 3, "format": fmt},
        "generated_rows": rows,
        "post_cut_rows": len(rows),
        "post_cut_dialogue_rows": len(rows),
        "tutor_turns": 3,
        "excerpts": {
            "full": {"excerpt": f"Turn 1. TUTOR: hi\n>>> CUT POINT <<<\n{tail}"},
            "20": {"excerpt": f"Turn 1. TUTOR: hi\n>>> CUT POINT <<<\n{tail}"},
        },
    }


def test_keeps_tutor_rows_before_first_student_row():
    assert T.kept_rows(ROWS, 1) == ROWS[:2]
    assert T.kept_rows(ROWS, 2) == ROWS[:4]
    assert T.kept_rows(ROWS, 3) == ROWS


def test_a_multi_row_student_turn_counts_once():
    rows = [
        {"turn_number": 1, "role": "TUTOR", "text": "a"},
        {"turn_number": 2, "role": "STUDENT", "text": "b"},
        {"turn_number": 3, "role": "STUDENT", "text": "c"},
        {"turn_number": 4, "role": "TUTOR", "text": "d"},
        {"turn_number": 5, "role": "STUDENT", "text": "e"},
    ]
    assert T.kept_rows(rows, 2) == rows[:4]


def test_truncated_excerpt_ends_after_first_tutor_turn():
    out = T.truncate_record(_record(), 1, "src.jsonl")
    for e in out["excerpts"].values():
        assert e["excerpt"] == (
            "Turn 1. TUTOR: hi\n>>> CUT POINT <<<\n"
            "Turn 5. TUTOR: Look at the ruler.\nTurn 6. TUTOR: Where does it start?"
        )
    assert out["post_cut_rows"] == 2
    assert out["tutor_turns"] == 1
    assert out["truncated_from"]["tutor_turns"] == 3


def test_keeping_every_turn_reproduces_the_excerpt():
    record = _record()
    out = T.truncate_record(record, 3, "src.jsonl")
    assert out["excerpts"] == record["excerpts"]


def test_output_sits_beside_the_source_turns_dir(tmp_path):
    src = tmp_path / "arm" / "plain_v2" / "n3" / "student-x_sp2.jsonl"
    src.parent.mkdir(parents=True)
    src.write_text(json.dumps(_record()) + "\n")
    assert T.main([str(src)]) == 0
    out = tmp_path / "arm" / "plain_v2" / "n1-of-n3" / "student-x_sp2.jsonl"
    record = json.loads(out.read_text())
    assert record["post_cut_rows"] == 2
    assert T.main([str(src)]) == 1  # refuses to overwrite


def test_refuses_a_classification_file(tmp_path):
    path = tmp_path / "student-x_sp2__scorer-m_v9_ctx20.jsonl"
    path.write_text("")
    assert T.main([str(path)]) == 2
