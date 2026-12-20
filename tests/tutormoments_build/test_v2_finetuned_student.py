"""Tests for the fine-tuned student: its prompt, resample rules and client calls."""

from types import SimpleNamespace

from tutormoments_build.v2.replays import finetuned_student as F

SETTINGS = F.load_settings()


class FakeCompletions:
    """Returns scripted texts in order; records every request."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12)
        choice = SimpleNamespace(text=self.texts.pop(0))
        return SimpleNamespace(choices=[choice], usage=usage)


def _student(*texts):
    completions = FakeCompletions(*texts)
    client = SimpleNamespace(completions=completions)
    return F.FinetunedStudent(SETTINGS, client=client, model_id="m"), completions


def test_header_is_the_training_format_with_thinking_off():
    header = F.load_header(SETTINGS["prompt_version"])
    assert header.startswith(
        "<|im_start|>system\nYour job is to imitate a human student"
    )
    assert "<|im_end|>\n<|im_start|>user\nHere is a tutoring conversation." in header
    assert header.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_prompt_is_label_lines_separated_by_blank_lines_ending_in_student():
    turns = [
        ("Tutor", "Hi.\n\n\nWhat's 3/4?"),
        ("Note", "[PAUSE] 8 seconds"),
        ("Student", "um"),
    ]
    prompt = F.build_prompt("H", turns)
    # A blank line inside a turn would read as a new speaker, so it collapses.
    assert (
        prompt
        == "HTutor: Hi.\nWhat's 3/4?\n\nNote: [PAUSE] 8 seconds\n\nStudent: um\n\nStudent:"
    )


def test_rows_become_tutor_student_note_and_unknown_turns():
    rows = [
        {"turn_number": 1, "role": "TUTOR", "text": "hi"},
        {"turn_number": None, "role": "", "text": "[SCREEN UPDATE] board"},
        {"turn_number": 2, "role": "STUDENT", "text": "hey"},
        {"turn_number": 3, "role": "UNATTRIBUTED", "text": "?"},
    ]
    assert F.turns_from_rows(rows) == [
        ("Tutor", "hi"),
        ("Note", "[SCREEN UPDATE] board"),
        ("Student", "hey"),
        ("Unknown", "?"),
    ]


def test_trim_keeps_the_most_recent_turns():
    turns = [("Tutor", "a " * 10), ("Student", "b " * 10), ("Tutor", "c " * 10)]
    assert F.trim(turns, max_words=25) == turns[1:]


def test_stuck_rules_match_the_model_card():
    assert F.stuck("", [])
    assert F.stuck("Five. Five. Five. Five. Five.", [])  # rule (a)
    assert not F.stuck("Five. Five. Five. Five.", [])
    # Rule (b): the same as both previous turns, ignoring case and punctuation.
    assert F.stuck("yeah yeah okay", ["Yeah, okay.", "yeah okay"])
    assert not F.stuck(
        "yeah yeah okay", ["Yeah, okay.", "yeah okay"], check_turns=False
    )
    assert not F.stuck("okay", ["yes", "okay"])


def test_a_stuck_reply_is_resampled_hotter_and_every_sample_is_counted():
    student, completions = _student("", "Five Five Five Five Five", "um, 4/8?")
    reply = student.next_turn([("Tutor", "What's 3/4 plus 1/4?")])
    assert reply.text == "um, 4/8?"
    assert reply.rejected == ["", "Five Five Five Five Five"]
    assert [r["temperature"] for r in completions.requests] == [0.7, 1.0, 1.0]
    assert reply.usage["input_tokens"] == 30 and reply.usage["output_tokens"] == 6


def test_resampling_stops_after_three_tries_keeping_the_last():
    student, completions = _student("", "", "", "")
    reply = student.next_turn([("Tutor", "?")])
    assert len(completions.requests) == 4 and reply.rejected == ["", "", ""]


def test_requests_use_the_model_cards_decoding():
    student, completions = _student("ok")
    student.next_turn([("Tutor", "?")])
    (req,) = completions.requests
    assert {
        k: req[k] for k in ("max_tokens", "top_p", "stop", "frequency_penalty")
    } == {
        "max_tokens": 128,
        "top_p": 0.9,
        "stop": ["\n\n"],
        "frequency_penalty": 0.5,
    }
    assert req["prompt"].endswith("Tutor: ?\n\nStudent:")
