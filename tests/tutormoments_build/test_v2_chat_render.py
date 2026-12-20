"""Tests for chat_render: transcript rows as chat messages from each side."""

import pytest

from tutormoments_build.v2.common import chat_render as CR
from tutormoments_build.v2.common import excerpts

START = "[Session start]"
AWAITING = "[The student has not replied yet.]"


def _say(turn, role, text):
    return {"turn_number": turn, "role": role, "text": text}


def _event(kind, text):
    return {"turn_number": None, "role": "", "text": f"{kind} {text}", "type": kind}


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


def _messages(rows, view, **kwargs):
    kwargs.setdefault("session_start", START)
    return CR.prefix_messages(rows, view, **kwargs)


# ---------------------------------------------------------------- actor / content


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Tutor clicks the pen tool", "tutor"),
        ("the student draws a line", "student"),
        ("STUDENT - drawing — a circle", "student"),
        ("  Tutor types 5", "tutor"),
        # The regex reads only the start of the text; these become environment.
        ("On the shared screen, the tutor writes 5", None),
        ("A box appears", None),
        ("Tutorial video plays", None),  # "tutor" must be a whole word
    ],
)
def test_screen_interaction_actor_comes_from_the_start_of_the_text(text, expected):
    assert CR.actor(_event("[SCREEN INTERACTION]", text)) == expected


def test_dialogue_actor_is_its_speaker_and_unattributed_counts_as_student():
    assert CR.actor(_say(1, "TUTOR", "hi")) == "tutor"
    assert CR.actor(_say(1, "STUDENT", "hi")) == "student"
    assert CR.actor(_say(1, "UNATTRIBUTED", "hi")) == "student"


def test_only_screen_interactions_can_name_an_actor():
    assert CR.actor(_event("[SCREEN UPDATE]", "Tutor clicks next")) is None
    assert CR.actor(_event("[PAUSE]", "tutor waits")) is None


def test_non_dialogue_rows_become_xml_named_for_their_type():
    assert CR.content(_event("[PAUSE]", "12 seconds")) == "<pause>12 seconds</pause>"
    assert (
        CR.content(_event("[SCREEN UPDATE]", "board opens"))
        == "<screen_update>board opens</screen_update>"
    )
    assert (
        CR.content(_event("[PROBLEM CHANGE]", "p2 (start)\nWhat is 3 + 4?"))
        == "<problem_change>p2 (start)\nWhat is 3 + 4?</problem_change>"
    )


def test_screen_interactions_carry_their_actor_only_when_known():
    assert (
        CR.content(_event("[SCREEN INTERACTION]", "Tutor clicks"))
        == '<screen_interaction actor="tutor">Tutor clicks</screen_interaction>'
    )
    assert (
        CR.content(_event("[SCREEN INTERACTION]", "A menu opens"))
        == "<screen_interaction>A menu opens</screen_interaction>"
    )


def test_xml_text_is_not_escaped():
    assert CR.content(_event("[SCREEN UPDATE]", "3 < 5 & 7 > 2")) == (
        "<screen_update>3 < 5 & 7 > 2</screen_update>"
    )


def test_an_unknown_or_mismatched_row_type_raises():
    with pytest.raises(ValueError, match="unknown non-dialogue row type"):
        CR.content(_event("[AUDIO]", "noise"))
    mismatched = {**_event("[PAUSE]", "5 seconds"), "type": "[SCREEN UPDATE]"}
    with pytest.raises(ValueError, match="unknown non-dialogue row type"):
        CR.content(mismatched)


def test_dialogue_drops_its_role_tag_and_unattributed_is_labelled():
    assert CR.content(_say(1, "TUTOR", "[TUTOR] hi there")) == "hi there"
    assert CR.content(_say(2, "STUDENT", "hello")) == "hello"
    assert CR.content(_say(3, "UNATTRIBUTED", "who?")) == "[Unattributed speaker]: who?"


# ---------------------------------------------------------------- placement


ROWS = [
    _say(1, "TUTOR", "hi"),
    _event("[SCREEN INTERACTION]", "Tutor draws a line"),
    _event("[PAUSE]", "10 seconds"),
    _say(2, "TUTOR", "see it?"),
    _event("[SCREEN INTERACTION]", "Student circles 4"),
    _say(3, "STUDENT", "yes"),
]


def test_tutor_view_places_each_row():
    assert _messages(ROWS, "tutor") == [
        _user(START),
        _assistant(
            'hi\n<screen_interaction actor="tutor">Tutor draws a line'
            "</screen_interaction>"
        ),
        # The environment row splits the tutor's own turn.
        _user("<pause>10 seconds</pause>"),
        _assistant("see it?"),
        _user(
            '<screen_interaction actor="student">Student circles 4'
            "</screen_interaction>\nyes"
        ),
    ]


def test_student_view_flips_the_sides_and_environment_stays_user():
    assert _messages(ROWS, "student") == [
        _user(
            'hi\n<screen_interaction actor="tutor">Tutor draws a line'
            "</screen_interaction>\n<pause>10 seconds</pause>\nsee it?"
        ),
        _assistant(
            '<screen_interaction actor="student">Student circles 4'
            "</screen_interaction>\nyes"
        ),
    ]


def test_sides_follow_the_view():
    rows = [_say(1, "TUTOR", "a"), _event("[PAUSE]", "1s"), _say(2, "STUDENT", "b")]
    assert CR.sides(rows, "tutor") == ["assistant", "user", "user"]
    assert CR.sides(rows, "student") == ["user", "user", "assistant"]


def test_consecutive_dialogue_joins_with_new_message_and_events_with_newline():
    rows = [
        _say(1, "STUDENT", "a"),
        _say(2, "STUDENT", "b"),
        _event("[PAUSE]", "3s"),
        _say(3, "STUDENT", "c"),
    ]
    (message,) = _messages(rows, "tutor")
    assert message == _user("a\n[NEW_MESSAGE]\nb\n<pause>3s</pause>\nc")


def test_session_start_opens_a_chat_that_would_open_on_assistant():
    rows = [_say(1, "TUTOR", "hi")]
    assert _messages(rows, "tutor")[0] == _user(START)
    assert _messages(rows, "student") == [_user("hi")]  # already opens on user
    assert _messages([], "tutor") == [_user(START)]


def test_an_unknown_view_raises():
    with pytest.raises(ValueError, match="unknown view"):
        _messages(ROWS, "scorer")


# ---------------------------------------------------------------- the cut


def test_awaiting_reply_is_added_only_when_the_tutor_spoke_last():
    ends_on_tutor = [_say(1, "STUDENT", "hi"), _say(2, "TUTOR", "try 4")]
    assert _messages(ends_on_tutor, "tutor", awaiting_reply=AWAITING)[-1] == _user(
        AWAITING
    )
    ends_on_student = [_say(1, "TUTOR", "hi"), _say(2, "STUDENT", "ok")]
    assert _messages(ends_on_student, "tutor", awaiting_reply=AWAITING)[-1] == (
        _user("ok")
    )


def test_awaiting_reply_stays_at_the_cut_after_generated_turns():
    prefix = [_say(1, "STUDENT", "hi"), _say(2, "TUTOR", "try 4")]
    generated = [_say(3, "TUTOR", "go on"), _say(4, "STUDENT", "8")]
    assert CR.chat_messages(
        prefix, generated, "tutor", session_start=START, awaiting_reply=AWAITING
    ) == [
        _user("hi"),
        _assistant("try 4"),
        _user(AWAITING),
        _assistant("go on"),
        _user("8"),
    ]


def test_student_view_merges_the_first_generated_tutor_turn_at_the_cut():
    prefix = [_say(1, "STUDENT", "hi"), _say(2, "TUTOR", "try 4")]
    generated = [_say(3, "TUTOR", "go on")]
    assert CR.chat_messages(prefix, generated, "student", session_start=START) == [
        _user(START),
        _assistant("hi"),
        _user("try 4\n[NEW_MESSAGE]\ngo on"),
    ]


def test_a_generated_turn_after_an_event_joins_with_a_newline():
    prefix = [_say(1, "TUTOR", "try 4"), _event("[PAUSE]", "5s")]
    generated = [_say(2, "TUTOR", "still there?")]
    messages = CR.chat_messages(prefix, generated, "student", session_start=START)
    assert messages[-1] == _user("try 4\n<pause>5s</pause>\nstill there?")


def test_generated_screen_activity_stays_in_the_speakers_turn():
    # A model may write screen activity of its own; it is dialogue text.
    prefix = [_say(1, "TUTOR", "draw it")]
    generated = [_say(2, "STUDENT", "[SCREEN INTERACTION] student - writing 4")]
    messages = CR.chat_messages(prefix, generated, "tutor", session_start=START)
    assert messages[-1] == _user("[SCREEN INTERACTION] student - writing 4")


def test_a_chat_ending_on_the_viewers_own_turn_raises():
    prefix = [_say(1, "STUDENT", "hi")]
    generated = [_say(2, "TUTOR", "hello")]
    with pytest.raises(ValueError, match="ends on its own turn"):
        CR.chat_messages(prefix, generated, "tutor", session_start=START)


# ---------------------------------------------------------------- reference


def test_reference_keeps_turn_lines_and_uses_xml_for_events():
    rows = [
        _event("[SCREEN INTERACTION]", "Tutor draws"),
        _say(3, "TUTOR", "[TUTOR] look"),
        _event("[PAUSE]", "4s"),
        _say(4, "STUDENT", "ok"),
    ]
    assert CR.reference_text(rows) == (
        '<screen_interaction actor="tutor">Tutor draws</screen_interaction>\n'
        "Turn 3. TUTOR: look\n"
        "<pause>4s</pause>\n"
        "Turn 4. STUDENT: ok"
    )
    assert CR.reference_text([]) == ""


# ---------------------------------------------------------------- back to flat


def _said(number, role, text):
    return {"turn_number": number, "role": role, "text": text}


def _flat(kind, body):
    return {"turn_number": None, "role": "", "type": kind, "text": f"{kind} {body}"}


def test_flat_rows_splits_an_element_into_its_own_unnumbered_row():
    text = (
        '<screen_interaction actor="student">Student writes "72"</screen_interaction>'
        "\nEighty minus eight is seventy-two."
    )
    assert CR.flat_rows([_said(345, "STUDENT", text)]) == [
        _flat("[SCREEN INTERACTION]", 'Student writes "72"'),
        _said(345, "STUDENT", "Eighty minus eight is seventy-two."),
    ]


def test_flat_rows_renumbers_dialogue_so_no_number_is_skipped():
    rows = [
        _said(10, "TUTOR", "Look."),
        _said(11, "STUDENT", "<pause> 4s </pause>"),  # no speech left
        _said(12, "TUTOR", "Before <screen_update>x</screen_update> after"),
        _said(13, "STUDENT", "ok"),
    ]
    assert CR.flat_rows(rows) == [
        _said(10, "TUTOR", "Look."),
        _flat("[PAUSE]", "4s"),
        _said(11, "TUTOR", "Before"),
        _flat("[SCREEN UPDATE]", "x"),
        _said(12, "TUTOR", "after"),
        _said(13, "STUDENT", "ok"),
    ]


def test_flat_rows_inverts_content_for_every_row_type():
    for kind in (
        "[SCREEN INTERACTION]",
        "[PAUSE]",
        "[SCREEN UPDATE]",
        "[PROBLEM CHANGE]",
    ):
        row = _event(kind, "Tutor clicks 3 < 5\nsecond line")
        (flat,) = CR.flat_rows([_said(1, "TUTOR", CR.content(row))])
        assert flat["text"] == row["text"]
        assert flat["turn_number"] is None and flat["type"] == kind
        assert excerpts.format_row(flat) == excerpts.format_row(row)


def test_flat_rows_leaves_other_text_alone():
    rows = [
        _said(5 + i, "TUTOR", text)
        for i, text in enumerate(
            ("3 < 5 and 7 > 2", "<b>bold</b>", "<pause>unclosed", " plain ", "")
        )
    ]
    assert CR.flat_rows(rows) == rows
    assert CR.flat_rows([]) == []
