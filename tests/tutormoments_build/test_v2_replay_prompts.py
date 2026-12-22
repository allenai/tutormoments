"""Tests for loading the replay prompt versions and filling their placeholders."""

from pathlib import Path

import pytest

import tutormoments_build
from tutormoments_build.v2.replays import replay_prompts as RP

CONTEXT = (
    "Year 4.\n\nLearning objective: Adding money.\n\nSession Content 1:\nslide text"
)
PERSONA = "Quiet; answers briefly."


@pytest.fixture(scope="module")
def tutor():
    return RP.load_tutor_prompts("1")


@pytest.fixture(scope="module")
def student():
    return RP.load_student_prompts("1")


def test_no_placeholder_survives_rendering(tutor, student):
    rendered = [
        RP.tutor_system_prompt(tutor, mode, CONTEXT) for mode in RP.TUTOR_MODES
    ] + [
        RP.student_system_prompt(
            student, student_context=CONTEXT, reference_transcript="", persona=PERSONA
        )
    ]
    for text in rendered:
        assert "[[" not in text
        assert "{student_context}" not in text
        assert "{shared_generation_instructions}" not in text


@pytest.mark.parametrize(
    "load, root",
    [
        (RP.load_tutor_prompts, RP.TUTOR_PROMPT_ROOT),
        (RP.load_student_prompts, RP.STUDENT_PROMPT_ROOT),
    ],
)
def test_the_highest_version_number_is_the_default(load, root):
    folders = (Path(tutormoments_build.__file__).parent / root).iterdir()
    versions = [int(folder.name) for folder in folders if folder.name.isdigit()]
    assert load().version == str(max(versions))


def test_v1s_oracle_tutor_is_not_offered(tutor):
    with pytest.raises(ValueError, match="unknown tutor mode"):
        RP.tutor_system_prompt(tutor, "oracle", CONTEXT)


def test_a_missing_version_names_the_available_ones():
    with pytest.raises(FileNotFoundError, match="versions available: 1"):
        RP.load_student_prompts("999")


def test_an_empty_context_leaves_no_placeholder_or_gap(tutor, student):
    rendered = [RP.tutor_system_prompt(tutor, mode, "") for mode in RP.TUTOR_MODES] + [
        RP.student_system_prompt(
            student, student_context="", reference_transcript="", persona=PERSONA
        )
    ]
    for text in rendered:
        assert "{student_context}" not in text
        assert "[[NEXT_CONVERSATION_INFORMATION_HERE]]" not in text
        assert "\n\n\n" not in text


def test_fill_context_drops_a_lone_placeholder_line_with_one_blank_after_it():
    text = "Goal.\n\n{c}\n\n## Next"
    assert RP.fill_context(text, "{c}", "") == "Goal.\n\n## Next"
    assert RP.fill_context(text, "{c}", "ctx") == "Goal.\n\nctx\n\n## Next"
    assert RP.fill_context("Inline: {c}.", "{c}", "") == "Inline: ."


# ---------------------------------------------------------------------------
# Version 2: chat format
# ---------------------------------------------------------------------------

REFERENCE = "Turn 9. STUDENT: is it 5?"
CHAT_PLACEHOLDERS = (
    "{student_context}",
    "{student_description}",
    "{reference_transcript}",
)


@pytest.fixture(scope="module")
def tutor2():
    return RP.load_tutor_prompts("2")


@pytest.fixture(scope="module")
def student2():
    return RP.load_student_prompts("2")


def test_the_version_sets_the_format(tutor, student, tutor2, student2):
    assert (tutor.format, student.format) == ("flat", "flat")
    assert (tutor2.format, student2.format) == ("chat", "chat")
    assert RP.prompt_format("10") == "chat"
    with pytest.raises(ValueError, match="not a number"):
        RP.prompt_format("draft")


def test_v2_loads_the_chat_files(tutor2, student2):
    assert set(tutor2.texts) == {*RP.TUTOR_MODES, "session_start", "awaiting_reply"}
    assert set(student2.texts) == {
        "oracle",
        "consistent",
        *RP.SITUATION_FILES,
        "empty_reference",
        "session_start",
    }
    assert tutor2.texts["session_start"] == "[Session start]"
    assert tutor2.texts["awaiting_reply"] == "[The student has not replied yet.]"


def test_learnlm_is_offered_in_both_versions(tutor, tutor2):
    for prompts in (tutor, tutor2):
        assert RP.tutor_system_prompt(prompts, "learnlm", CONTEXT)


def test_v2_student_prompt_fills_every_placeholder(student2):
    text = RP.student_system_prompt(
        student2,
        student_context=CONTEXT,
        reference_transcript=REFERENCE,
        persona=PERSONA,
    )
    for placeholder in CHAT_PLACEHOLDERS:
        assert placeholder not in text
    assert "[[" not in text
    assert CONTEXT in text and PERSONA in text and REFERENCE in text


def test_v2_student_prompt_without_a_reference_uses_empty_reference(student2):
    text = RP.student_system_prompt(
        student2, student_context=CONTEXT, reference_transcript="", persona=PERSONA
    )
    assert student2.texts["empty_reference"] in text


def test_v2_empty_context_leaves_no_placeholder_or_gap(tutor2, student2):
    rendered = [RP.tutor_system_prompt(tutor2, m, "") for m in RP.TUTOR_MODES] + [
        RP.student_system_prompt(
            student2,
            student_context="",
            reference_transcript=REFERENCE,
            persona=PERSONA,
        )
    ]
    for text in rendered:
        assert "{student_context}" not in text
        assert "\n\n\n" not in text


def test_role_prompt_refuses_chat_prompts(tutor2):
    with pytest.raises(ValueError, match="chat-format"):
        RP.role_prompt(tutor2, "system", "prefix", "")


# ---------------------------------------------------------------------------
# The consistent student
# ---------------------------------------------------------------------------

DESCRIPTION_HEADER = "Description of student behavior: \n"


def test_consistent_puts_the_situation_on_the_line_after_the_facets(student2):
    text = RP.consistent_system_prompt(
        student2,
        student_context=CONTEXT,
        facets=["Student guessed twice.", "Student is unsure."],
        situation_type="rigor_maj",
    )
    assert text.endswith(
        DESCRIPTION_HEADER
        + "- Student guessed twice.\n- Student is unsure.\n"
        + student2.texts["rigor_maj"]
    )
    # The consistent student isn't given the session's slides.
    assert CONTEXT not in text
    assert "{" not in text


def test_consistent_with_no_facets_shows_only_the_situation(student2):
    text = RP.consistent_system_prompt(
        student2, student_context="", facets=[], situation_type="scaffold_only"
    )
    assert text.endswith(DESCRIPTION_HEADER + student2.texts["scaffold_only"])
    assert "{" not in text and "\n\n\n" not in text


def test_each_situation_type_gets_its_own_statement(student2):
    statements = {student2.texts[s] for s in RP.SITUATION_FILES}
    assert len(statements) == len(RP.SITUATION_FILES)
    assert all(s.startswith("- ") for s in statements)


def test_fifty_fifty_gets_its_two_bullet_statement(student2):
    text = RP.consistent_system_prompt(
        student2, student_context="", facets=["A."], situation_type="fifty_fifty"
    )
    assert text.endswith("- A.\n" + student2.texts["fifty_fifty"])
    assert student2.texts["fifty_fifty"].count("\n- ") == 1


def test_consistent_refuses_a_moment_with_no_situation_type(student2):
    with pytest.raises(ValueError, match="no situation statement"):
        RP.consistent_system_prompt(
            student2, student_context="", facets=[], situation_type=None
        )


def test_consistent_is_chat_only(student):
    with pytest.raises(ValueError, match="chat-format only"):
        RP.consistent_system_prompt(
            student, student_context="", facets=[], situation_type="rigor_only"
        )
