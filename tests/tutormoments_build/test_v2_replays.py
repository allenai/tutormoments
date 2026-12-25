"""Tests for replays: what each side sees, the turn loop, records and output paths."""

import json
import threading
from types import SimpleNamespace

import pytest

from tutormoments.conversation import _parse_tutor_tokens, _split_messages
from tutormoments_build.v2.common import excerpts
from tutormoments_build.v2.replays import replay_data as RD
from tutormoments_build.v2.replays import replay_prompts as RP
from tutormoments_build.v2.replays import replays as R
from tutormoments_build.v2.scorer import classify_excerpts as C

RELEASE = {"build_id": "b1", "pinned": True, "files": {"benchmark/dev.jsonl": "0" * 64}}


@pytest.fixture(autouse=True)
def _release(monkeypatch):
    """CLI runs hash the release build's files, which the tests do not have."""
    monkeypatch.setattr(RD, "release_provenance", lambda *a, **k: RELEASE)


def _row(index, turn, role, text):
    return {"turn_index": index, "turn_number": turn, "role": role, "text": text}


ROWS = [
    _row(0, None, "", "[SCREEN UPDATE] board opens"),
    _row(1, 1, "TUTOR", "[TUTOR] hi there"),
    _row(2, None, "", "[PAUSE] 12 seconds"),
    _row(3, 2, "STUDENT", "hello"),  # cut row
    _row(4, None, "", "[SCREEN INTERACTION] tutor draws"),
    _row(5, 3, "TUTOR", "real post-cut tutor"),
    _row(6, 4, "STUDENT", "real post-cut student"),  # end row
    _row(7, 5, "TUTOR", "after the moment"),
]


def _problem(slide_id, objective, year):
    return {
        "slide_id": slide_id,
        "objective": objective,
        "year": year,
        "slide_text": f"text of slide {slide_id}",
    }


PROBLEMS = [
    _problem(11, "Adding money using the column method.", 4),
    _problem(12, "Adding money using the column method.", 4),
    _problem(20, "Subtracting money", 5),
]


def _moment(moment_id="m1", problems=(), rows=ROWS, cut_index=3, end_index=6):
    return RD.ReplayMoment(
        moment={
            "moment_id": moment_id,
            "source": "tutoring_provider_c" if problems else "tutoring_provider_a",
            "transcript_id": "t1",
            "start_turn": 1,
            "cut_turn": 2,
            "end_turn": 4,
            "labels": {"scaffolding_present": True},
            "situation_type": "scaffold_only",
        },
        conversation_id="c1",
        rows=rows,
        cut_index=cut_index,
        end_index=end_index,
        problems=list(problems),
    )


class ScriptedClient:
    """Returns the scripted texts in order; records every call."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []
        self._lock = threading.Lock()

    def generate(self, prompt, **kwargs):
        with self._lock:
            self.calls.append({"prompt": prompt, **kwargs})
            text = self.texts.pop(0)
        return SimpleNamespace(
            text=text, usage={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
        )

    def generate_chat(self, system, messages, **kwargs):
        with self._lock:
            # Copied: the caller rebuilds messages per call, but be safe.
            self.calls.append(
                {"system": system, "messages": [dict(m) for m in messages], **kwargs}
            )
            text = self.texts.pop(0)
        return SimpleNamespace(
            text=text, usage={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
        )


TUTOR_PROMPTS = RP.load_tutor_prompts("1")
STUDENT_PROMPTS = RP.load_student_prompts("1")


def _replay(moment, turns, tutor, student=None, persona="Quiet."):
    return R.replay(
        moment,
        turns=turns,
        tutor_client=tutor,
        tutor_thinking={"thinking_level": "high"},
        tutor_mode="plain",
        tutor_prompts=TUTOR_PROMPTS,
        student_client=student,
        student_thinking={"thinking_level": "low"},
        student_prompts=STUDENT_PROMPTS,
        persona=persona,
    )


# ---------------------------------------------------------------- what is seen


def test_transcript_so_far_stops_at_the_cut_row_with_enrichments():
    assert R.transcript_so_far(_moment()) == (
        "[SCREEN UPDATE] board opens\n"
        "Turn 1. TUTOR: hi there\n"
        "[PAUSE] 12 seconds\n"
        "Turn 2. STUDENT: hello"
    )


def test_reference_runs_from_after_the_cut_through_end_index():
    assert R.reference_transcript(_moment()) == (
        "[SCREEN INTERACTION] tutor draws\n"
        "Turn 3. TUTOR: real post-cut tutor\n"
        "Turn 4. STUDENT: real post-cut student"
    )
    assert R.reference_transcript(_moment(end_index=3)) == ""


def test_provider_c_context_lists_each_objective_with_its_slides_in_order():
    assert R.student_context(_moment(problems=PROBLEMS)) == (
        "Years 4-5.\n"
        "\n"
        "Learning objective: Adding money using the column method.\n"
        "\n"
        "Session Content 1:\n"
        "text of slide 11\n"
        "\n"
        "Session Content 2:\n"
        "text of slide 12\n"
        "\n"
        "Learning objective: Subtracting money\n"
        "\n"
        "Session Content 1:\n"
        "text of slide 20"
    )
    one_year = [_problem(1, "Fractions", 3)]
    assert R.student_context(_moment(problems=one_year)).startswith("Year 3.\n")
    no_year = [_problem(1, "Fractions", None)]
    assert R.student_context(_moment(problems=no_year)).startswith(
        "Learning objective: Fractions\n"
    )


def test_non_consecutive_years_are_listed_not_ranged():
    problems = [_problem(1, "a", 3), _problem(2, "b", 5)]
    assert R.student_context(_moment(problems=problems)).startswith("Years 3, 5.\n")


def _transcript(*problems):
    return json.dumps({"transcript_id": "t", "problems": list(problems)}) + "\n"


def test_slide_text_is_joined_on_slide_id_and_a_missing_slide_stops_the_load(
    tmp_path,
):
    """Slide text comes from the `problems` of provider C's release transcripts."""
    path = tmp_path / "tutoring_provider_c.jsonl"
    path.write_text(
        _transcript({"slide_id": 11, "problem_text": " the slide "}, {"slide_id": 12})
        # The same slide in another session: listed again, same text.
        + _transcript({"slide_id": 11, "problem_text": " the slide "})
    )
    slides = RD.load_slides(str(path))
    problems = [{"slide_id": 11, "objective": "a", "year": 3}]
    assert RD.with_slide_text("m", problems, slides)[0]["slide_text"] == "the slide"
    for missing in (12, 99):  # empty text, and not in the file at all
        with pytest.raises(ValueError, match=f"slide {missing}"):
            RD.with_slide_text("m", [{"slide_id": missing}], slides)


def test_a_slide_with_two_different_texts_stops_the_load(tmp_path):
    path = tmp_path / "tutoring_provider_c.jsonl"
    path.write_text(
        _transcript({"slide_id": 11, "problem_text": "one"})
        + _transcript({"slide_id": 11, "problem_text": "two"})
    )
    with pytest.raises(ValueError, match="slide 11 has two different texts"):
        RD.load_slides(str(path))


def test_provider_a_gets_no_context():
    assert R.student_context(_moment()) == ""


def test_tutor_prompt_holds_context_and_transcript_but_no_cut_marker():
    tutor = ScriptedClient("ok")
    _replay(_moment(problems=PROBLEMS), 1, tutor)
    head = tutor.calls[0]["cacheable_prefix"]

    assert R.student_context(_moment(problems=PROBLEMS)) in head
    assert "text of slide 20" in head
    assert head.endswith(R.transcript_so_far(_moment()))
    assert excerpts.CUT_POINT not in head + tutor.calls[0]["prompt"]
    assert "real post-cut" not in head  # the tutor never sees the reference


# ---------------------------------------------------------------- the loop


def test_v1_turn_parsing_is_reproduced():
    for text in ["a [NEW_MESSAGE] b", "a [NEXT] b [END]", "x [PROBLEM_CHANGE]", " "]:
        assert R.parse_tutor_tokens(text) == _parse_tutor_tokens(text)
        assert R.split_messages(text) == _split_messages(text)


def test_n1_is_one_tutor_turn_and_no_student_call():
    tutor = ScriptedClient("first [NEW_MESSAGE] second")
    result = _replay(_moment(), 1, tutor, student=None, persona=None)

    assert [
        (r["turn_number"], r["role"], r["text"]) for r in result["generated_rows"]
    ] == [
        (3, "TUTOR", "first"),
        (4, "TUTOR", "second"),
    ]
    assert result["ended_via"] == "TURNS" and not result["ended_early"]
    assert [c["role"] for c in result["calls"]] == ["tutor"]
    assert tutor.calls[0]["max_tokens"] == 0


def test_n_controls_tutor_turns_and_ends_on_a_tutor_turn():
    tutor = ScriptedClient("t1", "t2", "t3")
    student = ScriptedClient("s1 [NEW_MESSAGE] s1b", "s2")
    result = _replay(_moment(), 3, tutor, student)

    assert [c["role"] for c in result["calls"]] == [
        "tutor",
        "student",
        "tutor",
        "student",
        "tutor",
    ]
    rows = result["generated_rows"]
    assert [r["text"] for r in rows] == ["t1", "s1", "s1b", "t2", "s2", "t3"]
    assert [r["turn_number"] for r in rows] == [3, 4, 5, 6, 7, 8]
    assert rows[-1]["role"] == "TUTOR"
    assert result["tutor_turns"] == 3
    # Generated turns go in the tail of later calls, not the cached head.
    assert "Turn 5. STUDENT: s1b" in tutor.calls[2]["prompt"]
    assert all(
        c["cacheable_prefix"] == tutor.calls[0]["cacheable_prefix"] for c in tutor.calls
    )
    assert result["usage"]["tutor"]["total_tokens"] == 21
    assert result["usage"]["student"]["total_tokens"] == 14


def test_student_prompt_carries_persona_and_reference():
    tutor = ScriptedClient("t1", "t2")
    student = ScriptedClient("s1")
    _replay(_moment(), 2, tutor, student, persona="A very particular persona.")
    head = student.calls[0]["cacheable_prefix"]

    assert "A very particular persona." in head
    assert "Turn 4. STUDENT: real post-cut student" in head
    assert "after the moment" not in head  # past end_index


def test_empty_reference_uses_the_fallback():
    student = ScriptedClient("s1")
    _replay(_moment(end_index=3), 2, ScriptedClient("t1", "t2"), student)
    assert (
        STUDENT_PROMPTS.texts["empty_reference"] in student.calls[0]["cacheable_prefix"]
    )


def test_a_blank_reply_is_asked_for_again():
    tutor = ScriptedClient("", "t1", "t2")
    student = ScriptedClient("\n", "[NEW_MESSAGE]", "s1")
    result = _replay(_moment(), 2, tutor, student)
    assert [r["text"] for r in result["generated_rows"]] == ["t1", "s1", "t2"]
    # The retry sends the same request.
    assert tutor.calls[0] == tutor.calls[1]
    # One call per turn, so blanks do not use up tutor turns; every attempt is costed.
    assert [c["role"] for c in result["calls"]] == ["tutor", "student", "tutor"]
    assert [len(c.get("blank_attempts", [])) for c in result["calls"]] == [1, 2, 0]
    assert result["tutor_turns"] == 2
    assert result["usage"]["tutor"]["total_tokens"] == 21
    assert result["usage"]["student"]["total_tokens"] == 21


def test_a_reply_still_blank_after_the_last_attempt_is_an_ellipsis():
    blanks = [""] * R.BLANK_REPLY_ATTEMPTS
    tutor, student = ScriptedClient(*blanks, "t2"), ScriptedClient(*blanks)
    result = _replay(_moment(), 2, tutor, student)
    assert [r["text"] for r in result["generated_rows"]] == ["...", "...", "t2"]
    assert len(student.calls) == R.BLANK_REPLY_ATTEMPTS


def test_a_bare_end_token_is_not_a_blank_reply():
    tutor = ScriptedClient("[END]")
    result = _replay(_moment(), 3, tutor, ScriptedClient())
    assert result["ended_via"] == "END"
    assert len(tutor.calls) == 1


def test_end_token_stops_the_replay_early():
    student = ScriptedClient()
    result = _replay(_moment(), 3, ScriptedClient("bye [END]"), student)

    assert [r["text"] for r in result["generated_rows"]] == ["bye"]
    assert result["ended_via"] == "END" and result["ended_early"]
    assert student.calls == []


def test_a_student_turn_without_a_persona_raises():
    with pytest.raises(ValueError, match="no persona"):
        _replay(_moment(), 2, ScriptedClient("t1"), ScriptedClient("s1"), persona=None)


# ---------------------------------------------------------------- records


def _record(turns=2):
    result = _replay(_moment(), turns, ScriptedClient("t1", "t2"), ScriptedClient("s1"))
    settings = {"tutor": {"arm": "a"}, "student": {}, "turns": turns}
    return R.build_record(_moment(), result, settings)


def test_record_excerpt_is_a_human_excerpt_with_generated_rows():
    record = _record()
    excerpt = C.excerpt_at(record, excerpts.FULL_KEY)

    assert excerpt == (
        R.transcript_so_far(_moment())
        + f"\n{excerpts.CUT_POINT}\n"
        + "Turn 3. TUTOR: t1\nTurn 4. STUDENT: s1\nTurn 5. TUTOR: t2"
    )
    assert "real post-cut" not in excerpt
    assert C.has_post_cut_content(record)
    assert record["labels"] == {"scaffolding_present": True}
    assert record["situation_type"] == "scaffold_only"
    assert record["student_context"] == R.NO_CONTEXT
    assert "split" not in record


def test_replay_lead_up_matches_the_human_excerpt_at_every_width():
    moment = _moment()
    bounds = {"start_index": 1, "cut_index": 3, "end_index": 6}
    record = _record()
    assert set(record["excerpts"]) == {
        excerpts.width_key(w) for w in excerpts.DEFAULT_CONTEXT_WIDTHS
    }
    for width in (*excerpts.DEFAULT_CONTEXT_WIDTHS, 1):
        human, human_first = excerpts.render_excerpt(ROWS, bounds, context_turns=width)
        replay, first = R.replay_excerpt(moment, record["generated_rows"], width)
        cut = f"{excerpts.CUT_POINT}\n"
        assert replay.split(cut)[0] == human.split(cut)[0]
        assert first == human_first
    # A window shorter than the lead-up starts on a dialogue turn, like the human
    # excerpts.
    assert R.replay_excerpt(moment, [], 1)[0].startswith("Turn 1. TUTOR: hi there")


def test_output_path_names_every_setting():
    settings = {
        "tutor": {"arm": "gemini-4-carbon", "prompt": "plain", "prompt_version": "1"},
        "student": {"model": "gemini-4-carbon", "prompt_version": "1"},
        "turns": 1,
    }
    assert R.replay_path("out", settings) == (
        "out/gemini-4-carbon/plain_v1/n1/student-gemini-4-carbon_sp1.jsonl"
    )


def test_dry_run_makes_no_call(monkeypatch, tmp_path, capsys):
    import tutormoments.client

    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_moment()], {}))
    monkeypatch.setattr(
        tutormoments.client,
        "get_client",
        lambda *a, **k: pytest.fail("dry run must not build a client"),
    )
    args = ["--tutor", "gemini-4-carbon", "--dry-run", "--out-dir", str(tmp_path)]
    assert R.main(args) == 0
    out = capsys.readouterr().out
    assert "to replay: 1" in out
    newest = RP.load_student_prompts().version
    assert "gemini-4-carbon/plain_v2/n3/" in out
    assert f"student-gemini-4-carbon_consistent_sp{newest}.jsonl" in out


def test_missing_personas_stop_a_multi_turn_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_moment()], {}))
    code = R.main(
        [
            "--tutor",
            "gemini-4-carbon",
            "--turns",
            "2",
            "--student-prompt",
            "oracle",
            "--dry-run",
            "--traits",
            str(tmp_path / "none.jsonl"),
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 1
    assert "no persona" in capsys.readouterr().err


def test_a_failed_moment_makes_the_run_exit_nonzero(monkeypatch, tmp_path, capsys):
    import tutormoments.client

    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_moment()], {}))
    monkeypatch.setattr(tutormoments.client, "get_client", lambda *a, **k: object())

    def boom(*a, **k):
        raise RuntimeError("provider down")

    monkeypatch.setattr(R, "replay", boom)
    argv = ["--tutor", "gemini-4-carbon", "--out-dir", str(tmp_path)]
    assert R.main(argv) == 1
    assert "1 moment(s) failed" in capsys.readouterr().err


def test_rerunning_a_sample_finishes_the_same_moments(monkeypatch, tmp_path):
    import dataclasses

    import tutormoments.client

    base = _moment()
    moments = [
        dataclasses.replace(base, moment={**base.moment, "moment_id": f"m{i}"})
        for i in range(30)
    ]
    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: (moments, {}))
    monkeypatch.setattr(tutormoments.client, "get_client", lambda *a, **k: object())
    result = _replay(base, 1, ScriptedClient("t1"))
    down = set()
    replayed = []

    def fake(moment, **k):
        if moment.moment_id in down:
            raise RuntimeError("provider down")
        replayed.append(moment.moment_id)
        return result

    monkeypatch.setattr(R, "replay", fake)
    argv = ["--tutor", "gemini-4-carbon", "--sample", "10"]

    assert R.main([*argv, "--out-dir", str(tmp_path / "whole")]) == 0
    sample = set(replayed)
    assert len(sample) == 10

    replayed.clear()
    down.update(sorted(sample)[:4])
    stopped = [*argv, "--out-dir", str(tmp_path / "stopped")]
    assert R.main(stopped) == 1
    down.clear()
    assert R.main(stopped) == 0
    assert sorted(replayed) == sorted(sample)
    # A finished sample has nothing left to do.
    assert R.main(stopped) == 0
    assert len(replayed) == 10


def test_a_written_replay_records_the_release_build(monkeypatch, tmp_path):
    import tutormoments.client

    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_moment()], {}))
    monkeypatch.setattr(tutormoments.client, "get_client", lambda *a, **k: object())
    result = _replay(_moment(), 1, ScriptedClient("t1"))
    monkeypatch.setattr(R, "replay", lambda moment, **k: result)
    assert R.main(["--tutor", "gemini-4-carbon", "--out-dir", str(tmp_path)]) == 0
    [path] = tmp_path.rglob("*.jsonl")
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    assert record["release"] == RELEASE


# ---------------------------------------------------------------- personas and builds


def _personas(tmp_path, build_id, persona="Quiet."):
    record = {
        "moment_id": "m1",
        "persona": persona,
        "generator_model": "gemini-4-carbon",
        "thinking": {"thinking_level": "high"},
        "trait_mode": "joined-3",
        "generated_at": "2026-01-01T00:00:00",
    }
    if build_id is not None:
        record["release"] = {"build_id": build_id}
    path = tmp_path / "traits.jsonl"
    path.write_text(json.dumps(record) + "\n")
    return str(path)


def _two_turn_run(monkeypatch, tmp_path, traits_path, *extra):
    import tutormoments.client

    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_moment()], {}))
    monkeypatch.setattr(tutormoments.client, "get_client", lambda *a, **k: object())
    result = _replay(_moment(), 2, ScriptedClient("t1", "t2"), ScriptedClient("s1"))
    monkeypatch.setattr(R, "replay", lambda moment, **k: result)
    argv = [
        "--tutor", "gemini-4-carbon",
        "--turns", "2",
        "--student-prompt", "oracle",
        "--traits", traits_path,
        "--out-dir", str(tmp_path / "out"),
        *extra,
    ]  # fmt: skip
    return R.main(argv)


def test_a_replay_records_the_persona_it_used(monkeypatch, tmp_path):
    import hashlib

    traits_path = _personas(tmp_path, "b1")
    assert _two_turn_run(monkeypatch, tmp_path, traits_path) == 0
    [path] = (tmp_path / "out").rglob("*.jsonl")
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    assert record["persona"] == {
        "sha256": hashlib.sha256(b"Quiet.").hexdigest(),
        "generator_model": "gemini-4-carbon",
        "thinking": {"thinking_level": "high"},
        "trait_mode": "joined-3",
        "generated_at": "2026-01-01T00:00:00",
        "build_id": "b1",
    }


def test_a_one_turn_replay_records_no_persona(monkeypatch, tmp_path):
    import tutormoments.client

    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_moment()], {}))
    monkeypatch.setattr(tutormoments.client, "get_client", lambda *a, **k: object())
    result = _replay(_moment(), 1, ScriptedClient("t1"))
    monkeypatch.setattr(R, "replay", lambda moment, **k: result)
    assert R.main(["--tutor", "gemini-4-carbon", "--out-dir", str(tmp_path)]) == 0
    [path] = tmp_path.rglob("*.jsonl")
    assert json.loads(path.read_text())["persona"] is None


def test_a_persona_from_another_build_stops_the_run(monkeypatch, tmp_path, capsys):
    traits_path = _personas(tmp_path, "b0")
    assert _two_turn_run(monkeypatch, tmp_path, traits_path) == 1
    assert "release build other than b1" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_persona_naming_no_build_is_used_with_a_warning(
    monkeypatch, tmp_path, caplog
):
    traits_path = _personas(tmp_path, None)
    assert _two_turn_run(monkeypatch, tmp_path, traits_path) == 0
    assert "name no release build" in caplog.text


def test_dry_run_shows_a_file_from_another_build(monkeypatch, tmp_path, capsys):
    traits_path = _personas(tmp_path, "b1")
    assert _two_turn_run(monkeypatch, tmp_path, traits_path) == 0
    [path] = (tmp_path / "out").rglob("*.jsonl")
    record = json.loads(path.read_text())
    record["moment_id"] = "other"
    record["release"] = {"build_id": "b0"}
    path.write_text(json.dumps(record) + "\n")
    assert _two_turn_run(monkeypatch, tmp_path, traits_path, "--dry-run") == 1
    assert "holds records from release build(s) b0" in capsys.readouterr().err


# ---------------------------------------------------------------- chat format


def _typed(index, kind, text):
    return {
        "turn_index": index,
        "turn_number": None,
        "role": "",
        "text": f"{kind} {text}",
        "type": kind,
    }


# As ROWS, with the `type` field real non-dialogue rows carry.
CHAT_ROWS = [
    _typed(0, "[SCREEN UPDATE]", "board opens"),
    _row(1, 1, "TUTOR", "[TUTOR] hi there"),
    _typed(2, "[PAUSE]", "12 seconds"),
    _row(3, 2, "STUDENT", "hello"),  # cut row
    _typed(4, "[SCREEN INTERACTION]", "tutor draws"),
    _row(5, 3, "TUTOR", "real post-cut tutor"),
    _row(6, 4, "STUDENT", "real post-cut student"),
    _row(7, 5, "TUTOR", "after the moment"),
]
CHAT_TUTOR = RP.load_tutor_prompts("2")
CHAT_STUDENT = RP.load_student_prompts("2")


def _chat_moment(cut_index=3, end_index=6):
    return _moment(rows=CHAT_ROWS, cut_index=cut_index, end_index=end_index)


def _chat_replay(moment, turns, tutor, student=None, persona="Quiet."):
    return R.replay(
        moment,
        turns=turns,
        tutor_client=tutor,
        tutor_thinking={"thinking_level": "high"},
        tutor_mode="plain",
        tutor_prompts=CHAT_TUTOR,
        student_client=student,
        student_thinking={"thinking_level": "low"},
        student_prompts=CHAT_STUDENT,
        persona=persona,
    )


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


def test_chat_tutor_call_sends_system_prompt_and_turns():
    tutor = ScriptedClient("t1")
    _chat_replay(_chat_moment(), 1, tutor)
    (call,) = tutor.calls
    assert call["system"] == RP.tutor_system_prompt(CHAT_TUTOR, "plain", "")
    assert call["messages"] == [
        _user("<screen_update>board opens</screen_update>"),
        _assistant("hi there"),
        _user("<pause>12 seconds</pause>\nhello"),
    ]
    # The whole prefix is cached; the benchmark never caps output.
    assert call["cache_through"] == 2
    assert call["max_tokens"] == 0
    assert call["stream"] is True
    assert call["thinking"] == {"thinking_level": "high"}
    assert "prompt" not in call  # no flat prompt


def test_every_call_allows_time_for_long_reasoning():
    for run, moment in ((_replay, _moment()), (_chat_replay, _chat_moment())):
        tutor, student = ScriptedClient("t1", "t2"), ScriptedClient("s1")
        run(moment, 2, tutor, student)
        calls = tutor.calls + student.calls
        assert [c["timeout"] for c in calls] == [R.CALL_TIMEOUT] * 3


def test_chat_turns_follow_the_prefix_with_roles_flipped_for_the_student():
    tutor = ScriptedClient("t1", "t2")
    student = ScriptedClient("s1 [NEW_MESSAGE] s1b")
    result = _chat_replay(_chat_moment(), 2, tutor, student)

    assert [r["text"] for r in result["generated_rows"]] == ["t1", "s1", "s1b", "t2"]
    # Tutor, second call: its own turn is assistant, the student's is user.
    assert tutor.calls[1]["messages"][3:] == [
        _assistant("t1"),
        _user("s1\n[NEW_MESSAGE]\ns1b"),
    ]
    assert tutor.calls[1]["cache_through"] == tutor.calls[0]["cache_through"] == 2
    # Student: the tutor is user, its own line is assistant.
    (call,) = student.calls
    assert call["messages"] == [
        _user(
            "<screen_update>board opens</screen_update>\nhi there\n"
            "<pause>12 seconds</pause>"
        ),
        _assistant("hello"),
        _user("t1"),
    ]
    assert call["cache_through"] == 1
    assert call["max_tokens"] == 0


def test_chat_student_system_prompt_has_an_xml_reference():
    student = ScriptedClient("s1")
    _chat_replay(_chat_moment(), 2, ScriptedClient("t1", "t2"), student)
    system = student.calls[0]["system"]
    assert (
        '<screen_interaction actor="tutor">tutor draws</screen_interaction>' in system
    )
    assert "Turn 3. TUTOR: real post-cut tutor" in system
    assert "Quiet." in system
    assert "{reference_transcript}" not in system


def test_chat_cut_after_a_tutor_line():
    # The cut row is the tutor's: the tutor is told the student hasn't replied,
    # and that note stays in place on later calls.
    tutor = ScriptedClient("t1", "t2")
    student = ScriptedClient("s1")
    _chat_replay(_chat_moment(cut_index=5, end_index=6), 2, tutor, student)

    awaiting = _user(CHAT_TUTOR.texts["awaiting_reply"])
    first, second = (c["messages"] for c in tutor.calls)
    assert first[-1] == awaiting
    assert second[len(first) - 1] == awaiting
    assert second[len(first) :] == [_assistant("t1"), _user("s1")]
    assert tutor.calls[1]["cache_through"] == len(first) - 1

    # Student: the real tutor line and the generated one share a user message,
    # so the breakpoint sits one message earlier.
    (call,) = student.calls
    assert call["messages"][-1] == _user(
        '<screen_interaction actor="tutor">tutor draws</screen_interaction>\n'
        "real post-cut tutor\n[NEW_MESSAGE]\nt1"
    )
    assert call["cache_through"] == len(call["messages"]) - 2


def test_cache_through_is_none_when_no_prefix_message_is_stable():
    stable = [_user("a")]
    assert R.cache_through(stable, [_user("a\nb")]) is None
    assert R.cache_through(stable, [_user("a"), _assistant("x")]) == 0


def test_a_run_never_mixes_flat_and_chat_prompts():
    with pytest.raises(ValueError, match="same format"):
        R.replay(
            _chat_moment(),
            turns=1,
            tutor_client=ScriptedClient("t1"),
            tutor_thinking={},
            tutor_mode="plain",
            tutor_prompts=CHAT_TUTOR,
            student_client=None,
            student_thinking={},
            student_prompts=STUDENT_PROMPTS,
            persona=None,
        )


def test_mixed_formats_stop_the_cli_before_any_call(monkeypatch, capsys):
    import tutormoments.client

    monkeypatch.setattr(
        tutormoments.client,
        "get_client",
        lambda *a, **k: pytest.fail("must fail before building a client"),
    )
    code = R.main(
        [
            "--tutor",
            "gemini-4-carbon",
            "--tutor-prompt-version",
            "2",
            "--student-prompt-version",
            "1",
            "--dry-run",
        ]
    )
    assert code == 2
    assert "same format" in capsys.readouterr().err


@pytest.mark.parametrize("version,fmt", [("1", "flat"), ("2", "chat")])
def test_settings_record_the_format(version, fmt):
    arm = SimpleNamespace(name="a", model="m", thinking={})
    student = SimpleNamespace(model="s", thinking={})
    settings = R.settings_for(
        arm,
        "plain",
        RP.load_tutor_prompts(version),
        student,
        RP.load_student_prompts(version),
        1,
    )
    assert settings["format"] == fmt


def test_learnlm_is_a_tutor_prompt_choice():
    args = R.build_parser().parse_args(["--tutor", "x", "--tutor-prompt", "learnlm"])
    assert args.tutor_prompt == "learnlm"


def test_show_prompt_prints_each_chat_message_with_its_role(monkeypatch, capsys):
    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_chat_moment()], {}))
    assert R.main(["--tutor", "gemini-4-carbon", "--show-prompt", "m1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("=== system ===\n")
    assert "\n=== assistant ===\nhi there\n" in out
    assert out.rstrip().endswith("=== user ===\n<pause>12 seconds</pause>\nhello")


def test_a_chat_replays_scorer_excerpt_is_flat():
    # The scorer and taxonomy read record["excerpts"]: the flat text, whatever
    # format the tutor and student saw.
    moment = _chat_moment()
    result = _chat_replay(moment, 2, ScriptedClient("t1", "t2"), ScriptedClient("s1"))
    record = R.build_record(moment, result, {"format": "chat"}, RELEASE)
    excerpt = record["excerpts"][excerpts.FULL_KEY]["excerpt"]
    assert excerpt == (
        "[SCREEN UPDATE] board opens\n"
        "Turn 1. TUTOR: hi there\n"
        "[PAUSE] 12 seconds\n"
        "Turn 2. STUDENT: hello\n"
        f"{excerpts.CUT_POINT}\n"
        "Turn 3. TUTOR: t1\n"
        "Turn 4. STUDENT: s1\n"
        "Turn 5. TUTOR: t2"
    )
    assert "<pause>" not in excerpt and "<screen_update>" not in excerpt


def test_xml_a_model_writes_is_flat_in_the_excerpt_but_kept_in_the_rows():
    moment = _chat_moment()
    xml = '<screen_interaction actor="student">Student writes 4</screen_interaction>'
    result = _chat_replay(moment, 2, ScriptedClient("t1", "t2"), ScriptedClient(xml))
    assert result["generated_rows"][1]["text"] == xml  # the model's own text

    record = R.build_record(moment, result, {"format": "chat"}, RELEASE)
    excerpt = record["excerpts"][excerpts.FULL_KEY]["excerpt"]
    # Its own unnumbered row, as in a human transcript; the tutor's next line
    # takes the number the student's row had.
    assert excerpt.endswith(
        f"{excerpts.CUT_POINT}\n"
        "Turn 3. TUTOR: t1\n"
        "[SCREEN INTERACTION] Student writes 4\n"
        "Turn 4. TUTOR: t2"
    )
    assert "<screen_interaction" not in excerpt
    assert record["generated_rows"][1]["text"] == xml

    # Flat-format records keep the model's XML as written.
    flat = R.build_record(moment, result, {"format": "flat"}, RELEASE)
    assert xml in flat["excerpts"][excerpts.FULL_KEY]["excerpt"]


# ---------------------------------------------------------------- the consistent student


def test_consistent_student_needs_facets_not_a_persona():
    student = ScriptedClient("s1")
    R.replay(
        _chat_moment(),
        turns=2,
        tutor_client=ScriptedClient("t1", "t2"),
        tutor_thinking={},
        tutor_mode="plain",
        tutor_prompts=CHAT_TUTOR,
        student_client=student,
        student_thinking={},
        student_prompts=CHAT_STUDENT,
        persona=None,
        student_mode="consistent",
        facets=["Student is unsure."],
    )
    system = student.calls[0]["system"]
    assert "- Student is unsure.\n" + CHAT_STUDENT.texts["scaffold_only"] in system
    # No reference transcript: the consistent student never sees the real future.
    assert "real post-cut tutor" not in system


def test_consistent_output_path_is_tagged_and_oracle_is_unchanged():
    settings = {
        "tutor": {"arm": "a", "prompt": "plain", "prompt_version": "2"},
        "student": {"model": "s", "prompt": "consistent", "prompt_version": "2"},
        "turns": 3,
    }
    assert R.replay_path("out", settings) == (
        "out/a/plain_v2/n3/student-s_consistent_sp2.jsonl"
    )
    settings["student"]["prompt"] = "oracle"
    assert R.replay_path("out", settings).endswith("student-s_sp2.jsonl")


def _states(tmp_path, facets=("Student is unsure.",)):
    record = {"moment_id": "m1", "facets": list(facets)}
    path = tmp_path / "state.jsonl"
    path.write_text(json.dumps(record) + "\n")
    return str(path)


def _consistent_run(monkeypatch, tmp_path, state_path, moment=None, *extra):
    import tutormoments.client

    moment = moment or _chat_moment()
    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([moment], {}))
    monkeypatch.setattr(tutormoments.client, "get_client", lambda *a, **k: object())
    result = _chat_replay(moment, 2, ScriptedClient("t1", "t2"), ScriptedClient("s1"))
    seen = {}

    def fake_replay(moment, **kwargs):
        seen.update(kwargs)
        return result

    monkeypatch.setattr(R, "replay", fake_replay)
    argv = [
        "--tutor", "gemini-4-carbon",
        "--turns", "2",
        "--student-prompt", "consistent",
        "--student-state", state_path,
        "--traits", str(tmp_path / "no_traits.jsonl"),
        "--out-dir", str(tmp_path / "out"),
        *extra,
    ]  # fmt: skip
    return R.main(argv), seen


# Version 3's prompt has a {descriptions} slot; version 4's doesn't.
WITH_FACETS = ("--student-prompt-version", "3")
WITHOUT_FACETS = ("--student-prompt-version", "4")


def test_a_consistent_run_without_the_slot_needs_no_facets(monkeypatch, tmp_path):
    no_file = str(tmp_path / "no_state.jsonl")
    code, seen = _consistent_run(monkeypatch, tmp_path, no_file, None, *WITHOUT_FACETS)
    assert code == 0
    assert seen["facets"] is None
    [path] = (tmp_path / "out").rglob("*.jsonl")
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    assert record["settings"]["student"]["prompt"] == "consistent"
    assert record["student_state"] is None


def test_a_consistent_replay_without_the_slot_runs_with_no_facets():
    prompts = RP.load_student_prompts("4")
    student = ScriptedClient("s1")
    R.replay(
        _chat_moment(),
        turns=2,
        tutor_client=ScriptedClient("t1", "t2"),
        tutor_thinking={},
        tutor_mode="plain",
        tutor_prompts=CHAT_TUTOR,
        student_client=student,
        student_thinking={},
        student_prompts=prompts,
        persona=None,
        student_mode="consistent",
    )
    system = student.calls[0]["system"]
    assert prompts.texts["scaffold_only"] in system
    assert "{descriptions}" not in system


def test_a_consistent_run_passes_facets_and_records_them(monkeypatch, tmp_path):
    code, seen = _consistent_run(
        monkeypatch, tmp_path, _states(tmp_path), None, *WITH_FACETS
    )
    assert code == 0
    assert seen["student_mode"] == "consistent"
    assert seen["facets"] == ["Student is unsure."]
    assert seen["persona"] is None
    [path] = (tmp_path / "out").rglob("*.jsonl")
    assert path.name.endswith("_consistent_sp3.jsonl")
    [record] = [json.loads(line) for line in path.read_text().splitlines()]
    assert record["settings"]["student"]["prompt"] == "consistent"
    assert record["student_state"]["facets"] == ["Student is unsure."]
    assert record["student_state"]["source_file"]
    assert record["persona"] is None


def test_missing_facets_stop_a_consistent_run(monkeypatch, tmp_path, capsys):
    path = tmp_path / "state.jsonl"
    path.write_text(json.dumps({"moment_id": "other", "facets": []}) + "\n")
    code, _ = _consistent_run(
        monkeypatch, tmp_path, str(path), None, *WITH_FACETS, "--dry-run"
    )
    assert code == 1
    assert "no student-state facets" in capsys.readouterr().err


def test_a_moment_with_no_situation_stops_a_consistent_run(
    monkeypatch, tmp_path, capsys
):
    moment = _chat_moment()
    moment.moment["situation_type"] = None
    code, _ = _consistent_run(
        monkeypatch, tmp_path, _states(tmp_path), moment, "--dry-run"
    )
    assert code == 1
    assert "no situation statement" in capsys.readouterr().err


def test_consistent_refuses_flat_prompts_before_any_call(monkeypatch, capsys):
    argv = [
        "--tutor", "gemini-4-carbon",
        "--tutor-prompt-version", "1",
        "--student-prompt-version", "1",
        "--student-prompt", "consistent",
        "--dry-run",
    ]  # fmt: skip
    assert R.main(argv) == 2
    assert "chat-format only" in capsys.readouterr().err


# ---------------------------------------------------------------- the finetuned student


class FakeFinetuned:
    """Stands in for FinetunedStudent; records the turns it is given."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.seen = []

    def next_turn(self, turns):
        from tutormoments_build.v2.replays.finetuned_student import Reply

        self.seen.append(list(turns))
        return Reply(
            self.texts.pop(0), ["Five Five Five Five Five"], {"input_tokens": 9}
        )


def test_finetuned_student_gets_plain_turns_with_flattened_screen_xml():
    student = FakeFinetuned("um, nine?")
    tutor = ScriptedClient(
        '<screen_interaction actor="tutor">draws</screen_interaction>\nhow many?', "t2"
    )
    result = R.replay(
        _chat_moment(),
        turns=2,
        tutor_client=tutor,
        tutor_thinking={},
        tutor_mode="plain",
        tutor_prompts=CHAT_TUTOR,
        student_client=student,
        student_thinking=None,
        student_prompts=CHAT_STUDENT,
        persona=None,
        student_mode="finetuned",
    )
    (turns,) = student.seen
    assert turns[-2:] == [
        ("Note", "[SCREEN INTERACTION] draws"),
        ("Tutor", "how many?"),
    ]
    assert ("Student", "hello") in turns  # the real student's turn before the cut
    assert [r["text"] for r in result["generated_rows"] if r["role"] == "STUDENT"] == [
        "um, nine?"
    ]
    (call,) = [c for c in result["calls"] if c["role"] == "student"]
    assert call["rejected"] == ["Five Five Five Five Five"]
    assert result["usage"]["student"]["input_tokens"] == 9


def test_a_finetuned_reply_is_one_turn_even_with_a_delimiter():
    result = R.replay(
        _chat_moment(),
        turns=2,
        tutor_client=ScriptedClient("t1", "t2"),
        tutor_thinking={},
        tutor_mode="plain",
        tutor_prompts=CHAT_TUTOR,
        student_client=FakeFinetuned("four [NEW_MESSAGE] no, five"),
        student_thinking=None,
        student_prompts=CHAT_STUDENT,
        persona=None,
        student_mode="finetuned",
    )
    student_rows = [r for r in result["generated_rows"] if r["role"] == "STUDENT"]
    assert [r["text"] for r in student_rows] == ["four [NEW_MESSAGE] no, five"]


def test_finetuned_settings_name_the_model_and_its_own_path():
    from tutormoments_build.v2.replays import finetuned_student

    arm = SimpleNamespace(name="a", model="m", thinking={})
    student = SimpleNamespace(model="gemini-4-carbon", thinking={})
    fs = finetuned_student.load_settings()
    settings = R.settings_for(
        arm, "plain", CHAT_TUTOR, student, CHAT_STUDENT, 3, "finetuned", fs
    )
    assert settings["student"]["repository"] == "tutormoments-sim/qwen3-8b-next-turn-v2"
    assert settings["student"]["revision"] == fs["revision"]
    assert R.replay_path("out", settings) == (
        "out/a/plain_v2/n3/student-qwen3-8b-next-turn-v2_finetuned_sp1.jsonl"
    )


def test_finetuned_dry_run_needs_no_personas_or_endpoint(monkeypatch, tmp_path, capsys):
    import tutormoments.client

    monkeypatch.setattr(RD, "load_moments", lambda *a, **k: ([_chat_moment()], {}))
    monkeypatch.setattr(
        tutormoments.client, "get_client", lambda *a, **k: pytest.fail("no client")
    )
    argv = [
        "--tutor", "gemini-4-carbon",
        "--turns", "3",
        "--student-prompt", "finetuned",
        "--traits", str(tmp_path / "none.jsonl"),
        "--out-dir", str(tmp_path),
        "--dry-run",
    ]  # fmt: skip
    assert R.main(argv) == 0
    out = capsys.readouterr().out
    assert "student: tutormoments-sim/qwen3-8b-next-turn-v2" in out
    assert "student-qwen3-8b-next-turn-v2_finetuned_sp1.jsonl" in out
