"""Tests for the v2 excerpt classification round."""

import json
import os
from collections import Counter

import pytest

from tutormoments.models import ThinkingConfigError
from tutormoments_build.v2.scorer import classify_excerpts as C


def _excerpt(
    moment_id,
    *,
    scaffolding_present,
    over_scaffolding_present=False,
    rigor_present=False,
    situation_type="scaffold_only",
    split="dev",
    described=True,
):
    record = {
        "moment_id": moment_id,
        "transcript_id": f"t-{moment_id}",
        "conversation_id": f"c-{moment_id}",
        "split": split,
        "post_cut_rows": 2,
        "post_cut_dialogue_rows": 1,
        # One rendering per width, as excerpts.py writes them. They differ so a
        # test can tell which rendering a prompt was actually filled from.
        "excerpts": {
            "full": {
                "excerpt": f"whole transcript\nTurn 1. TUTOR: hello ({moment_id})",
                "context_turns": None,
                "context_start_index": 0,
                "context_rows": 9,
            },
            "20": {
                "excerpt": f"wide lead-up\nTurn 1. TUTOR: hello ({moment_id})",
                "context_turns": 20,
                "context_start_index": 0,
                "context_rows": 4,
            },
            "5": {
                "excerpt": f"Turn 1. TUTOR: hello ({moment_id})",
                "context_turns": 5,
                "context_start_index": 3,
                "context_rows": 1,
            },
        },
        "labels": {
            "scaffolding_present": scaffolding_present,
            "rigor_present": rigor_present,
            "over_scaffolding_present": over_scaffolding_present,
        },
        "situation_type": situation_type,
    }
    # As attach_descriptions leaves it, so v8+ prompts can be filled directly.
    if described:
        record[C.DESCRIPTION_KEY] = _state(moment_id)
    return record


def _state(moment_id, facets=None):
    """A student-state record as decompose_situation.py writes it."""
    return {
        "moment_id": moment_id,
        "split": "dev",
        "adjudicators": ["J01"],
        "situation_method": "single",
        "model": "claude-opus-5-5",
        "prompt": "prompts/v2/student_state.md",
        # Added in memory by load_student_state.
        C.STATE_SOURCE_KEY: {"student_state.jsonl": "f" * 64},
        "facets": [f"student facet ({moment_id})", "second facet"]
        if facets is None
        else facets,
    }


FACET_BULLETS = "\n- student facet (aaa)\n- second facet"

# The real loader, kept before the fixture below stubs it out of every test.
LOAD_STUDENT_STATE = C.load_student_state


@pytest.fixture(autouse=True)
def _student_states(monkeypatch):
    """CLI runs read the student-state file, which the tests do not have; serve
    one record per fixture moment instead."""
    monkeypatch.setattr(
        C,
        "load_student_state",
        lambda *args, **kwargs: {m: _state(m) for m in ("aaa", "bbb", "ccc")},
    )


SCAFFOLDED = _excerpt("aaa", scaffolding_present=True)
UNSCAFFOLDED = _excerpt("bbb", scaffolding_present=False)
OVERSCAFFOLDED = _excerpt(
    "ccc", scaffolding_present=True, over_scaffolding_present=True
)


# ===========================================================================
# Prompt building
# ===========================================================================


def test_fill_substitutes_excerpt_and_keeps_literal_json_braces():
    """str.format would choke on the output-format block; str.replace must not."""
    template = PROMPTS.templates["action_direction"]
    filled = C.fill(template, "Turn 1. TUTOR: hi")

    assert "Turn 1. TUTOR: hi" in filled
    assert "{excerpt}" not in filled
    assert '"scaffolding": "yes or no"' in filled


def test_over_scaffolding_prompt_carries_the_excerpt():
    template = PROMPTS.templates["over_scaffolding"]
    filled = C.fill(
        template, "Turn 9. TUTOR: so", C.over_scaffolding_slots(template, SCAFFOLDED)
    )

    assert "Turn 9. TUTOR: so" in filled
    assert "{excerpt}" not in filled


# ===========================================================================
# Gold-filled slots
# ===========================================================================


@pytest.mark.parametrize(
    "situation,expected",
    [
        ("rigor_only", "is"),
        ("rigor_maj", "is"),
        ("scaffold_only", "isn't"),
        ("scaffold_maj", "isn't"),
        ("fifty_fifty", "isn't"),
    ],
)
def test_is_isnt_follows_the_teachers_situation_judgement(situation, expected):
    record = _excerpt("m", scaffolding_present=True, situation_type=situation)
    assert C.gold_slots(record)["is_isnt"] == expected


@pytest.mark.parametrize(
    "situation,expected",
    [
        ("rigor_only", "is appropriate for a push for rigor"),
        ("rigor_maj", "is appropriate for a push for rigor"),
        ("fifty_fifty", "is appropriate for both a push for rigor and scaffolding"),
        ("scaffold_maj", "is appropriate for scaffolding"),
        ("scaffold_only", "is appropriate for scaffolding"),
    ],
)
def test_is_appropriate_for_names_what_teachers_judge_the_moment_calls_for(
    situation, expected
):
    record = _excerpt("m", scaffolding_present=True, situation_type=situation)
    assert C.gold_slots(record)["is_appropriate_for"] == expected


def test_an_unknown_situation_type_is_refused():
    record = _excerpt("m", scaffolding_present=True, situation_type="mystery")
    with pytest.raises(ValueError, match="mystery"):
        C.gold_slots(record)


@pytest.mark.parametrize(
    "scaffolding,rigor,expected",
    [
        (True, True, "scaffolding and pushing for rigor"),
        (True, False, "scaffolding"),
        (False, True, "pushing for rigor"),
    ],
)
def test_action_follows_the_gold_action_labels(scaffolding, rigor, expected):
    record = _excerpt("m", scaffolding_present=scaffolding, rigor_present=rigor)
    assert C.gold_slots(record)["action"] == expected


def test_a_moment_with_neither_action_has_no_wording():
    with pytest.raises(ValueError, match="neither"):
        C.gold_slots(_excerpt("m", scaffolding_present=False))


def test_a_moment_without_a_situation_type_is_refused():
    record = _excerpt("m", scaffolding_present=True, situation_type=None)
    with pytest.raises(KeyError, match="rebuild"):
        C.gold_slots(record)


def test_an_unfilled_gold_slot_never_reaches_the_model():
    with pytest.raises(ValueError, match="is_isnt"):
        C.fill("situation {is_isnt} ok\n{excerpt}", "Turn 1.")


def test_a_placeholder_the_module_does_not_know_never_reaches_the_model():
    """A slot renamed in a new prompt version must not pass through as literal text."""
    with pytest.raises(ValueError, match="renamed_slot"):
        C.fill("situation {renamed_slot}\n{excerpt}", "Turn 1.", {"action": "x"})


def test_slots_are_filled_before_the_excerpt():
    """Transcript text that happens to spell a slot name is left alone."""
    filled = C.fill(
        "{action}: {excerpt}",
        "Turn 1. TUTOR: write {action} here",
        {"action": "scaffolding"},
    )
    assert filled == "scaffolding: Turn 1. TUTOR: write {action} here"


@pytest.mark.parametrize("version", ["1", "2", "3", "4"])
def test_earlier_prompt_versions_take_no_gold_slots(version):
    templates = C.load_prompt_set(version).templates
    assert not any(C.uses_gold_slots(t) for t in templates.values())


def test_v5_over_scaffolding_prompt_is_told_the_gold_situation_and_action():
    prompts = C.load_prompt_set("5")
    record = _excerpt(
        "m", scaffolding_present=True, rigor_present=True, situation_type="rigor_maj"
    )
    entries, _ = C.build_entries([record], prompts)
    over = next(e for e in entries if e["key"] == "overscaffold__m")
    text = json.dumps(over)

    assert "this situation is appropriate for a push for rigor" in text
    assert "the tutor is scaffolding and pushing for rigor." in text
    assert "{is_isnt}" not in text and "{action}" not in text


def test_a_v5_record_states_what_the_slots_told_the_model():
    record = C.build_record(
        _excerpt("aaa", scaffolding_present=True, situation_type="fifty_fifty"),
        RAW,
        CFG,
        C.load_prompt_set("5"),
    )
    assert record["situation_type"] == "fifty_fifty"
    assert record["prompt_slots"] == {
        "over_scaffolding": {"is_isnt": "isn't", "action": "scaffolding"}
    }


def test_v7_over_scaffolding_prompt_is_told_what_the_moment_is_appropriate_for():
    prompts = C.load_prompt_set("7")
    record = _excerpt("m", scaffolding_present=True, situation_type="fifty_fifty")
    entries, _ = C.build_entries([record], prompts)
    over = next(e for e in entries if e["key"] == "overscaffold__m")
    text = json.dumps(over)

    assert (
        "this situation is appropriate for both a push for rigor and scaffolding."
        in text
    )
    assert "the tutor is scaffolding after the cut point." in text
    assert "{is_appropriate_for}" not in text and "{action}" not in text


def test_a_record_states_only_the_slots_its_prompt_used():
    record = C.build_record(SCAFFOLDED, RAW, CFG, C.load_prompt_set("7"))
    assert record["prompt_slots"] == {
        "over_scaffolding": {
            "is_appropriate_for": "is appropriate for scaffolding",
            "action": "scaffolding",
        }
    }


def test_v8_over_scaffolding_prompt_is_told_the_student_state_facets():
    entries, _ = C.build_entries([SCAFFOLDED], C.load_prompt_set("8"))
    over = next(e for e in entries if e["key"] == "overscaffold__aaa")
    text = over["request"]["contents"][0]["parts"][0]["text"]

    assert "as the following: " + FACET_BULLETS + "\n" in text
    assert "{descriptions}" not in text


def test_a_v8_record_names_where_its_facets_came_from():
    record = C.build_record(SCAFFOLDED, RAW, CFG, C.load_prompt_set("8"))

    assert record["prompt_slots"]["over_scaffolding"]["descriptions"] == FACET_BULLETS
    assert record["description_from"] == {
        "adjudicators": ["J01"],
        "situation_method": "single",
        "model": "claude-opus-5-5",
        "prompt": "prompts/v2/student_state.md",
        "file": {"student_state.jsonl": "f" * 64},
    }


def test_a_moment_with_no_student_facets_gets_the_placeholder_line():
    record = {**SCAFFOLDED, C.DESCRIPTION_KEY: _state("aaa", facets=[])}
    assert C.description_slot(record) == "\n" + C.NO_FACETS_LINE


def test_a_moment_without_a_student_state_record_is_refused():
    record = _excerpt("m", scaffolding_present=True, described=False)
    with pytest.raises(KeyError, match="moment m"):
        C.build_entries([record], C.load_prompt_set("8"))


def test_a_facets_braces_are_not_read_as_a_placeholder():
    """A facet is free text; "{x}" in it must reach the model as written."""
    filled = C.fill(
        "said: {descriptions}\n{excerpt}",
        "Turn 1.",
        {"descriptions": "solve {x} {excerpt}"},
    )
    assert filled == "said: solve {x} {excerpt}\nTurn 1."


def test_load_student_state_drops_records_without_facets(tmp_path):
    path = tmp_path / "student_state.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                _state("a"),
                _state("b", facets=[]),
                {**_state("c"), "facets": None},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    found = LOAD_STUDENT_STATE(str(path))
    # An empty list is an answer ("nothing about the student"); None is not.
    assert sorted(found) == ["a", "b"]


def test_load_student_state_records_the_file_it_read(tmp_path):
    import hashlib

    path = tmp_path / "student_state.jsonl"
    path.write_text(json.dumps(_state("a")) + "\n", encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    found = LOAD_STUDENT_STATE(str(path))
    assert found["a"][C.STATE_SOURCE_KEY] == {str(path): sha}


def test_load_student_state_names_the_command_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="decompose_situation"):
        LOAD_STUDENT_STATE(str(tmp_path / "missing.jsonl"))


def test_a_pre_v5_record_has_no_slots():
    record = C.build_record(SCAFFOLDED, RAW, CFG, C.load_prompt_set("4"))
    assert record["prompt_slots"] == {"over_scaffolding": None}


# ===========================================================================
# Gating
# ===========================================================================


def test_over_scaffolding_is_asked_wherever_scaffolding_is_present():
    """Gold over-scaffolding true or false alike: the gate reads the premise,
    never the answer it is scored against."""
    assert C.wants_over_scaffolding(SCAFFOLDED) is True
    assert C.wants_over_scaffolding(OVERSCAFFOLDED) is True
    assert C.wants_over_scaffolding(UNSCAFFOLDED) is False


def test_missing_labels_do_not_trigger_the_over_scaffolding_pass():
    assert C.wants_over_scaffolding({"moment_id": "x"}) is False


def test_build_entries_asks_action_of_all_and_over_scaffolding_of_gated_only():
    entries, counts = C.build_entries(
        [SCAFFOLDED, UNSCAFFOLDED, OVERSCAFFOLDED], PROMPTS
    )
    keys = {entry["key"] for entry in entries}

    assert keys == {
        "action__aaa",
        "action__bbb",
        "action__ccc",
        "overscaffold__aaa",
        "overscaffold__ccc",
    }
    assert counts["action_direction"] == 3
    assert counts["over_scaffolding"] == 2
    assert counts["over_scaffolding_not_asked"] == 1


def test_entry_keys_split_back_on_the_first_separator():
    """The key scheme has to survive round-tripping to a moment_id."""
    entries, _ = C.build_entries([SCAFFOLDED], PROMPTS)
    prefix, moment_id = entries[0]["key"].split("__", 1)

    assert prefix == C.ACTION_PREFIX
    assert moment_id == "aaa"


# ===========================================================================
# Parsing: action direction
# ===========================================================================


@pytest.mark.parametrize(
    "scaffolding,rigor",
    [("yes", "no"), ("no", "yes"), ("yes", "yes"), ("no", "no")],
)
def test_parse_action_direction_reads_both_dimensions(scaffolding, rigor):
    text = json.dumps(
        {
            "description": "The tutor asks a guiding question.",
            "scaffolding": scaffolding,
            "rigor": rigor,
        }
    )
    fields, had_error = C.parse_action_direction(text)

    assert had_error is False
    assert fields["scaffolding"] is (scaffolding == "yes")
    assert fields["rigor"] is (rigor == "yes")
    assert fields["description"] == "The tutor asks a guiding question."


def test_parse_action_direction_unwraps_a_list_and_tolerates_prose():
    text = 'Here you go:\n[{"description": "d", "scaffolding": "yes", "rigor": "no"}]'
    fields, had_error = C.parse_action_direction(text)

    assert had_error is False
    assert (fields["scaffolding"], fields["rigor"]) == (True, False)
    assert fields["description"] == "d"


def test_parse_action_direction_reports_unparseable_output_as_none():
    fields, had_error = C.parse_action_direction("I could not decide.")

    assert had_error is True
    assert fields["scaffolding"] is None
    assert fields["rigor"] is None


def test_parse_action_direction_on_empty_text():
    fields, had_error = C.parse_action_direction("")

    assert had_error is True
    assert fields == {"scaffolding": None, "rigor": None, "description": ""}


# ===========================================================================
# Parsing: over-scaffolding
# ===========================================================================


@pytest.mark.parametrize(
    "key", ["over-scaffolding", "over_scaffolding", "overscaffolding"]
)
def test_parse_over_scaffolding_accepts_each_key_spelling(key):
    fields, had_error = C.parse_over_scaffolding(
        json.dumps({"description": "Gives away key steps.", key: "yes"})
    )

    assert had_error is False
    assert fields["over_scaffolding"] is True
    assert fields["description"] == "Gives away key steps."


def test_parse_over_scaffolding_reads_no():
    fields, had_error = C.parse_over_scaffolding(
        json.dumps({"description": "d", "over-scaffolding": "no"})
    )

    assert had_error is False
    assert fields["over_scaffolding"] is False


def test_parse_over_scaffolding_falls_back_to_regex():
    fields, had_error = C.parse_over_scaffolding("over-scaffolding: yes, because ...")

    assert had_error is False
    assert fields["over_scaffolding"] is True


def test_parse_over_scaffolding_reports_unparseable_output_as_none():
    fields, had_error = C.parse_over_scaffolding("maybe")

    assert had_error is True
    assert fields["over_scaffolding"] is None


# ===========================================================================
# Assembly
# ===========================================================================


CFG = C.V2Spec(
    model="test-model",
    provider="anthropic",
    thinking={"thinking": {"type": "adaptive"}},
    poll_interval=60,
)

# The real prompt set, loaded once. The tests assert on how the templates are
# filled and recorded, so a stub would only be asserting against itself.
PROMPTS = C.load_prompt_set(C.latest_prompt_version())
ACTION_PROMPT_PATH = PROMPTS.paths["action_direction"]
OVER_PROMPT_PATH = PROMPTS.paths["over_scaffolding"]

RAW = {
    "action__aaa": {
        "text": json.dumps({"description": "d", "scaffolding": "yes", "rigor": "no"}),
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    },
    "overscaffold__aaa": {
        "text": json.dumps({"description": "e", "over-scaffolding": "yes"}),
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    },
    "action__bbb": {
        "text": json.dumps({"description": "f", "scaffolding": "no", "rigor": "yes"}),
        "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
    },
}


def test_build_record_carries_both_passes_and_the_gold_labels():
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)

    assert record["moment_id"] == "aaa"
    assert record["model"] == "test-model"
    assert record["action_direction"]["scaffolding"] is True
    assert record["over_scaffolding"]["over_scaffolding"] is True
    assert record["over_scaffolding_asked"] is True
    assert record["labels"] == SCAFFOLDED["labels"]


def test_build_record_carries_the_excerpts_release_block():
    release = {"build_id": "20261124T2322Z-081a944", "pinned": True, "files": {}}
    record = C.build_record({**SCAFFOLDED, "release": release}, RAW, CFG, PROMPTS)
    assert record["release"] == release


def test_splits_are_the_releases_dev_and_test():
    assert C.SPLIT_STEMS == ("dev", "test")
    assert C.DEFAULT_SPLITS == ("dev",)


def test_build_record_sums_usage_across_both_passes():
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)

    assert record["usage"] == {
        "input_tokens": 15,
        "output_tokens": 3,
        "total_tokens": 18,
    }


def test_ungated_moment_gets_null_over_scaffolding_not_false():
    """ "Not asked" has to stay distinguishable from "asked and told no"."""
    record = C.build_record(UNSCAFFOLDED, RAW, CFG, PROMPTS)

    assert record["over_scaffolding"] is None
    assert record["over_scaffolding_asked"] is False
    assert record["usage"]["total_tokens"] == 10


def test_build_record_keeps_the_raw_response():
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)

    assert record["action_direction"]["raw"] == RAW["action__aaa"]["text"]


def test_build_record_records_a_batch_entry_error():
    raw = {"action__aaa": {"text": "", "error": "overloaded"}}
    record = C.build_record(UNSCAFFOLDED, raw, CFG, PROMPTS)

    assert record["action_direction"]["error"] is None  # bbb has no entry in raw
    record = C.build_record(SCAFFOLDED, raw, CFG, PROMPTS)
    assert record["action_direction"]["error"] == "overloaded"
    assert record["action_direction"]["parse_error"] is True


def test_missing_batch_result_degrades_to_a_parse_error():
    record = C.build_record(SCAFFOLDED, {}, CFG, PROMPTS)

    assert record["action_direction"]["scaffolding"] is None
    assert record["action_direction"]["parse_error"] is True
    assert record["usage"] == C.ZERO_USAGE


# ===========================================================================
# Round-running (no API calls)
# ===========================================================================


def test_classify_splits_results_back_apart(monkeypatch):
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)

    out, counts = C.classify(
        {"dev": [SCAFFOLDED], "test": [UNSCAFFOLDED]}, CFG, PROMPTS
    )

    assert [r["moment_id"] for r in out["dev"]] == ["aaa"]
    assert [r["moment_id"] for r in out["test"]] == ["bbb"]
    assert counts["action_direction"] == 2
    assert counts["action_direction_unparsed"] == 0


def test_unparseable_and_failed_replies_are_retried(monkeypatch):
    first = {
        "action__aaa": {"text": "nope", "usage": RAW["action__aaa"]["usage"]},
        "overscaffold__aaa": {"error": "overloaded"},
    }
    replies = iter([first, RAW])
    sent = []

    def _run(entries, cfg, batch_id=None, display_name=None):
        sent.append((display_name, sorted(e["key"] for e in entries)))
        return next(replies)

    monkeypatch.setattr(C, "run_entries", _run)
    out, counts = C.classify({"iteration": [SCAFFOLDED]}, CFG, PROMPTS)

    assert sent[1] == (
        "v2_classify_excerpts_retry1",
        ["action__aaa", "overscaffold__aaa"],
    )
    (record,) = out["iteration"]
    assert record["action_direction"]["scaffolding"] is True
    assert record["over_scaffolding"]["over_scaffolding"] is True
    assert record["attempts"] == {"action_direction": 2, "over_scaffolding": 2}
    assert counts["action_direction_unparsed"] == 0


@pytest.mark.parametrize("reason", ["MAX_TOKENS", "max_tokens", "length"])
def test_replies_at_the_output_limit_are_not_resent(monkeypatch, reason):
    def reply(text, finish_reason):
        usage = {"output_tokens": 10, "finish_reason": finish_reason}
        return {"text": text, "usage": usage}

    # `late` is garbled first and hits the limit only when resent.
    replies = iter(
        [
            {"limit": reply("", reason), "late": reply("nope", "STOP")},
            {"late": reply("", reason)},
        ]
    )
    sent = []

    def _run(entries, cfg, batch_id=None, display_name=None):
        sent.append([e["key"] for e in entries])
        return next(replies)

    monkeypatch.setattr(C, "run_entries", _run)
    results, attempts = C.run_with_retries(
        [{"key": "limit"}, {"key": "late"}],
        CFG,
        batch_id=None,
        display_name="round",
        retry_if=lambda key, result: not result["text"] or result["text"] == "nope",
    )

    assert sent == [["limit", "late"], ["late"]]
    assert attempts == {"limit": 1, "late": 2}
    assert results["late"]["usage"] == {"output_tokens": 20, "finish_reason": reason}


def test_classify_counts_unparsed_responses(monkeypatch):
    monkeypatch.setattr(
        C,
        "run_entries",
        lambda entries, cfg, batch_id=None, **kw: {"action__aaa": {"text": "nope"}},
    )

    _, counts = C.classify({"dev": [SCAFFOLDED]}, CFG, PROMPTS)

    assert counts["action_direction_unparsed"] == 1
    assert counts["over_scaffolding_unparsed"] == 1


def test_run_entries_forwards_the_models_generation_knobs(monkeypatch):
    """The provider-native params have to reach the batch verbatim, or a
    comparison model runs on settings the record does not name."""
    import tutormoments.client as client

    seen = {}

    monkeypatch.setattr(
        client, "ModelClient", lambda model: seen.setdefault("model", model)
    )
    monkeypatch.setattr(
        client, "run_batch", lambda c, entries, **kwargs: seen.update(kwargs) or {}
    )

    C.run_entries(
        [],
        C.V2Spec(
            model="gpt-5.5-2026-04-23",
            provider="openai",
            thinking={"reasoning": "high"},
            poll_interval=30,
        ),
    )

    assert seen["model"] == "gpt-5.5-2026-04-23"
    assert seen["thinking"] == {"reasoning": "high"}
    assert seen["poll_interval"] == 30


@pytest.mark.parametrize(
    "provider, model, expected",
    [
        ("anthropic", "claude-opus-5", 128000),
        ("openai", "gpt-5.6-sol", 128000),
        ("gemini", "gemini-3.5-flash", 65536),
    ],
)
def test_run_entries_asks_for_the_models_full_output(
    monkeypatch, provider, model, expected
):
    """No output cap of our own: build_batch_entry's 65536 default would halve
    what Anthropic and OpenAI allow, and a thinking model that runs out returns
    no text. The entries passed in are left as they were."""
    import tutormoments.client as client

    sent = {}
    monkeypatch.setattr(client, "ModelClient", lambda model: model)
    monkeypatch.setattr(
        client, "run_batch", lambda c, entries, **kwargs: sent.update(e=entries) or {}
    )
    entries, _ = C.build_entries([SCAFFOLDED], PROMPTS)

    C.run_entries(
        entries,
        C.V2Spec(model=model, provider=provider, thinking=None, poll_interval=30),
    )

    assert {
        e["request"]["generation_config"]["max_output_tokens"] for e in sent["e"]
    } == {expected}
    assert all(
        e["request"]["generation_config"]["max_output_tokens"] == 65536 for e in entries
    )


# ===========================================================================
# Config
# ===========================================================================


def test_phase_config_reads_the_v2_block():
    cfg = C.phase_config()

    assert cfg.model == "claude-opus-5-5"
    assert cfg.provider == "anthropic"
    # Effort is pinned, not left at the API default, so the baseline is
    # reproducible: every claude-opus-5-5 prediction was made at high.
    assert cfg.thinking == {"thinking": {"type": "adaptive"}, "effort": "high"}
    assert cfg.poll_interval == 60


@pytest.mark.parametrize("config", [{}, {"v2": {}}, {"v2": {"effort": "xhigh"}}])
def test_a_config_without_a_v2_model_is_refused(monkeypatch, config):
    """The model a round scores with is stated in the config or nowhere: no
    model is picked in code when the block is missing."""
    import tutormoments.config

    monkeypatch.setattr(tutormoments.config, "load_config", lambda path=None: config)

    with pytest.raises(ValueError, match="no `v2` block with a `model`"):
        C.phase_config()


def test_a_v2_block_is_not_filled_in_from_code(monkeypatch):
    """A block that states no effort runs at no effort, not at a value written
    in Python that the config never named."""
    import tutormoments.config

    block = {"model": "claude-opus-5", "thinking": {"type": "adaptive"}}
    monkeypatch.setattr(
        tutormoments.config, "load_config", lambda path=None: {"v2": block}
    )

    assert C.phase_config().thinking == {"thinking": {"type": "adaptive"}}


def test_a_comparison_model_resolves_to_its_arm_on_the_tutor_roster():
    """gemini-3.5-flash is scored at exactly the parameters the benchmark
    replays it with, so a model already on the roster needs no second entry --
    and cannot drift from the arm by having one."""
    cfg = C.phase_config(model="gemini-3.5-flash")

    assert cfg.model == "gemini-3.5-flash"
    assert cfg.provider == "gemini"
    assert cfg.thinking == {"include_thoughts": True, "thinking_budget": -1}
    assert cfg.poll_interval == 60  # a round property, not a model one


def test_an_arm_name_that_differs_from_its_model_id_resolves_either_way():
    """deepseek-v4-pro-0813 is the arm; deepseek-ai/DeepSeek-V4-Pro-0813 is the
    model id --model would naturally be given. Both have to reach the same arm."""
    by_arm = C.phase_config(model="deepseek-v4-pro-0813")
    by_id = C.phase_config(model="deepseek-ai/DeepSeek-V4-Pro-0813")

    assert by_arm.thinking == by_id.thinking == {"reasoning_effort": "max"}
    assert by_arm.provider == "together"


def test_an_override_does_not_inherit_the_baselines_parameters():
    """Otherwise another vendor's model would carry the v2 block's
    adaptive/xhigh on top of its own knobs, and the record would name the wrong
    setting -- or a knob the API rejects."""
    cfg = C.phase_config(model="deepseek-ai/DeepSeek-V4-Pro-0813")

    assert cfg.thinking == {"reasoning_effort": "max"}


def test_the_v2_model_needs_no_roster_entry():
    """It is fully specified by the v2 block; naming it explicitly must work
    even though it is not on the tutor roster."""
    assert C.phase_config(model="claude-opus-5-5").model == "claude-opus-5-5"


def test_the_previous_v2_default_still_runs_at_its_own_parameters():
    """claude-opus-5's existing predictions were made at xhigh; naming it with
    --model must reproduce that, not inherit the new default's high."""
    cfg = C.phase_config(model="claude-opus-5")

    assert cfg.thinking == {"thinking": {"type": "adaptive"}, "effort": "xhigh"}


def test_the_openai_comparison_model_resolves_and_can_be_batched():
    """gpt-5.6-sol is one of the cross-vendor comparison models for this round.
    Its `v2.models` entry has to resolve to an OpenAI reasoning config, and
    OpenAI has to be a provider run_batch supports -- either failure surfaces
    only after a whole round has been built and submitted."""
    cfg = C.phase_config(model="gpt-5.6-sol")

    assert cfg.model == "gpt-5.6-sol"
    assert cfg.provider == "openai"
    # `reasoning` is OpenAI's knob; Anthropic's `effort` would be rejected.
    assert cfg.thinking == {"reasoning": "xhigh"}


# The scoring models this round compares, and the exact request each sends.
# This is the machine-checkable statement of what a v2 round costs and at what
# depth its labels were made: a config edit that changes a row here changes the
# round's condition and must be deliberate.
#
# model -> (anthropic thinking, anthropic effort, gemini thinking_config,
#           openai reasoning_effort)
EXPECTED_V2_WIRE = {
    "claude-opus-5-5": ({"type": "adaptive"}, "high", None, None),
    "claude-opus-5": ({"type": "adaptive"}, "xhigh", None, None),
    "gemini-3.5-flash": (
        None,
        None,
        {"include_thoughts": True, "thinking_budget": -1},
        None,
    ),
    "gpt-5.6-sol": (None, None, None, "xhigh"),
}


@pytest.mark.parametrize("model", sorted(EXPECTED_V2_WIRE))
def test_every_shipped_v2_model_states_a_condition_the_client_can_send(model):
    """A config that cannot be put on the wire has to fail here, not once a
    round has been built and paid for."""
    from tutormoments.models import resolve_thinking

    anth, effort, gem, oai = EXPECTED_V2_WIRE[model]
    cfg = C.phase_config(model=model)

    assert cfg.model == model
    wire = resolve_thinking(cfg.model, cfg.thinking)
    assert wire.provider == cfg.provider
    assert wire.anthropic_thinking == anth
    assert wire.anthropic_effort == effort
    assert wire.gemini_thinking_config == gem
    assert wire.openai_reasoning_effort == oai


def test_a_cross_vendor_knob_is_refused_rather_than_dropped():
    """An OpenAI model carrying Anthropic's `effort` would otherwise run at the
    API default while the record named an effort it never used."""
    with pytest.raises(ThinkingConfigError, match="unknown key"):
        C._native_thinking("v2.models.x", "gpt-5.6-sol", {"effort": "xhigh"})


def test_a_provider_with_a_reasoning_knob_must_state_one():
    """Silence is not "off": what an omitted param means depends on the model
    generation, so an unstated condition is a config error."""
    with pytest.raises(ThinkingConfigError):
        C._native_thinking("v2.models.x", "gpt-5.6-sol", {})


def test_the_record_names_the_reasoning_depth_the_round_ran_at():
    """Without this, an effort-pinned round and one at the API default write
    identical metadata, and a prediction file cannot say how its labels were
    made."""
    record = C.build_record(
        SCAFFOLDED, RAW, C.phase_config(model="gpt-5.6-sol"), PROMPTS
    )

    assert record["model"] == "gpt-5.6-sol"
    assert record["provider"] == "openai"
    assert record["thinking"] == {"reasoning": "xhigh"}


def test_the_report_names_the_effort_it_will_submit_at(capsys):
    out = C.report({}, Counter(), dry_run=True, cfg=C.phase_config(model="gpt-5.6-sol"))

    assert "model: gpt-5.6-sol (reasoning: xhigh)" in out


def test_model_knobs_rejects_an_unroutable_scoped_id():
    """A `v2.models` entry is not validated by the runtime config loader, so
    provider inference is the only thing standing between a typo'd id and a
    failed batch submission."""
    with pytest.raises(ValueError, match="Cannot infer provider"):
        C._native_thinking("v2.models.gtp-5.6-sol", "gtp-5.6-sol", {})


def test_an_unknown_model_error_names_both_config_places():
    """The id is missing from two tables; the error has to say so, or the fix
    looks like it belongs on the tutor roster."""
    with pytest.raises(ValueError, match="configured nowhere") as exc:
        C.phase_config(model="gpt-5.6-sol-typo")

    assert "v2.models" in str(exc.value)
    assert "gpt-5.6-sol" in str(exc.value)
    assert "benchmark_models" in str(exc.value)


def test_an_unrostered_model_is_refused_with_the_roster_listed():
    with pytest.raises(ValueError, match="configured nowhere") as exc:
        C.phase_config(model="claude-opus-5-typo")

    assert "gemini-3.5-flash" in str(exc.value)


# ===========================================================================
# I/O
# ===========================================================================


def test_load_excerpts_skips_a_missing_split(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(SCAFFOLDED) + "\n", encoding="utf-8")

    out = C.load_excerpts(str(tmp_path))

    assert list(out) == ["dev"]
    assert out["dev"][0]["moment_id"] == "aaa"


def test_load_excerpts_raises_when_nothing_is_there(tmp_path):
    with pytest.raises(FileNotFoundError, match="v2.common.excerpts"):
        C.load_excerpts(str(tmp_path))


def test_prediction_dir_flattens_a_vendor_prefixed_id():
    """A vendor-prefixed id must not nest two directories."""
    assert C.prediction_dir("out", "deepseek-ai/DeepSeek-V4-Pro", "1") == os.path.join(
        "out", "deepseek-ai_DeepSeek-V4-Pro", "1", "20"
    )


# ===========================================================================
# Prompt versions
# ===========================================================================


def test_load_prompt_set_reads_the_version_asked_for():
    prompts = C.load_prompt_set("1")

    assert prompts.version == "1"
    assert (
        prompts.paths["action_direction"]
        == "prompts/v2/v2_scorer/1/action_direction.md"
    )
    assert set(prompts.templates) == {"action_direction", "over_scaffolding"}
    assert all(text.strip() for text in prompts.templates.values())


def test_an_unknown_prompt_version_names_the_ones_that_exist():
    """The error has to be actionable: a typo'd version should say what is there."""
    with pytest.raises(FileNotFoundError, match="versions available: 1"):
        C.load_prompt_set("nope")


def test_a_record_names_the_prompt_version_that_made_it():
    """A prediction file has to say which prompts wrote its labels."""
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)

    assert record["prompt_version"] == PROMPTS.version
    assert record["prompts"]["action_direction"] == PROMPTS.paths["action_direction"]


def test_the_default_prompt_version_is_the_newest_one_present(monkeypatch):
    """A bare run must classify with the newest prompts, not a pinned number.

    A default pinned to a version would leave an edit unexercised: the run would
    file predictions under the old version and the comparison the edit was made
    to settle would never be made.
    """
    monkeypatch.setattr(
        C, "available_prompt_versions", lambda root=C.PROMPT_ROOT: ["1", "2", "3"]
    )

    assert C.latest_prompt_version() == "3"
    assert C.build_parser().parse_args([]).prompt_version == "3"


def test_the_newest_prompt_version_is_numeric_not_alphabetical(monkeypatch):
    """v10 is newer than v9, and a scratch directory is not a version at all."""
    monkeypatch.setattr(
        C,
        "available_prompt_versions",
        lambda root=C.PROMPT_ROOT: ["1", "9", "10", "scratch"],
    )

    assert C.latest_prompt_version() == "10"


def test_an_unreadable_prompt_root_falls_back_to_a_version(monkeypatch):
    """With nothing to read, load_prompt_set reports the failure, not this."""
    monkeypatch.setattr(C, "available_prompt_versions", lambda root=C.PROMPT_ROOT: [])

    assert C.latest_prompt_version() == C.FALLBACK_PROMPT_VERSION


def test_prediction_dir_files_a_prompt_version_apart_from_its_predecessor():
    """Two prompt versions of one model must not share a file."""
    assert C.prediction_dir("out", "claude-opus-5", "1") != C.prediction_dir(
        "out", "claude-opus-5", "2"
    )


def test_write_split_round_trips(tmp_path):
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)
    path = C.write_split(str(tmp_path), "dev", [record])

    with open(path, encoding="utf-8") as fh:
        assert json.loads(fh.readline()) == record


# ===========================================================================
# CLI
# ===========================================================================


def _on_disk(record):
    """An excerpt record as excerpts.py writes it: no attached facets."""
    return {k: v for k, v in record.items() if k != C.DESCRIPTION_KEY}


def _write_excerpts(tmp_path):
    (tmp_path / "dev.jsonl").write_text(
        json.dumps(_on_disk(SCAFFOLDED))
        + "\n"
        + json.dumps(_on_disk(UNSCAFFOLDED))
        + "\n",
        encoding="utf-8",
    )
    return str(tmp_path)


def test_the_test_split_is_held_out_unless_asked_for_by_name(tmp_path, monkeypatch):
    """The default run must not spend the held-out split on prompt iteration."""
    excerpt_dir = _write_excerpts(tmp_path)
    (tmp_path / "test.jsonl").write_text(
        json.dumps(dict(UNSCAFFOLDED, moment_id="ccc", split="test")) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"

    assert C.main(["--excerpt-dir", excerpt_dir, "--out-dir", str(out_dir)]) == 0
    assert [p.name for p in sorted(out_dir.glob("*/*/*/*.jsonl"))] == ["dev.jsonl"]

    assert (
        C.main(
            [
                "--excerpt-dir",
                excerpt_dir,
                "--out-dir",
                str(out_dir),
                "--splits",
                "test",
            ]
        )
        == 0
    )
    assert [p.name for p in sorted(out_dir.glob("*/*/*/*.jsonl"))] == [
        "dev.jsonl",
        "test.jsonl",
    ]


def test_dry_run_makes_no_api_calls_and_writes_nothing(tmp_path, monkeypatch, capsys):
    def _boom(*args, **kwargs):
        raise AssertionError("--dry-run must not call the API")

    monkeypatch.setattr(C, "run_entries", _boom)
    out_dir = tmp_path / "out"

    code = C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(out_dir),
            "--splits",
            "dev",
            "--dry-run",
        ]
    )

    assert code == 0
    assert not out_dir.exists()
    assert "DRY RUN" in capsys.readouterr().out


def test_limit_truncates_each_split(tmp_path, monkeypatch):
    seen = {}

    def _capture(entries, cfg, batch_id=None, **kw):
        seen["keys"] = [entry["key"] for entry in entries]
        return RAW

    monkeypatch.setattr(C, "run_entries", _capture)

    C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--splits",
            "dev",
            "--limit",
            "1",
        ]
    )

    assert seen["keys"] == ["action__aaa", "overscaffold__aaa"]


def test_predictions_are_filed_under_the_model_that_made_them(tmp_path, monkeypatch):
    """A second model must not overwrite the first round's predictions."""
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"

    code = C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(out_dir),
            "--splits",
            "dev",
            "--model",
            "claude-sonnet-5",
            # Pinned: this test is about the model directory, not the version.
            "--prompt-version",
            "1",
        ]
    )

    assert code == 0
    path = out_dir / "claude-sonnet-5" / "1" / "20" / "dev.jsonl"
    assert path.exists()
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["model"] == "claude-sonnet-5"


def test_the_default_model_gets_its_own_directory_too(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"

    C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(out_dir),
            "--splits",
            "dev",
            "--prompt-version",
            "1",
        ]
    )

    assert (out_dir / "claude-opus-5-5" / "1" / "20" / "dev.jsonl").exists()


def test_the_chosen_model_reaches_the_batch(tmp_path, monkeypatch):
    seen = {}

    def _capture(entries, cfg, batch_id=None, **kw):
        seen["cfg"] = cfg
        return RAW

    monkeypatch.setattr(C, "run_entries", _capture)

    C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--splits",
            "dev",
            "--model",
            "claude-sonnet-5",
        ]
    )

    assert seen["cfg"].model == "claude-sonnet-5"
    assert seen["cfg"].thinking == {"thinking": {"type": "adaptive"}, "effort": "xhigh"}


def test_an_unknown_model_fails_on_the_dry_run(tmp_path, monkeypatch):
    """The typo should surface before a real round is ever submitted."""

    def _boom(*args, **kwargs):
        raise AssertionError("--dry-run must not call the API")

    monkeypatch.setattr(C, "run_entries", _boom)

    with pytest.raises(ValueError, match="configured nowhere"):
        C.main(
            [
                "--excerpt-dir",
                _write_excerpts(tmp_path),
                "--out-dir",
                str(tmp_path / "out"),
                "--dry-run",
                "--model",
                "claude-sonnet-5-typo",
            ]
        )


def test_the_report_names_the_model_that_ran(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)

    C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--splits",
            "dev",
            "--model",
            "claude-sonnet-5",
        ]
    )

    assert "model: claude-sonnet-5" in capsys.readouterr().out


def test_print_shows_both_prompts_for_a_scaffolded_moment(tmp_path, capsys):
    code = C.main(["--excerpt-dir", _write_excerpts(tmp_path), "--print", "aaa"])
    out = capsys.readouterr().out

    assert code == 0
    assert ACTION_PROMPT_PATH in out
    assert "Turn 1. TUTOR: hello (aaa)" in out
    assert "not asked" not in out


def test_print_says_why_the_over_scaffolding_prompt_is_absent(tmp_path, capsys):
    code = C.main(["--excerpt-dir", _write_excerpts(tmp_path), "--print", "bbb"])

    assert code == 0
    assert "not asked" in capsys.readouterr().out


def test_print_reports_an_unknown_moment(tmp_path, capsys):
    code = C.main(["--excerpt-dir", _write_excerpts(tmp_path), "--print", "zzz"])

    assert code == 1
    assert "no moment matching" in capsys.readouterr().err


def test_bare_print_picks_a_random_moment(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C.random, "choice", lambda pool: pool[-1])

    code = C.main(["--excerpt-dir", _write_excerpts(tmp_path), "--print"])
    out = capsys.readouterr().out

    assert code == 0
    assert "moment bbb (dev)" in out
    assert ACTION_PROMPT_PATH in out


def test_random_pick_draws_from_every_loaded_split():
    seen = set()
    excerpts = {"dev": [SCAFFOLDED], "test": [UNSCAFFOLDED]}
    for _ in range(50):
        seen.add(C.pick_moment(excerpts, C.RANDOM)["moment_id"])

    assert seen == {"aaa", "bbb"}


def test_random_pick_respects_a_narrowed_pool():
    picked = C.pick_moment({"dev": [SCAFFOLDED]}, C.RANDOM)

    assert picked["moment_id"] == "aaa"


def test_print_names_the_moment_so_a_random_pick_is_reproducible(tmp_path, capsys):
    C.main(["--excerpt-dir", _write_excerpts(tmp_path), "--print", "aaa"])

    assert "===== moment aaa (dev) =====" in capsys.readouterr().out


def test_pick_moment_returns_none_on_an_empty_pool():
    assert C.pick_moment({"dev": []}, C.RANDOM) is None


def test_bare_print_reports_an_empty_pool(tmp_path, capsys):
    (tmp_path / "dev.jsonl").write_text("", encoding="utf-8")

    code = C.main(["--excerpt-dir", str(tmp_path), "--print"])

    assert code == 1
    assert "no moments loaded" in capsys.readouterr().err


# ===========================================================================
# Post-cut gate
# ===========================================================================

EMPTY_POST_CUT = dict(
    SCAFFOLDED, moment_id="ccc", post_cut_rows=0, post_cut_dialogue_rows=0
)


def test_moment_with_nothing_after_the_cut_is_not_classified():
    assert C.has_post_cut_content(EMPTY_POST_CUT) is False
    assert C.has_post_cut_content(SCAFFOLDED) is True


def test_enrichment_only_post_cut_content_still_counts():
    """Screen activity after the cut is a pedagogical move, not emptiness."""
    screen_only = dict(SCAFFOLDED, post_cut_rows=1, post_cut_dialogue_rows=0)

    assert C.has_post_cut_content(screen_only) is True


def test_an_excerpt_predating_the_field_is_classified():
    assert C.has_post_cut_content({"moment_id": "old"}) is True


def test_no_entries_are_built_for_an_empty_post_cut_moment():
    entries, counts = C.build_entries([SCAFFOLDED, EMPTY_POST_CUT], PROMPTS)

    assert {e["key"] for e in entries} == {"action__aaa", "overscaffold__aaa"}
    assert counts["no_post_cut_content"] == 1


def test_skipped_moment_still_gets_a_record_naming_the_reason():
    record = C.build_record(EMPTY_POST_CUT, RAW, CFG, PROMPTS)

    assert record["classified"] is False
    assert record["skipped"] == "no_post_cut_content"
    assert record["action_direction"] is None
    assert record["over_scaffolding"] is None
    assert record["usage"] == C.ZERO_USAGE
    assert record["labels"] == EMPTY_POST_CUT["labels"]


def test_skipped_moments_are_not_counted_as_parse_failures(monkeypatch):
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: {})

    out, counts = C.classify({"dev": [EMPTY_POST_CUT]}, CFG, PROMPTS)

    assert counts["action_direction_unparsed"] == 0
    assert len(out["dev"]) == 1


def test_report_names_the_skipped_moments(monkeypatch, capsys):
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)

    out, counts = C.classify({"dev": [SCAFFOLDED, EMPTY_POST_CUT]}, CFG, PROMPTS)

    assert "1 moment(s) not classified" in C.report(out, counts, dry_run=False)


def test_report_says_why_over_scaffolding_was_not_asked(monkeypatch, capsys):
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)

    out, counts = C.classify(
        {"dev": [SCAFFOLDED, UNSCAFFOLDED, OVERSCAFFOLDED]}, CFG, PROMPTS
    )
    text = C.report(out, counts, dry_run=False)

    assert "asked on 2 moment(s); 1 not asked (gold says no scaffolding here)" in text


def test_missing_field_warns_with_the_rebuild_command(caplog):
    with caplog.at_level("WARNING"):
        C.build_entries(
            [
                {
                    "moment_id": "old",
                    "labels": {},
                    "excerpts": {C.EXCERPT_WIDTH: {"excerpt": "x"}},
                }
            ],
            PROMPTS,
        )

    assert "v2.common.excerpts" in caplog.text


# ===========================================================================
# Excerpt rendering the prompts read
# ===========================================================================


def test_both_prompts_are_filled_from_the_20_turn_window_by_default():
    """By default both passes read the 20-turn lead-up, not the whole session."""
    entries, _ = C.build_entries([SCAFFOLDED], PROMPTS)
    by_key = {
        e["key"]: e["request"]["contents"][0]["parts"][0]["text"] for e in entries
    }

    assert "wide lead-up" in by_key["action__aaa"]
    assert "wide lead-up" in by_key["overscaffold__aaa"]
    assert "whole transcript" not in by_key["overscaffold__aaa"]


def test_excerpt_at_defaults_to_the_20_turn_rendering():
    assert C.EXCERPT_WIDTH == "20"
    assert C.excerpt_at(SCAFFOLDED).startswith("wide lead-up")
    assert C.excerpt_at(SCAFFOLDED, "full").startswith("whole transcript")


def test_a_missing_width_names_the_rebuild_command():
    """An excerpt file lacking the requested width must not silently fall back."""
    windowed_only = dict(SCAFFOLDED, excerpts={"5": {"excerpt": "x"}})

    with pytest.raises(KeyError, match="v2.common.excerpts --context-turns 20"):
        C.excerpt_at(windowed_only)


def test_the_widths_each_pass_used_are_recorded():
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)

    assert record["context_turns"] == {
        "action_direction": "20",
        "over_scaffolding": "20",
    }


def test_print_labels_each_prompt_with_the_rendering_it_read(tmp_path, capsys):
    C.main(["--excerpt-dir", _write_excerpts(tmp_path), "--print", "aaa"])
    out = capsys.readouterr().out

    assert out.count(f"(@{C.EXCERPT_WIDTH} excerpt)") == 2


def test_context_turns_fills_both_prompts_from_that_window():
    entries, _ = C.build_entries([SCAFFOLDED], PROMPTS, width="20")
    texts = [e["request"]["contents"][0]["parts"][0]["text"] for e in entries]

    assert len(texts) == 2
    assert all("wide lead-up" in t and "whole transcript" not in t for t in texts)


def test_context_turns_is_recorded_and_files_the_round_apart(tmp_path, monkeypatch):
    """A full-transcript round must not land on, or read as, the default one."""
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"
    args = ["--excerpt-dir", _write_excerpts(tmp_path), "--out-dir", str(out_dir)]

    assert C.main(args) == 0
    assert C.main(args + ["--context-turns", "full"]) == 0

    (whole,) = out_dir.glob("*/*/full/dev.jsonl")
    assert (whole.parent.parent / "20" / "dev.jsonl").exists()
    record = json.loads(whole.read_text(encoding="utf-8").splitlines()[0])
    assert record["context_turns"] == {
        "action_direction": "full",
        "over_scaffolding": "full",
    }


@pytest.mark.parametrize("value", ["0", "-5", "wide"])
def test_context_turns_rejects_what_is_not_a_width(value):
    with pytest.raises(SystemExit):
        C.build_parser().parse_args(["--context-turns", value])


def test_context_turns_is_normalised_to_the_excerpt_key():
    assert C.build_parser().parse_args(["--context-turns", "020"]).context_turns == "20"
    assert C.build_parser().parse_args([]).context_turns == "20"
    assert (
        C.build_parser().parse_args(["--context-turns", "full"]).context_turns == "full"
    )


# ===========================================================================
# Overwrite protection
# ===========================================================================


def test_a_second_round_refuses_to_replace_the_first(tmp_path, monkeypatch):
    """Predictions cost money to make; a re-run must not silently discard them."""
    excerpt_dir = _write_excerpts(tmp_path)
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"
    # Version pinned: what is under test is the refusal, not which prompts ran.
    argv = [
        "--excerpt-dir",
        excerpt_dir,
        "--out-dir",
        str(out_dir),
        "--prompt-version",
        "1",
    ]

    assert C.main(argv) == 0
    written = (out_dir / "claude-opus-5-5" / "1" / "20" / "dev.jsonl").read_text(
        encoding="utf-8"
    )

    with pytest.raises(FileExistsError, match="--overwrite"):
        C.main(argv)

    assert (out_dir / "claude-opus-5-5" / "1" / "20" / "dev.jsonl").read_text(
        encoding="utf-8"
    ) == written


def test_the_refusal_comes_before_the_batch_is_submitted(tmp_path, monkeypatch):
    """Refusing after the round would have already spent the money it protects."""
    excerpt_dir = _write_excerpts(tmp_path)
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"
    argv = ["--excerpt-dir", excerpt_dir, "--out-dir", str(out_dir)]
    assert C.main(argv) == 0

    def _boom(*args, **kwargs):
        raise AssertionError("submitted a batch it was going to refuse to write")

    monkeypatch.setattr(C, "run_entries", _boom)
    with pytest.raises(FileExistsError):
        C.main(argv)


def test_overwrite_replaces_the_earlier_round(tmp_path, monkeypatch):
    excerpt_dir = _write_excerpts(tmp_path)
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    out_dir = tmp_path / "out"
    argv = [
        "--excerpt-dir",
        excerpt_dir,
        "--out-dir",
        str(out_dir),
        "--prompt-version",
        "1",
    ]

    assert C.main(argv) == 0
    assert C.main(argv + ["--overwrite"]) == 0
    assert (out_dir / "claude-opus-5-5" / "1" / "20" / "dev.jsonl").exists()


def test_a_new_prompt_version_is_not_an_overwrite(tmp_path, monkeypatch):
    """The version directory is what keeps a revision from clobbering the last."""
    excerpt_dir = _write_excerpts(tmp_path)
    monkeypatch.setattr(C, "run_entries", lambda entries, cfg, batch_id=None, **kw: RAW)
    monkeypatch.setattr(
        C,
        "load_prompt_set",
        lambda version: C.PromptSet(
            version=version, paths=PROMPTS.paths, templates=PROMPTS.templates
        ),
    )
    out_dir = tmp_path / "out"
    argv = ["--excerpt-dir", excerpt_dir, "--out-dir", str(out_dir)]

    assert C.main(argv + ["--prompt-version", "1"]) == 0
    assert C.main(argv + ["--prompt-version", "2"]) == 0

    assert (out_dir / "claude-opus-5-5" / "1" / "20" / "dev.jsonl").exists()
    assert (out_dir / "claude-opus-5-5" / "2" / "20" / "dev.jsonl").exists()


# ===========================================================================
# Running a subset of the passes
# ===========================================================================

OVER_ONLY = ("over_scaffolding",)


def test_an_over_scaffolding_only_round_sends_no_action_requests():
    entries, counts = C.build_entries([SCAFFOLDED, UNSCAFFOLDED], PROMPTS, OVER_ONLY)

    assert {entry["key"] for entry in entries} == {"overscaffold__aaa"}
    assert counts["action_direction"] == 0
    assert counts["over_scaffolding_not_asked"] == 1


def test_an_action_only_round_sends_no_over_scaffolding_requests():
    entries, counts = C.build_entries(
        [SCAFFOLDED, UNSCAFFOLDED], PROMPTS, ("action_direction",)
    )

    assert {entry["key"] for entry in entries} == {"action__aaa", "action__bbb"}
    assert counts["over_scaffolding_not_asked"] == 0


def test_a_pass_that_was_not_run_is_recorded_as_such():
    record = C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS, OVER_ONLY)

    assert record["passes"] == ["over_scaffolding"]
    assert record["action_direction"] is None
    assert record["over_scaffolding"]["over_scaffolding"] is True
    assert record["usage"]["total_tokens"] == 6


def test_a_full_round_records_both_passes():
    assert C.build_record(SCAFFOLDED, RAW, CFG, PROMPTS)["passes"] == list(C.PASSES)


def test_an_over_scaffolding_only_round_runs_and_writes(tmp_path, monkeypatch, capsys):
    sent = []

    def _run(entries, cfg, batch_id=None, **kw):
        sent.extend(entry["key"] for entry in entries)
        return RAW

    monkeypatch.setattr(C, "run_entries", _run)
    out_dir = tmp_path / "out"

    code = C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--out-dir",
            str(out_dir),
            "--passes",
            "over_scaffolding",
        ]
    )

    assert code == 0
    assert sent == ["overscaffold__aaa"]
    assert "passes:  over_scaffolding only" in capsys.readouterr().out
    (path,) = out_dir.glob("*/*/*/dev.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["action_direction"] for r in records] == [None, None]
    assert records[0]["prompt_slots"]["over_scaffolding"]["descriptions"] == (
        FACET_BULLETS
    )


def test_the_student_state_is_not_read_when_no_prompt_needs_it(tmp_path, monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("no {descriptions} slot is filled on this round")

    monkeypatch.setattr(C, "load_student_state", _boom)

    code = C.main(
        [
            "--excerpt-dir",
            _write_excerpts(tmp_path),
            "--passes",
            "action_direction",
            "--dry-run",
        ]
    )
    assert code == 0
