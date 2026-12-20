"""Tests for v2 moment-excerpt rendering."""

import json

import pytest

from tutormoments_build.v2.common import excerpts as E


def _dialogue(index, turn_number, role, text):
    return {
        "index": index,
        "role": role,
        "text": f"[{role}] {text}",
        "type": "dialogue",
        "timestamp": "",
        "turn_number": turn_number,
    }


def _enrichment(index, kind, text, role="TUTOR"):
    return {
        "index": index,
        "role": role,
        "text": f"[{kind}] {text}",
        "type": f"[{kind}]",
        "timestamp": "",
        "turn_number": None,
    }


def _rows(raw):
    """Normalise raw export rows the way TranscriptIndex does before rendering."""
    return [
        {
            "turn_index": row["index"],
            "turn_number": row["turn_number"],
            "role": row["role"],
            "text": row["text"],
            "type": row["type"],
            "timestamp": row["timestamp"],
        }
        for row in raw
    ]


# rows 0-8: dialogue turns 1-5 with screen activity interleaved after turn 3.
SAMPLE = _rows(
    [
        _dialogue(0, 1, "TUTOR", "What is half of six?"),
        _dialogue(1, 2, "STUDENT", "Three?"),
        _dialogue(2, 3, "TUTOR", "How did you get that?"),
        _enrichment(3, "SCREEN INTERACTION", "Student selects 3.", role="STUDENT"),
        _enrichment(4, "SCREEN UPDATE", "The option turns green."),
        _dialogue(5, 4, "STUDENT", "I split it in two."),
        _enrichment(6, "PAUSE", "The student is thinking."),
        _dialogue(7, 5, "TUTOR", "Nice work."),
        _enrichment(8, "PROBLEM CHANGE", "A new problem loads."),
    ]
)


def _boundaries(start_index, cut_index, end_index, start_turn, cut_turn, end_turn):
    return {
        "start_index": start_index,
        "cut_index": cut_index,
        "end_index": end_index,
        "start_turn": start_turn,
        "cut_turn": cut_turn,
        "end_turn": end_turn,
    }


# ===========================================================================
# Lead-up window
# ===========================================================================


class TestContextStart:
    def test_counts_dialogue_turns_not_rows(self):
        """Two turns of lead-up before row 7 reaches turn 3, carrying its enrichments."""
        assert E.context_start(SAMPLE, 7, 2) == 2

    def test_zero_turns_opens_on_the_moment(self):
        assert E.context_start(SAMPLE, 7, 0) == 7

    def test_opens_on_a_turn_not_mid_enrichment_run(self):
        """Row 5 (turn 4) is preceded by two enrichments; one turn back is turn 3."""
        assert E.context_start(SAMPLE, 5, 1) == 2

    def test_runs_out_of_transcript(self):
        assert E.context_start(SAMPLE, 5, 99) == 0

    def test_max_context_rows_clamps(self):
        assert E.context_start(SAMPLE, 7, 5, max_context_rows=2) == 5

    def test_max_context_rows_does_not_widen(self):
        """The cap is a ceiling; it never reaches further back than the turns do."""
        assert E.context_start(SAMPLE, 7, 1, max_context_rows=99) == 5

    def test_full_opens_on_row_zero(self):
        assert E.context_start(SAMPLE, 7, E.FULL) == 0

    def test_full_ignores_the_row_cap(self):
        """An unbounded lead-up is the point of the width; a cap would quietly
        turn it back into a window."""
        assert E.context_start(SAMPLE, 7, E.FULL, max_context_rows=2) == 0


# ===========================================================================
# Row formatting
# ===========================================================================


class TestFormatRow:
    def test_dialogue_drops_the_repeated_role_tag(self):
        assert E.format_row(SAMPLE[0]) == "Turn 1. TUTOR: What is half of six?"

    def test_enrichment_keeps_its_tag_and_gets_no_turn_number(self):
        assert E.format_row(SAMPLE[3]) == "[SCREEN INTERACTION] Student selects 3."

    def test_disagreeing_tag_is_left_visible(self):
        row = dict(SAMPLE[0], role="STUDENT")
        assert E.format_row(row) == "Turn 1. STUDENT: [TUTOR] What is half of six?"


# ===========================================================================
# Excerpt rendering
# ===========================================================================


class TestRenderExcerpt:
    def test_window_runs_from_lead_up_to_end_and_stops(self):
        text, first = E.render_excerpt(
            SAMPLE, _boundaries(5, 6, 7, 4, 4, 5), context_turns=2
        )
        assert first == 2
        assert text.splitlines() == [
            "Turn 3. TUTOR: How did you get that?",
            "[SCREEN INTERACTION] Student selects 3.",
            "[SCREEN UPDATE] The option turns green.",
            "Turn 4. STUDENT: I split it in two.",
            "[PAUSE] The student is thinking.",
            ">>> CUT POINT <<<",
            "Turn 5. TUTOR: Nice work.",
        ]

    def test_nothing_after_the_end_row(self):
        """Row 8 exists but is never rendered -- there is no trailing window."""
        text, _ = E.render_excerpt(
            SAMPLE, _boundaries(5, 6, 7, 4, 4, 5), context_turns=2
        )
        assert "PROBLEM CHANGE" not in text
        assert text.endswith("Turn 5. TUTOR: Nice work.")

    def test_elided_lead_up_is_not_announced(self):
        """The excerpt opens where the window opens, with no omission header."""
        text, first = E.render_excerpt(
            SAMPLE, _boundaries(5, 6, 7, 4, 4, 5), context_turns=2
        )
        assert first == 2
        assert "omitted" not in text
        assert text.startswith("Turn 3. TUTOR:")

    def test_full_context_opens_on_the_first_row(self):
        text, first = E.render_excerpt(
            SAMPLE, _boundaries(5, 5, 7, 4, 4, 5), context_turns=99
        )
        assert first == 0
        assert text.startswith("Turn 1. TUTOR:")

    def test_enrichment_only_moment_survives(self):
        """The all-screen-activity case: every turn number collapses onto one
        dialogue turn, and only the index span carries the moment's extent."""
        text, _ = E.render_excerpt(
            SAMPLE, _boundaries(3, 3, 4, 3, 3, 3), context_turns=0
        )
        assert text.splitlines() == [
            "[SCREEN INTERACTION] Student selects 3.",
            ">>> CUT POINT <<<",
            "[SCREEN UPDATE] The option turns green.",
        ]

    def test_cut_on_the_last_row_leaves_the_marker_trailing(self):
        """A moment whose cut is its final row has no post-cut content at all,
        so the excerpt ends on the marker with nothing under it."""
        text, _ = E.render_excerpt(
            SAMPLE, _boundaries(5, 7, 7, 4, 5, 5), context_turns=0
        )
        assert text.splitlines()[-2:] == [
            "Turn 5. TUTOR: Nice work.",
            ">>> CUT POINT <<<",
        ]

    def test_window_is_measured_back_from_the_cut_not_the_moment_start(self):
        """Moment opens at row 5 (turn 4) and cuts at row 7 (turn 5). One turn of
        lead-up counts back from the CUT, reaching turn 4 -- the moment's own
        first turn -- so nothing before the moment is pulled in."""
        text, first = E.render_excerpt(
            SAMPLE, _boundaries(5, 7, 7, 4, 5, 5), context_turns=1
        )
        assert first == 5
        assert text.startswith("Turn 4. STUDENT: I split it in two.")

        # Anchored on the moment start instead, the same N reaches a turn further
        # back. That difference is the whole point of the change.
        assert E.context_start(SAMPLE, 5, 1) == 2

    def test_pre_cut_context_is_the_same_whatever_the_moment_length(self):
        """Two moments sharing a cut but opening at different rows see identical
        text before it -- the window is the cut's, not the moment's. This holds
        in both directions: a longer pre-cut run does not widen the window
        either, per test_window_may_open_inside_the_moment."""
        opens_late, _ = E.render_excerpt(
            SAMPLE, _boundaries(5, 7, 7, 4, 5, 5), context_turns=2
        )
        opens_earlier, _ = E.render_excerpt(
            SAMPLE, _boundaries(3, 7, 7, 3, 5, 5), context_turns=2
        )

        def before_cut(text):
            return text.split(">>> CUT POINT <<<")[0]

        assert before_cut(opens_late) == before_cut(opens_earlier)
        assert before_cut(opens_late).startswith("Turn 3. TUTOR:")

    def test_window_may_open_inside_the_moment(self):
        """A moment whose pre-cut run is longer than the window opens mid-moment:
        the width is counted from the cut, and the annotated start does not hold
        it open. Rows 1-6 are inside this moment and none of them is rendered."""
        text, first = E.render_excerpt(
            SAMPLE, _boundaries(1, 7, 7, 2, 5, 5), context_turns=0
        )
        assert first == 7
        assert text.startswith("Turn 5. TUTOR: Nice work.")
        assert "Turn 2. STUDENT: Three?" not in text

    def test_a_width_wider_than_the_moment_still_reaches_back_before_it(self):
        """Opening inside the moment is a consequence of the width, not a new
        ceiling: the same moment at a wide enough width opens before its start."""
        _, first = E.render_excerpt(
            SAMPLE, _boundaries(1, 7, 7, 2, 5, 5), context_turns=99
        )
        assert first == 0

    def test_full_renders_the_transcript_from_its_first_row(self):
        """No window at all: everything before the cut is there, and the excerpt
        still stops at the moment's last row."""
        text, first = E.render_excerpt(
            SAMPLE, _boundaries(5, 6, 7, 4, 4, 5), context_turns=E.FULL
        )
        assert first == 0
        assert text.startswith("Turn 1. TUTOR:")
        assert text.splitlines()[-1] == E.format_row(SAMPLE[7])

    def test_full_opens_before_a_moment_a_window_would_open_inside(self):
        _, first = E.render_excerpt(
            SAMPLE, _boundaries(1, 7, 7, 2, 5, 5), context_turns=E.FULL
        )
        assert first == 0

    def test_out_of_range_boundaries_raise(self):
        with pytest.raises(IndexError, match="outside the transcript"):
            E.render_excerpt(SAMPLE, _boundaries(5, 6, 99, 4, 4, 5))


# ===========================================================================
# Record assembly
# ===========================================================================


class TestBuildRecord:
    def _moment(self, **kw):
        moment = {
            "moment_id": "m1",
            "transcript_id": "t1",
            "split": "dev",
            "labels": {"scaffolding_present": True},
            **_boundaries(5, 6, 7, 4, 4, 5),
        }
        moment.update(kw)
        return moment

    def test_counts_and_labels(self):
        record = E.build_record(self._moment(), SAMPLE, "conv-1", context_widths=(2,))
        assert record["conversation_id"] == "conv-1"
        assert record["moment_rows"] == 3
        assert record["moment_dialogue_rows"] == 2
        assert record["moment_enrichment_rows"] == 1
        assert record["post_cut_rows"] == 1
        assert record["post_cut_dialogue_rows"] == 1
        assert record["labels"] == {"scaffolding_present": True}
        assert record["situation_type"] is None

        rendered = record["excerpts"]["2"]
        assert rendered["context_start_index"] == 2
        assert rendered["context_rows"] == 4  # rows 2-5, everything before the cut
        assert rendered["opens_inside_moment"] is False
        assert rendered["excerpt"].startswith("Turn 3. TUTOR:")
        assert "omitted" not in rendered["excerpt"]

    def test_carries_the_situation_type(self):
        record = E.build_record(
            self._moment(situation_type="rigor_maj"),
            SAMPLE,
            "conv-1",
            context_widths=(2,),
        )
        assert record["situation_type"] == "rigor_maj"

    def test_one_rendering_per_width_keyed_by_width(self):
        record = E.build_record(self._moment(), SAMPLE, "conv-1", context_widths=(2, 1))

        assert sorted(record["excerpts"]) == ["1", "2"]
        assert record["excerpts"]["2"]["context_turns"] == 2
        assert record["excerpts"]["1"]["context_turns"] == 1

    def test_full_is_keyed_by_name_not_a_turn_count(self):
        record = E.build_record(
            self._moment(), SAMPLE, "conv-1", context_widths=(E.FULL, 1)
        )
        rendered = record["excerpts"]["full"]

        assert sorted(record["excerpts"]) == ["1", "full"]
        assert rendered["context_turns"] is None
        assert rendered["context_start_index"] == 0
        assert rendered["opens_inside_moment"] is False
        assert rendered["excerpt"].startswith("Turn 1. TUTOR:")

    def test_full_is_built_by_default(self):
        """classify_excerpts reads this rendering and nothing else."""
        assert E.FULL in E.DEFAULT_CONTEXT_WIDTHS
        record = E.build_record(self._moment(), SAMPLE, "conv-1")
        assert "full" in record["excerpts"]

    def test_a_narrower_width_opens_later(self):
        record = E.build_record(self._moment(), SAMPLE, "conv-1", context_widths=(2, 1))
        wide, narrow = record["excerpts"]["2"], record["excerpts"]["1"]

        assert narrow["context_start_index"] > wide["context_start_index"]
        assert narrow["context_rows"] < wide["context_rows"]
        assert len(narrow["excerpt"]) < len(wide["excerpt"])

    def test_a_window_opening_inside_the_moment_is_recorded_as_such(self):
        """The flag is what a later round reads to tell how much of the
        annotated moment a given prompt actually saw."""
        moment = self._moment(**_boundaries(1, 7, 7, 2, 5, 5))
        record = E.build_record(moment, SAMPLE, "conv-1", context_widths=(1, 99))

        assert record["excerpts"]["1"]["opens_inside_moment"] is True
        assert record["excerpts"]["99"]["opens_inside_moment"] is False
        assert record["excerpts"]["1"]["context_rows"] >= 0

    def test_width_independent_fields_are_not_repeated_per_width(self):
        record = E.build_record(self._moment(), SAMPLE, "conv-1", context_widths=(2, 1))

        assert "excerpt" not in record
        assert "context_rows" not in record
        for rendered in record["excerpts"].values():
            assert "labels" not in rendered
            assert "moment_rows" not in rendered


# ===========================================================================
# Reporting
# ===========================================================================


class TestInsideMomentReport:
    def _record(self, *flags):
        return {
            "excerpts": {
                str(width): {"opens_inside_moment": flag}
                for width, flag in zip((20, 5), flags)
            }
        }

    def test_counts_per_width_across_every_split(self):
        out = {
            "dev": [self._record(False, True), self._record(False, False)],
            "test": [self._record(True, True)],
        }

        lines = E._inside_moment_lines(out, ["20", "5"])

        assert "windows opening inside the moment:" in lines[1]
        assert lines[2].split() == ["@20", "1", "of", "3", "(33%)"]
        assert lines[3].split() == ["@5", "2", "of", "3", "(67%)"]

    def test_full_is_reported_widest_first(self):
        out = {"dev": [self._record(False, True)]}
        widths = E.sort_widths(["5", "full", "20"])

        assert widths == ["full", "20", "5"]
        assert E._inside_moment_lines(out, ["20"])[2].split()[0] == "@20"

    def test_no_records_no_section(self):
        assert E._inside_moment_lines({"dev": []}, ["20"]) == []


# ===========================================================================
# Turn -> row resolution
# ===========================================================================


def _turn_rows(rows):
    spans = {}
    for row in rows:
        if row["turn_number"] is not None:
            first = spans.get(row["turn_number"], (row["turn_index"],))[0]
            spans[row["turn_number"]] = (first, row["turn_index"])
    return spans


class TestResolveBoundaries:
    def test_turns_resolve_to_rows_past_the_enrichments(self):
        """Turn 4 is row 5 once the two enrichments before it are counted."""
        moment = {"start_turn": 3, "cut_turn": 4, "end_turn": 5}
        assert E.resolve_boundaries(moment, _turn_rows(SAMPLE)) == {
            "start_index": 2,
            "cut_index": 5,
            "end_index": 7,
        }

    def test_an_edge_on_no_row_raises(self):
        moment = {"start_turn": 9, "cut_turn": 9, "end_turn": 9}
        with pytest.raises(IndexError, match="start_index"):
            E.resolve_boundaries(moment, _turn_rows(SAMPLE))


# ===========================================================================
# Building across providers
# ===========================================================================


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _turn(number, role, text):
    return {"turn_number": number, "role": role, "text": text, "start_seconds": number}


class TestBuildAcrossProviders:
    """Provider A's export lists enrichments beside its turns; provider C's has none."""

    @pytest.fixture
    def sources(self, tmp_path):
        turns = [
            _turn(1, "tutor", "[TUTOR] What is half of six?"),
            _turn(2, "student", "[STUDENT] Three?"),
            _turn(3, "tutor", "[TUTOR] How did you get that?"),
        ]
        a = tmp_path / "tutoring_provider_a.jsonl"
        c = tmp_path / "tutoring_provider_c.jsonl"
        _write_jsonl(
            a,
            [
                {
                    "transcript_id": "ta",
                    "turns": turns,
                    "enrichments": [
                        {
                            "enrichment_number": 1,
                            "before_turn": 3,
                            "type": "screen_update",
                            "content": "The option turns green.",
                            "start_seconds": 2,
                        }
                    ],
                }
            ],
        )
        _write_jsonl(c, [{"transcript_id": "tc", "turns": turns}])

        gt = tmp_path / "gt"
        gt.mkdir()
        moment = {
            "split": "dev",
            "start_turn": 2,
            "cut_turn": 2,
            "end_turn": 3,
            "labels": {},
        }
        _write_jsonl(
            gt / "dev.jsonl",
            [
                moment
                | {
                    "moment_id": "ma",
                    "source": "tutoring_provider_a",
                    "transcript_id": "ta",
                },
                moment
                | {
                    "moment_id": "mc",
                    "source": "tutoring_provider_c",
                    "transcript_id": "tc",
                },
                # Provider C's transcript, but filed under A: must not be found.
                moment
                | {
                    "moment_id": "mx",
                    "source": "tutoring_provider_a",
                    "transcript_id": "tc",
                },
                moment
                | {
                    "moment_id": "mz",
                    "source": "tutoring_provider_z",
                    "transcript_id": "tz",
                },
            ],
        )
        return str(gt), [str(a), str(c)]

    def test_each_moment_is_read_from_its_own_providers_file(self, sources):
        out, dropped = E.build(*sources, context_widths=(E.FULL,))
        by_id = {r["moment_id"]: r for r in out["dev"]}

        assert sorted(by_id) == ["ma", "mc"]
        assert by_id["ma"]["source"] == "tutoring_provider_a"
        assert by_id["mc"]["source"] == "tutoring_provider_c"
        assert dropped == {
            "transcript_not_in_export": 1,
            "no_transcripts_for_source": 1,
        }

    def test_enrichments_render_only_where_the_provider_has_them(self, sources):
        out, _ = E.build(*sources, context_widths=(E.FULL,))
        by_id = {r["moment_id"]: r for r in out["dev"]}
        a, c = by_id["ma"], by_id["mc"]

        assert a["excerpts"]["full"]["excerpt"].splitlines() == [
            "Turn 1. TUTOR: What is half of six?",
            "Turn 2. STUDENT: Three?",
            ">>> CUT POINT <<<",
            "[SCREEN UPDATE] The option turns green.",
            "Turn 3. TUTOR: How did you get that?",
        ]
        assert (a["cut_index"], a["end_index"]) == (1, 3)
        assert a["moment_enrichment_rows"] == 1

        assert "SCREEN" not in c["excerpts"]["full"]["excerpt"]
        assert (c["cut_index"], c["end_index"]) == (1, 2)
        assert c["moment_enrichment_rows"] == 0

    def test_report_breaks_each_split_down_by_provider(self, sources):
        out, dropped = E.build(*sources, context_widths=(E.FULL,))
        text = E.report(out, dropped, dry_run=True)

        assert any(
            line.split()[:3] == ["dev", "tutoring_provider_c", "1"]
            for line in text.splitlines()
        )

    def test_two_files_for_one_provider_is_an_error(self, sources):
        gt, (a, _) = sources
        with pytest.raises(ValueError, match="tutoring_provider_a"):
            E.build(gt, [a, a])

    def test_tutor_turns_are_counted_for_the_moments_that_resolve(self, sources):
        """One tutor turn after the cut in each provider's moment, the screen
        update before it in A not counted; unresolved moments are left out."""
        assert E.tutor_turns_by_moment(*sources) == {"ma": 1, "mc": 1}

    def test_every_record_names_the_inputs_it_was_built_from(self, sources):
        gt, (a, c) = sources
        out, _ = E.build(gt, [a, c], context_widths=(E.FULL,))
        release = out["dev"][0]["release"]

        assert release["build_id"] is None  # loose files, not a release build
        assert set(release["files"]) == {f"{gt}/dev.jsonl", a, c}
        assert all(r["release"] == release for r in out["dev"])


class TestBuildFromARelease:
    """Inputs inside a release build are recorded by build ID and release path."""

    def test_records_the_build_and_its_release_paths(self, tmp_path):
        import hashlib

        build = tmp_path / "builds" / "20261124T2322Z-081a944"
        (build / "benchmark").mkdir(parents=True)
        (build / "transcripts").mkdir()
        transcript = {
            "transcript_id": "tc",
            "turns": [_turn(1, "tutor", "Hi"), _turn(2, "student", "Hello")],
        }
        moment = {
            "moment_id": "mc",
            "source": "tutoring_provider_c",
            "transcript_id": "tc",
            "split": "dev",
            "start_turn": 1,
            "cut_turn": 1,
            "end_turn": 2,
            "labels": {},
        }
        _write_jsonl(build / "transcripts/tutoring_provider_c.jsonl", [transcript])
        _write_jsonl(build / "benchmark/dev.jsonl", [moment])
        files = {
            p: {"sha256": hashlib.sha256((build / p).read_bytes()).hexdigest()}
            for p in ("benchmark/dev.jsonl", "transcripts/tutoring_provider_c.jsonl")
        }
        (build / "manifest.json").write_text(
            json.dumps({"build_id": "20261124T2322Z-081a944", "files": files})
        )

        out, _ = E.build(
            str(build / "benchmark"),
            [str(build / "transcripts/tutoring_provider_c.jsonl")],
            context_widths=(E.FULL,),
        )

        assert out["dev"][0]["release"] == {
            "build_id": "20261124T2322Z-081a944",
            "pinned": True,
            "files": {p: e["sha256"] for p, e in files.items()},
        }

    def test_a_build_that_was_never_pulled_says_how_to_get_it(self, tmp_path):
        build = tmp_path / "builds" / "20261124T2322Z-081a944"
        with pytest.raises(FileNotFoundError, match="release pull"):
            E.build(
                str(build / "benchmark"),
                [str(build / "transcripts/tutoring_provider_c.jsonl")],
            )


class TestDefaults:
    def test_read_the_pinned_release_build(self):
        from tutormoments_build.v2.common import release_data

        assert E.DEFAULT_GROUND_TRUTH_DIR == release_data.build_path("benchmark")
        assert E.DEFAULT_TRANSCRIPTS == (
            release_data.build_path("transcripts", "tutoring_provider_a.jsonl"),
            release_data.build_path("transcripts", "tutoring_provider_c.jsonl"),
        )

    def test_splits_are_the_releases_dev_and_test(self):
        assert E.SPLIT_STEMS == ("dev", "test")


# ===========================================================================
# Tutor turns after the cut
# ===========================================================================


def _role_rows(roles):
    """Rows by role; ``ENR`` is an enrichment, which has no turn number."""
    return [
        {"turn_number": None, "role": "", "text": "[PAUSE] 2s"}
        if role == "ENR"
        else {"turn_number": i, "role": role, "text": "x"}
        for i, role in enumerate(roles)
    ]


class TestCountTutorTurns:
    def test_a_run_of_tutor_rows_is_one_turn(self):
        rows = _role_rows(["STUDENT", "TUTOR", "TUTOR", "STUDENT", "TUTOR"])
        assert E.count_tutor_turns(rows, 0, 4) == 2

    def test_an_enrichment_does_not_split_a_tutor_turn(self):
        rows = _role_rows(["STUDENT", "TUTOR", "ENR", "TUTOR"])
        assert E.count_tutor_turns(rows, 0, 3) == 1

    def test_an_unattributed_row_ends_a_tutor_turn(self):
        rows = _role_rows(["STUDENT", "TUTOR", "UNATTRIBUTED", "TUTOR"])
        assert E.count_tutor_turns(rows, 0, 3) == 2

    def test_a_tutor_run_across_the_cut_counts_from_the_cut(self):
        rows = _role_rows(["TUTOR", "TUTOR", "STUDENT"])
        assert E.count_tutor_turns(rows, 0, 2) == 1

    def test_only_rows_through_the_end_count(self):
        rows = _role_rows(["STUDENT", "TUTOR", "STUDENT", "TUTOR"])
        assert E.count_tutor_turns(rows, 0, 2) == 1


# ===========================================================================
# Loading and writing
# ===========================================================================


class TestLoadGroundTruth:
    def test_reads_both_splits(self, tmp_path):
        (tmp_path / "dev.jsonl").write_text('{"moment_id": "a"}\n\n')
        (tmp_path / "test.jsonl").write_text('{"moment_id": "b"}\n')
        loaded = E.load_ground_truth(str(tmp_path))
        assert loaded == {
            "dev": [{"moment_id": "a"}],
            "test": [{"moment_id": "b"}],
        }

    def test_missing_split_is_skipped_not_fatal(self, tmp_path):
        (tmp_path / "test.jsonl").write_text('{"moment_id": "b"}\n')
        assert list(E.load_ground_truth(str(tmp_path))) == ["test"]

    def test_no_splits_at_all_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no ground-truth splits"):
            E.load_ground_truth(str(tmp_path))


def test_write_split_is_atomic_and_roundtrips(tmp_path):
    out = tmp_path / "excerpts"
    path = E.write_split(str(out), "dev", [{"moment_id": "a", "excerpt": "x"}])
    assert not (out / "dev.jsonl.tmp").exists()
    with open(path, encoding="utf-8") as fh:
        assert [json.loads(line) for line in fh] == [{"moment_id": "a", "excerpt": "x"}]


# ===========================================================================
# CLI
# ===========================================================================


class TestContextWidthArg:
    def test_full_parses_to_the_sentinel(self):
        args = E.build_parser().parse_args(["--context-turns", "full", "20"])
        assert args.context_turns == [E.FULL, 20]

    def test_transcripts_default_to_both_providers(self):
        args = E.build_parser().parse_args([])
        assert [E.source_of_transcripts(p) for p in args.transcripts] == [
            "tutoring_provider_a",
            "tutoring_provider_c",
        ]

    def test_a_non_width_is_rejected(self):
        import argparse

        with pytest.raises(argparse.ArgumentTypeError, match="turn count"):
            E.context_width("wide")
