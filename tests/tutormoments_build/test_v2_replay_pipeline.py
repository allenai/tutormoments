import json

import pytest

from tutormoments_build.v2.replays import (
    classify_replays,
    finetuned_student,
    replay_pipeline,
    replay_prompts,
    replays,
    scoring,
    taxonomy_replays,
)

TUTOR_VERSION = replay_prompts.load_tutor_prompts().version
STUDENT_VERSION = replay_prompts.load_student_prompts().version


def write(path, moment_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"moment_id": m}) + "\n" for m in moment_ids))


def test_plan_paths_follow_each_scripts_naming():
    (run,) = replay_pipeline.plan(["gemini-4-carbon"], ["plain"], 3)
    assert run.replays == (
        f"outputs/v2_replays/gemini-4-carbon/plain_v{TUTOR_VERSION}/n3/"
        f"student-gemini-4-carbon_sp{STUDENT_VERSION}.jsonl"
    )
    assert run.classification.startswith(run.replays[: -len(".jsonl")] + "__scorer-")
    assert run.taxonomy.startswith(run.classification[: -len(".jsonl")] + "__taxonomy-")


def test_plan_names_the_consistent_students_own_files():
    (run,) = replay_pipeline.plan(
        ["gemini-4-carbon"], ["plain"], 3, student_prompt="consistent"
    )
    assert run.replays.endswith(
        f"/student-gemini-4-carbon_consistent_sp{STUDENT_VERSION}.jsonl"
    )
    assert run.taxonomy.startswith(run.replays[: -len(".jsonl")] + "__scorer-")


def test_plan_names_the_finetuned_students_own_files():
    settings = finetuned_student.load_settings()
    (run,) = replay_pipeline.plan(
        ["gemini-4-carbon"], ["plain"], 3, student_prompt="finetuned"
    )
    assert run.replays.endswith(
        f"/student-{finetuned_student.short_name(settings)}"
        f"_finetuned_sp{settings['prompt_version']}.jsonl"
    )


def test_pipeline_and_replays_share_their_defaults():
    for module in (replay_pipeline, replays):
        args = module.build_parser().parse_args(["--tutor", "x"])
        assert (args.turns, args.student_prompt) == (3, "consistent")
        args = module.build_parser().parse_args(
            ["--tutor", "x", "--student-prompt", "oracle"]
        )
        assert args.student_prompt == "oracle"


def test_plan_covers_every_arm_and_prompt():
    runs = replay_pipeline.plan(
        ["gemini-4-carbon", "claude-sonnet-5-5"], ["plain", "scaffolding_rigor"], 1
    )
    assert [(r.arm, r.prompt) for r in runs] == [
        ("gemini-4-carbon", "plain"),
        ("gemini-4-carbon", "scaffolding_rigor"),
        ("claude-sonnet-5-5", "plain"),
        ("claude-sonnet-5-5", "scaffolding_rigor"),
    ]


class Fakes:
    """Stand-ins for the four scripts; each writes its output like the real one."""

    def __init__(self, monkeypatch, runs, *, failing_arms=()):
        self.calls = []
        by_replays = {r.replays: r for r in runs}
        by_classification = {r.classification: r for r in runs}

        def fake_replays(argv):
            arm = argv[argv.index("--tutor") + 1]
            prompt = argv[argv.index("--tutor-prompt") + 1]
            self.calls.append(("replays", arm, prompt))
            if arm in failing_arms:
                return 1
            run = next(r for r in runs if (r.arm, r.prompt) == (arm, prompt))
            write(_path(run.replays), ["m1", "m2"])
            return 0

        def fake_classify(argv):
            self.calls.append(("classify", argv))
            write(_path(by_replays[argv[0]].classification), ["m1", "m2"])
            return 0

        def fake_taxonomy(argv):
            self.calls.append(("taxonomy", argv))
            write(_path(by_classification[argv[0]].taxonomy), ["m1", "m2"])
            return 0

        def fake_scoring(argv):
            self.calls.append(("scoring", argv))
            return 0

        monkeypatch.setattr(replays, "main", fake_replays)
        monkeypatch.setattr(classify_replays, "main", fake_classify)
        monkeypatch.setattr(taxonomy_replays, "main", fake_taxonomy)
        monkeypatch.setattr(scoring, "main", fake_scoring)
        monkeypatch.setattr(replay_pipeline, "plan", lambda *a, **k: runs)

    def steps(self, name):
        return [c for c in self.calls if c[0] == name]


def _path(p):
    from pathlib import Path

    return Path(p)


def make_runs(tmp_path, arms=("a",), prompts=("plain",)):
    out = []
    for arm in arms:
        for prompt in prompts:
            base = tmp_path / arm / prompt / "replays"
            out.append(
                replay_pipeline.Run(
                    arm,
                    prompt,
                    f"{base}.jsonl",
                    f"{base}__scorer.jsonl",
                    f"{base}__scorer__taxonomy.jsonl",
                )
            )
    return out


def main(tmp_path, *extra):
    return replay_pipeline.main(["--tutor", "a", *extra])


def test_runs_every_step_then_scores_all_runs_together(tmp_path, monkeypatch):
    runs = make_runs(tmp_path, arms=("a", "b"))
    fakes = Fakes(monkeypatch, runs)
    assert main(tmp_path) == 0
    assert [c[0] for c in fakes.calls] == [
        "replays",
        "classify",
        "taxonomy",
        "replays",
        "classify",
        "taxonomy",
        "scoring",
    ]
    (scoring_call,) = fakes.steps("scoring")
    argv = scoring_call[1]
    assert argv[:2] == [runs[0].classification, runs[1].classification]
    taxonomy_files = argv[argv.index("--taxonomy") + 1 : argv.index("--taxonomy") + 3]
    assert taxonomy_files == [runs[0].taxonomy, runs[1].taxonomy]


def test_current_outputs_are_kept(tmp_path, monkeypatch):
    (run,) = runs = make_runs(tmp_path)
    fakes = Fakes(monkeypatch, runs)
    for path in (run.classification, run.taxonomy):
        write(_path(path), ["m1", "m2"])
    assert main(tmp_path) == 0
    assert fakes.steps("classify") == [] and fakes.steps("taxonomy") == []


def test_stale_output_stops_unless_overwrite_stale(tmp_path, monkeypatch):
    (run,) = runs = make_runs(tmp_path)
    write(_path(run.classification), ["m1"])  # a pilot's, before the full run
    fakes = Fakes(monkeypatch, runs)
    assert main(tmp_path) == 1
    assert fakes.steps("classify") == [] and fakes.steps("scoring") == []

    fakes = Fakes(monkeypatch, runs)
    assert main(tmp_path, "--overwrite-stale") == 0
    (classify_call,) = fakes.steps("classify")
    assert "--overwrite" in classify_call[1]


def test_failed_replays_skip_that_run_only(tmp_path, monkeypatch):
    runs = make_runs(tmp_path, arms=("bad", "good"))
    fakes = Fakes(monkeypatch, runs, failing_arms=("bad",))
    assert main(tmp_path) == 1
    assert [c[1][0] for c in fakes.steps("classify")] == [runs[1].replays]
    (scoring_call,) = fakes.steps("scoring")
    assert runs[0].classification not in scoring_call[1]


def test_dry_run_passes_through_and_does_not_score(tmp_path, monkeypatch):
    runs = make_runs(tmp_path)
    fakes = Fakes(monkeypatch, runs)
    assert main(tmp_path, "--dry-run") == 0
    assert fakes.steps("scoring") == []
    assert all("--dry-run" in c[1] for c in fakes.steps("classify"))


def test_human_reference_is_both_splits_at_the_scorer_settings():
    decisions, actions = replay_pipeline.human_reference()
    scorer = classify_replays.scorer_spec().model
    assert [d.split("/")[-1] for d in decisions] == ["dev.jsonl", "test.jsonl"]
    assert all(f"/{scorer}/" in d and "/20/" in d for d in decisions)
    assert all("/20/" in a for a in actions)


@pytest.mark.parametrize("missing", ["--human", "--human-taxonomy"])
def test_scoring_without_human_files_runs_without_reference(
    tmp_path, monkeypatch, missing
):
    runs = make_runs(tmp_path)
    fakes = Fakes(monkeypatch, runs)
    decisions = [str(tmp_path / "h_it.jsonl"), str(tmp_path / "h_te.jsonl")]
    actions = [str(tmp_path / "t_it.jsonl"), str(tmp_path / "t_te.jsonl")]
    present = actions if missing == "--human" else decisions
    for f in present:
        write(_path(f), ["m1"])
    monkeypatch.setattr(
        replay_pipeline, "human_reference", lambda: (decisions, actions)
    )
    assert main(tmp_path) == 0
    (scoring_call,) = fakes.steps("scoring")
    assert missing not in scoring_call[1]


def test_writes_json_only_when_asked(tmp_path, monkeypatch):
    fakes = Fakes(monkeypatch, make_runs(tmp_path))
    assert main(tmp_path) == 0
    assert "--json" not in fakes.steps("scoring")[0][1]

    fakes = Fakes(monkeypatch, make_runs(tmp_path))
    out = str(tmp_path / "out.json")
    assert main(tmp_path, "--json", out) == 0
    argv = fakes.steps("scoring")[0][1]
    assert argv[argv.index("--json") + 1] == out
