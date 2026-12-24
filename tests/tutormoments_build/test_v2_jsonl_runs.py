"""Tests for resumable JSONL runs: one release build per file."""

import json
from types import SimpleNamespace

import pytest

from tutormoments_build.v2.common import jsonl_runs
from tutormoments_build.v2.common.release_data import ReleaseDataError


def _moments(*ids):
    return [SimpleNamespace(moment_id=i) for i in ids]


def _release(build_id):
    return {"build_id": build_id, "pinned": True, "files": {}}


def _work(release):
    return lambda m: {"moment_id": m.moment_id, "release": release}


def _existing(path, build_id, *ids):
    records = [
        {"moment_id": i, **({"release": _release(build_id)} if build_id else {})}
        for i in ids
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


def test_resuming_on_the_same_build_appends(tmp_path):
    path = _existing(tmp_path / "r.jsonl", "b1", "a")
    written = jsonl_runs.run(
        _moments("a", "b"), path, _work(_release("b1")), release=_release("b1")
    )
    assert [r["moment_id"] for r in written] == ["b"]
    assert set(jsonl_runs.load_by_id(path)) == {"a", "b"}


@pytest.mark.parametrize("old_build", ["b0", None])
def test_resuming_beside_another_build_or_none_is_refused_before_any_work(
    tmp_path, old_build
):
    path = _existing(tmp_path / "r.jsonl", old_build, "a")
    before = (tmp_path / "r.jsonl").read_text()

    def work(m):
        pytest.fail("no work may start")

    with pytest.raises(ReleaseDataError, match="--overwrite"):
        jsonl_runs.run(_moments("a", "b"), path, work, release=_release("b1"))
    assert (tmp_path / "r.jsonl").read_text() == before


def test_overwrite_that_keeps_another_builds_records_is_refused(tmp_path):
    path = _existing(tmp_path / "r.jsonl", "b0", "a", "keep")
    with pytest.raises(ReleaseDataError):
        jsonl_runs.run(
            _moments("a"), path, _work(_release("b1")), overwrite=True,
            release=_release("b1"),
        )  # fmt: skip


def test_overwrite_of_every_moment_moves_the_file_to_the_new_build(tmp_path):
    path = _existing(tmp_path / "r.jsonl", "b0", "a", "b")
    jsonl_runs.run(
        _moments("a", "b"), path, _work(_release("b1")), overwrite=True,
        release=_release("b1"),
    )  # fmt: skip
    records = jsonl_runs.load_by_id(path).values()
    assert {r["release"]["build_id"] for r in records} == {"b1"}


def test_nothing_to_do_is_not_a_mismatch(tmp_path):
    path = _existing(tmp_path / "r.jsonl", "b0", "a")
    assert (
        jsonl_runs.run(_moments("a"), path, _work(None), release=_release("b1")) == []
    )


def test_a_rerouted_model_stops_the_run(tmp_path):
    from types import SimpleNamespace

    import pytest

    from tutormoments.models import ServedModelError
    from tutormoments_build.v2.common import jsonl_runs

    calls = []

    def work(moment):
        calls.append(moment.moment_id)
        raise ServedModelError("rerouted")

    moments = [SimpleNamespace(moment_id=str(i)) for i in range(50)]
    with pytest.raises(ServedModelError):
        jsonl_runs.run(moments, str(tmp_path / "out.jsonl"), work, concurrency=1)
    assert len(calls) < len(moments)
