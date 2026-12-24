"""Tests for the `v2_replay` config block: shipped settings and load-time checks."""

import pytest

from tutormoments.models import ThinkingConfigError, resolve_thinking
from tutormoments_build.v2.replays import replay_config as RC

# The exact settings each role sends. Changing a row here changes how replays
# are run or scored, so it should only happen on purpose.
EXPECTED = {
    "student": (
        "gemini-4-carbon",
        "gemini",
        {"include_thoughts": True, "thinking_level": "low"},
    ),
    "scorer": (
        "claude-opus-5-5",
        "anthropic",
        {"thinking": {"type": "adaptive"}, "effort": "high"},
    ),
    "traits": (
        "gemini-4-carbon",
        "gemini",
        {"include_thoughts": True, "thinking_level": "high"},
    ),
}


@pytest.mark.parametrize("role", RC.ROLES)
def test_shipped_roles_run_at_their_stated_parameters(role):
    spec = RC.role_spec(role)
    model, provider, thinking = EXPECTED[role]

    assert spec.model == model
    assert spec.provider == provider
    assert spec.thinking == thinking
    # And the client accepts them.
    assert resolve_thinking(spec.model, spec.thinking).provider == provider


def test_poll_interval_is_read_from_the_block():
    assert RC.poll_interval() == 60


def _patch(monkeypatch, config):
    import tutormoments.config

    monkeypatch.setattr(tutormoments.config, "load_config", lambda path=None: config)


def test_a_cross_vendor_knob_is_refused(monkeypatch):
    _patch(
        monkeypatch,
        {"v2_replay": {"student": {"model": "gemini-4-carbon", "effort": "high"}}},
    )
    with pytest.raises(ThinkingConfigError, match="v2_replay.student.*unknown key"):
        RC.role_spec("student")


def test_a_malformed_condition_is_refused(monkeypatch):
    """Only a setting's shape is checked here.

    Whether a model accepts a given level is checked live by `tutormoments smoke`
    (see docs/thinking.md).
    """
    entry = {"model": "gemini-4-carbon", "thinking_level": "low", "thinking_budget": 0}
    _patch(monkeypatch, {"v2_replay": {"scorer": entry}})
    with pytest.raises(ThinkingConfigError, match="v2_replay.scorer"):
        RC.role_spec("scorer")


@pytest.mark.parametrize(
    "config", [{}, {"v2_replay": {}}, {"v2_replay": {"traits": {}}}]
)
def test_no_model_is_picked_in_code(monkeypatch, config):
    _patch(monkeypatch, config)
    with pytest.raises(ValueError, match="v2_replay"):
        RC.role_spec("traits")


def test_an_unknown_role_is_refused():
    with pytest.raises(ValueError, match="unknown v2_replay role"):
        RC.role_spec("tutor")
