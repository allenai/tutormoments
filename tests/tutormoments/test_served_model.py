"""The client records which model answered, and refuses a rerouted request."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import tutormoments.client as client_module
from tutormoments.client import ModelClient, run_batch, run_sync_entries
from tutormoments.models import ServedModelError, served_model_matches
from tutormoments.usage import add_usage


@pytest.mark.parametrize(
    "requested,served,ok",
    [
        ("gemini-4-carbon", "gemini-4-carbon", True),
        ("gemini-4-carbon", "models/gemini-4-carbon", True),
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001", True),
        ("gpt-5.5", "gpt-5.5-2026-04-23", True),
        ("deepseek-ai/DeepSeek-V4-Pro", "deepseek-ai/deepseek-v4-pro-0813", True),
        ("gemini-4-argon", "gemini-4-carbon", False),
        ("gemini-2.5-pro", "gemini-3.8-flash", False),
        # A version number is not a snapshot date.
        ("claude-opus-5", "claude-opus-5-5", False),
        ("gpt-6-sol", "gpt-6-sol-mini", False),
        # A pinned snapshot must be the one that answers.
        ("gpt-5.5-2026-04-23", "gpt-5.5-2026-08-01", False),
    ],
)
def test_served_model_matches(requested, served, ok):
    assert served_model_matches(requested, served) is ok


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    with patch("google.genai.Client") as sdk:
        sdk.return_value = MagicMock()
        yield sdk.return_value


def _response(served):
    return SimpleNamespace(
        text="hi",
        model_version=served,
        usage_metadata=SimpleNamespace(prompt_token_count=1, candidates_token_count=1),
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text="hi", thought=False)]
                )
            )
        ],
    )


CHAT = ("sys", [{"role": "user", "content": "q"}])


@pytest.mark.parametrize("stream", [False, True])
def test_served_model_is_recorded_in_usage(gemini, stream):
    gemini.models.generate_content.return_value = _response("gemini-4-carbon")
    gemini.models.generate_content_stream.return_value = iter(
        [_response("gemini-4-carbon")]
    )
    response = ModelClient("gemini-4-carbon").generate_chat(*CHAT, stream=stream)
    assert response.usage["served_model"] == "gemini-4-carbon"


@pytest.mark.parametrize("stream", [False, True])
def test_a_reroute_raises_without_retrying_or_paying_again(gemini, stream):
    api = (
        gemini.models.generate_content_stream
        if stream
        else gemini.models.generate_content
    )
    api.side_effect = lambda **_: (
        iter([_response("gemini-4-carbon")]) if stream else _response("gemini-4-carbon")
    )
    client = ModelClient("gemini-4-argon")
    for _ in range(3):
        with pytest.raises(ServedModelError, match="gemini-4-carbon"):
            client.generate_chat(*CHAT, stream=stream)
    assert api.call_count == 1


def test_sync_entries_do_not_swallow_a_reroute(gemini):
    gemini.models.generate_content.return_value = _response("gemini-4-carbon")
    entries = [{"key": "a", "prompt": "q"}]
    with patch.object(
        client_module, "_extract_entry", return_value=("a", "q", False, 0, [])
    ):
        with pytest.raises(ServedModelError):
            run_sync_entries(ModelClient("gemini-4-argon"), entries)


@pytest.mark.parametrize("provider", ["openai", "together"])
@pytest.mark.parametrize("stream", [False, True])
def test_openai_style_reroute_raises(monkeypatch, provider, stream):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("TOGETHER_API_KEY", "test")
    model = {"openai": "gpt-6-sol", "together": "moonshotai/Kimi-K3"}[provider]
    message = SimpleNamespace(content="hi")
    response = SimpleNamespace(
        model="other-model",
        usage=None,
        choices=[SimpleNamespace(message=message, delta=message)],
    )
    with patch("openai.OpenAI") as sdk:
        sdk.return_value.chat.completions.create.return_value = (
            iter([response]) if stream else response
        )
        with pytest.raises(ServedModelError, match="other-model"):
            ModelClient(model).generate_chat(*CHAT, stream=stream)


def test_anthropic_reroute_raises(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    message = SimpleNamespace(
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text="hi")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    with patch("anthropic.Anthropic") as sdk:
        sdk.return_value.messages.create.return_value = message
        with pytest.raises(ServedModelError):
            ModelClient("claude-opus-5").generate_chat(*CHAT)


def _gemini_batch(gemini, served):
    gemini.batches.get.return_value = SimpleNamespace(
        name="b",
        state=SimpleNamespace(name="JOB_STATE_SUCCEEDED"),
        dest=SimpleNamespace(file_name="f"),
    )
    line = {
        "key": "a",
        "response": {
            "modelVersion": served,
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}],
        },
    }
    gemini.files.download.return_value = json.dumps(line).encode()


def test_batch_results_are_checked(gemini):
    _gemini_batch(gemini, "gemini-4-carbon")
    with pytest.raises(ServedModelError):
        run_batch(ModelClient("gemini-4-argon"), [], existing_batch_id="b")
    out = run_batch(ModelClient("gemini-4-carbon"), [], existing_batch_id="b")
    assert out["a"]["usage"]["served_model"] == "gemini-4-carbon"


def test_served_model_survives_aggregation():
    total = {}
    add_usage(total, {"output": 1, "served_model": "a-0813"})
    add_usage(total, {"output": 1, "served_model": "a-1017"})
    assert total == {"output": 2, "served_model": "a-0813+a-1017"}
