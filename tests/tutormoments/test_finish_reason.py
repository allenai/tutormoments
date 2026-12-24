"""Every call path records why the provider says the reply ended."""

import warnings
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types

from tutormoments.client import ModelClient, _finish_reason
from tutormoments.usage import add_usage

CHAT = ("sys", [{"role": "user", "content": "q"}])


@pytest.mark.parametrize("stream", [False, True])
def test_a_blank_gemini_reply_records_a_reason_the_sdk_does_not_know(
    monkeypatch, stream
):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reply = types.GenerateContentResponse.model_validate(
            {"candidates": [{"finishReason": "MALFORMED_RESPONSE"}]}
        )
    # A stream's last chunk can carry usage only; the reason must survive it.
    tail = types.GenerateContentResponse()
    with patch("google.genai.Client") as sdk:
        models = sdk.return_value.models = MagicMock()
        models.generate_content.return_value = reply
        models.generate_content_stream.return_value = iter([reply, tail])
        response = ModelClient("gemini-4-carbon").generate_chat(*CHAT, stream=stream)
    assert response.text == ""
    assert response.usage["finish_reason"] == "MALFORMED_RESPONSE"


@pytest.mark.parametrize("stream", [False, True])
def test_openai_style_finish_reason(monkeypatch, stream):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    message = NS(content="hi")
    reply = NS(
        model="gpt-6-sol",
        usage=None,
        choices=[NS(message=message, delta=message, finish_reason="stop")],
    )
    tail = NS(model="gpt-6-sol", usage=None, choices=[])
    with patch("openai.OpenAI") as sdk:
        sdk.return_value.chat.completions.create.return_value = (
            iter([reply, tail]) if stream else reply
        )
        response = ModelClient("gpt-6-sol").generate_chat(*CHAT, stream=stream)
    assert response.usage["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "response, reason",
    [
        (NS(stop_reason="end_turn"), "end_turn"),
        ({"candidates": [{"finishReason": "STOP"}]}, "STOP"),
        ({"promptFeedback": {"blockReason": "SAFETY"}}, "SAFETY"),
        ({}, None),
    ],
)
def test_finish_reason_shapes(response, reason):
    assert _finish_reason(response) == reason


def test_finish_reason_is_per_call_and_dropped_from_totals():
    assert "finish_reason" not in add_usage({}, {"output": 1, "finish_reason": "stop"})
