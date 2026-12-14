"""The chat path (ModelClient.generate_chat): exact per-provider requests.

generate_chat sends a system prompt plus user/assistant turns. These tests pin
the request each provider SDK receives, where the cache breakpoint lands, and
that generate() -- used by the scorer, taxonomy and v1 paths -- still sends
exactly the requests it sent before the retry loop was shared.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tutormoments.client import ModelClient

SYSTEM = "You are a tutor."
MESSAGES = [
    {"role": "user", "content": "[Session start]"},
    {"role": "assistant", "content": "Hi! What are we working on?"},
    {"role": "user", "content": "fractions\n[NEW_MESSAGE]\nim stuck"},
]


def _anthropic_message(text="ok"):
    block = SimpleNamespace(type="text", text=text)
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    return SimpleNamespace(content=[block], usage=usage)


def _openai_response(text="ok"):
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0),
    )
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def _gemini_response(text="ok"):
    usage = SimpleNamespace(
        prompt_token_count=10, candidates_token_count=5, total_token_count=15
    )
    return SimpleNamespace(text=text, usage_metadata=usage)


def _anthropic_call(monkeypatch, model, method, *args, **kwargs):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with patch("anthropic.Anthropic") as Mock:
        sdk = MagicMock()
        sdk.messages.create.return_value = _anthropic_message()
        Mock.return_value = sdk
        resp = getattr(ModelClient(model), method)(*args, **kwargs)
    return sdk.messages.create.call_args.kwargs, resp


def _openai_like_call(monkeypatch, env, model, method, *args, **kwargs):
    monkeypatch.setenv(env, "k")
    with patch("openai.OpenAI") as Mock:
        sdk = MagicMock()
        sdk.chat.completions.create.return_value = _openai_response()
        Mock.return_value = sdk
        resp = getattr(ModelClient(model), method)(*args, **kwargs)
    return sdk.chat.completions.create.call_args.kwargs, resp


def _gemini_call(monkeypatch, model, method, *args, **kwargs):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with patch("google.genai.Client") as Mock:
        sdk = MagicMock()
        sdk.models.generate_content.return_value = _gemini_response()
        Mock.return_value = sdk
        resp = getattr(ModelClient(model), method)(*args, **kwargs)
    return sdk.models.generate_content.call_args.kwargs, resp


# ---------------------------------------------------------------------------
# Per-provider chat requests
# ---------------------------------------------------------------------------


def test_anthropic_chat_request(monkeypatch):
    sent, resp = _anthropic_call(
        monkeypatch,
        "claude-opus-4-8",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        cache_through=1,
        thinking={"thinking": {"type": "adaptive"}, "effort": "xhigh"},
    )
    assert sent == {
        "model": "claude-opus-4-8",
        "max_tokens": sent["max_tokens"],
        "system": SYSTEM,
        "messages": [
            MESSAGES[0],
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Hi! What are we working on?",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            MESSAGES[2],
        ],
        "timeout": 120,
        "thinking": {"type": "adaptive"},
        "extra_body": {"output_config": {"effort": "xhigh"}},
    }
    assert resp.text == "ok"
    assert resp.usage["total_tokens"] == 15
    assert resp.usage["thinking_blocks"] == 0


def test_anthropic_chat_clamps_to_registry_cap(monkeypatch):
    # max_tokens=0 means "no cap": the provider maximum, clamped per model.
    sent, _ = _anthropic_call(
        monkeypatch,
        "claude-haiku-4-5-20251001",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        thinking={"thinking": None},
    )
    assert sent["max_tokens"] == 64000
    assert "thinking" not in sent


def test_anthropic_chat_without_cache_sends_plain_strings(monkeypatch):
    sent, _ = _anthropic_call(
        monkeypatch, "claude-opus-4-6", "generate_chat", SYSTEM, MESSAGES
    )
    assert sent["messages"] == MESSAGES


def test_openai_chat_request_uses_system_role(monkeypatch):
    sent, resp = _openai_like_call(
        monkeypatch,
        "OPENAI_API_KEY",
        "gpt-5.5-2026-04-23",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        cache_through=1,
        thinking={"reasoning": "high"},
    )
    # Not an explicit-cache model: no breakpoint, plain strings.
    assert sent == {
        "model": "gpt-5.5-2026-04-23",
        "messages": [{"role": "system", "content": SYSTEM}, *MESSAGES],
        "max_completion_tokens": sent["max_completion_tokens"],
        "timeout": 120,
        "reasoning_effort": "high",
    }
    assert resp.usage["total_tokens"] == 15


def test_openai_explicit_cache_marks_end_of_cached_message(monkeypatch):
    sent, _ = _openai_like_call(
        monkeypatch,
        "OPENAI_API_KEY",
        "gpt-6-luna",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        cache_through=1,
        thinking={"reasoning": "none"},
    )
    assert sent["prompt_cache_options"] == {"mode": "explicit"}
    assert sent["messages"] == [
        {"role": "system", "content": SYSTEM},
        MESSAGES[0],
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Hi! What are we working on?",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        },
        MESSAGES[2],
    ]


def test_openai_explicit_cache_without_breakpoint_stays_explicit_mode(monkeypatch):
    # As in generate(): explicit-only mode with nothing marked caches nothing.
    sent, _ = _openai_like_call(
        monkeypatch,
        "OPENAI_API_KEY",
        "gpt-6-luna",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        thinking={"reasoning": "none"},
    )
    assert sent["prompt_cache_options"] == {"mode": "explicit"}
    assert sent["messages"][1:] == MESSAGES


def test_together_chat_request(monkeypatch):
    sent, _ = _openai_like_call(
        monkeypatch,
        "TOGETHER_API_KEY",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        cache_through=1,
        thinking={"reasoning_effort": "max"},
    )
    # No breakpoint on Together, even when one is asked for.
    assert sent["messages"] == [{"role": "system", "content": SYSTEM}, *MESSAGES]
    assert sent["reasoning_effort"] == "max"
    assert "max_completion_tokens" not in sent


def test_meta_chat_request(monkeypatch):
    sent, _ = _openai_like_call(
        monkeypatch,
        "META_API_KEY",
        "muse-wonder-1.0",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        cache_through=1,
        thinking={"reasoning_effort": "high"},
    )
    assert sent["messages"] == [{"role": "system", "content": SYSTEM}, *MESSAGES]
    assert sent["reasoning_effort"] == "high"
    assert "max_tokens" not in sent


def test_gemini_chat_request(monkeypatch):
    sent, resp = _gemini_call(
        monkeypatch,
        "gemini-4-argon",
        "generate_chat",
        SYSTEM,
        MESSAGES,
        cache_through=1,
        thinking={"include_thoughts": True, "thinking_level": "low"},
    )
    assert sent["model"] == "models/gemini-4-argon"
    assert sent["contents"] == [
        {"role": "user", "parts": [{"text": "[Session start]"}]},
        {"role": "model", "parts": [{"text": "Hi! What are we working on?"}]},
        {"role": "user", "parts": [{"text": "fractions\n[NEW_MESSAGE]\nim stuck"}]},
    ]
    config = sent["config"]
    assert config["system_instruction"] == SYSTEM
    assert config["thinking_config"] == {
        "include_thoughts": True,
        "thinking_level": "low",
    }
    assert config["http_options"] == {"timeout": 120000}
    assert resp.usage["total_tokens"] == 15


def test_chat_stream_goes_through_provider_stream(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with patch("anthropic.Anthropic") as Mock:
        sdk = MagicMock()
        stream = MagicMock()
        stream.__enter__.return_value = stream
        stream.__iter__.return_value = iter([])
        stream.get_final_message.return_value = _anthropic_message("streamed")
        sdk.messages.stream.return_value = stream
        Mock.return_value = sdk
        resp = ModelClient("claude-opus-4-6").generate_chat(
            SYSTEM, MESSAGES, stream=True
        )
    assert resp.text == "streamed"
    assert sdk.messages.stream.call_args.kwargs["system"] == SYSTEM
    assert resp.timing is not None
    assert resp.latency_seconds >= 0


def test_chat_retries_then_succeeds(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with (
        patch("anthropic.Anthropic") as Mock,
        patch("tutormoments.client.time.sleep"),
    ):
        sdk = MagicMock()
        sdk.messages.create.side_effect = [RuntimeError("boom"), _anthropic_message()]
        Mock.return_value = sdk
        resp = ModelClient("claude-opus-4-6").generate_chat(SYSTEM, MESSAGES)
    assert resp.text == "ok"
    assert sdk.messages.create.call_count == 2


# ---------------------------------------------------------------------------
# Malformed chats fail before any API call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "messages,cache_through,match",
    [
        ([], None, "at least one"),
        ([{"role": "assistant", "content": "x"}], None, "start and end on user"),
        (MESSAGES[:2], None, "start and end on user"),
        ([{"role": "system", "content": "x"}], None, "role"),
        ([{"role": "user", "content": ["x"]}], None, "string"),
        (
            [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
            None,
            "alternate",
        ),
        (MESSAGES, 3, "cache_through"),
    ],
)
def test_malformed_chat_rejected_before_call(
    monkeypatch, messages, cache_through, match
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with patch("anthropic.Anthropic") as Mock:
        sdk = MagicMock()
        Mock.return_value = sdk
        with pytest.raises(ValueError, match=match):
            ModelClient("claude-opus-4-6").generate_chat(
                SYSTEM, messages, cache_through=cache_through
            )
    sdk.messages.create.assert_not_called()


# ---------------------------------------------------------------------------
# generate() requests are unchanged by the shared retry loop
# ---------------------------------------------------------------------------
# Expected payloads were captured from client.py before generate_chat existed.


def test_generate_anthropic_request_unchanged(monkeypatch):
    sent, _ = _anthropic_call(
        monkeypatch,
        "claude-opus-4-8",
        "generate",
        "TAIL",
        json_mode=True,
        cacheable_prefix="HEAD\n",
        thinking={"thinking": {"type": "adaptive"}, "effort": "xhigh"},
    )
    assert sent == {
        "model": "claude-opus-4-8",
        "max_tokens": sent["max_tokens"],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "HEAD\n",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": "TAIL"},
                ],
            }
        ],
        "timeout": 120,
        "system": (
            "You must respond with valid JSON only. Do not include markdown "
            "code fences, explanations, or any text outside the JSON object."
        ),
        "thinking": {"type": "adaptive"},
        "extra_body": {"output_config": {"effort": "xhigh"}},
    }


def test_generate_openai_request_unchanged(monkeypatch):
    sent, _ = _openai_like_call(
        monkeypatch,
        "OPENAI_API_KEY",
        "gpt-6-luna",
        "generate",
        "TAIL",
        json_mode=False,
        cacheable_prefix="line one\nline two\n",
        thinking={"reasoning": "none"},
    )
    assert sent["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "line one\n",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                },
                {"type": "text", "text": "line two\nTAIL"},
            ],
        }
    ]
    assert sent["prompt_cache_options"] == {"mode": "explicit"}
    assert sent["reasoning_effort"] == "none"
    assert set(sent) == {
        "model",
        "messages",
        "max_completion_tokens",
        "timeout",
        "prompt_cache_options",
        "reasoning_effort",
    }


def test_generate_gemini_request_unchanged(monkeypatch):
    sent, _ = _gemini_call(
        monkeypatch,
        "gemini-4-argon",
        "generate",
        "TAIL",
        json_mode=True,
        cacheable_prefix="HEAD\n",
        thinking={"include_thoughts": True, "thinking_level": "high"},
    )
    assert sent["contents"] == "HEAD\nTAIL"
    assert set(sent["config"]) == {
        "max_output_tokens",
        "http_options",
        "response_mime_type",
        "thinking_config",
    }


@pytest.mark.parametrize(
    "env,model,thinking,cap_key",
    [
        (
            "TOGETHER_API_KEY",
            "deepseek-ai/DeepSeek-V4-Pro-0813",
            {"reasoning_effort": "max"},
            "max_tokens",
        ),
        (
            "META_API_KEY",
            "muse-wonder-1.0",
            {"reasoning_effort": "high"},
            "max_completion_tokens",
        ),
    ],
)
def test_generate_openai_compatible_request_unchanged(
    monkeypatch, env, model, thinking, cap_key
):
    sent, _ = _openai_like_call(
        monkeypatch,
        env,
        model,
        "generate",
        "TAIL",
        json_mode=False,
        cacheable_prefix="HEAD\n",
        thinking=thinking,
    )
    assert sent["messages"] == [{"role": "user", "content": "HEAD\nTAIL"}]
    assert sent["reasoning_effort"] == thinking["reasoning_effort"]
    assert set(sent) <= {"model", "messages", "timeout", "reasoning_effort", cap_key}
