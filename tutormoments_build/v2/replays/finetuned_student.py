"""The fine-tuned simulated student: tutormoments-sim/qwen3-8b-next-turn-v2.

Unlike the oracle and consistent students, this model has no system prompt. It was
trained to continue a plain transcript inside the assistant turn, so each call is one
raw completions request: the training header, then `Label: text` turns separated by
blank lines, ending with `Student:`. The reply stops at the next blank line.

Prompt building, trimming and resampling exactly follow the model's own
`student_sim.py`, at the revision in `finetuned_student.yaml`. That file also holds
the settings; the header text is in `prompts/v2/student_finetuned/<version>/`.
"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from tutormoments.usage import add_usage
from tutormoments_build.resources import resource_text

SETTINGS = Path(__file__).with_name("finetuned_student.yaml")
PROMPT_ROOT = "prompts/v2/student_finetuned"

# Our row roles -> the model's turn labels. Rows with no role are session
# events (pause, screen, problem change): notes.
LABELS = {"TUTOR": "Tutor", "STUDENT": "Student"}
NOTE = "Note"
UNKNOWN = "Unknown"


def load_settings(path: Path = SETTINGS) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_header(version: str) -> str:
    """The training header: system and user turns, then an open assistant turn.

    The assistant turn starts with Qwen3's empty think block (thinking off).
    """
    system = resource_text(f"{PROMPT_ROOT}/{version}/system.md").rstrip("\n")
    ask = resource_text(f"{PROMPT_ROOT}/{version}/ask.md").rstrip("\n")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{ask}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


# ---------------------------------------------------------------- prompt


def turns_from_rows(rows: list[dict]) -> list[tuple[str, str]]:
    """Transcript rows as the model's (label, text) turns."""
    out = []
    for row in rows:
        text = row.get("text") or ""
        role = row.get("role") or ""
        if row.get("turn_number") is None and not role:
            out.append((NOTE, text))
        else:
            out.append((LABELS.get(role, UNKNOWN), text))
    return out


def clean(text) -> str:
    """A turn with its blank lines removed, since one would read as a new speaker.

    Single line breaks stay, as in training.
    """
    return re.sub(r"\n\s*\n+", "\n", str(text)).strip()


def trim(turns, max_words=5000):
    """The most recent turns within `max_words`, counting each label as one word."""
    kept, n = [], 0
    for turn in reversed(turns):
        n += len(turn[1].split()) + 1
        if n > max_words:
            break
        kept.append(turn)
    return kept[::-1]


def build_prompt(header: str, turns, max_words=5000) -> str:
    """header + "Label: text" turns + "Student:"."""
    body = "\n\n".join(
        f"{label}: {clean(text)}" for label, text in trim(turns, max_words)
    )
    return header + body + "\n\nStudent:"


# ---------------------------------------------------------------- resample rules


def _words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def _collapse(words):
    """Drop immediate repeats of a word or 2-3 word phrase ("yeah yeah yeah" -> "yeah")."""
    changed = True
    while changed:
        changed = False
        for n in (1, 2, 3):
            i = 0
            while i + 2 * n <= len(words):
                if words[i : i + n] == words[i + n : i + 2 * n]:
                    del words[i + n : i + 2 * n]
                    changed = True
                else:
                    i += 1
    return words


def same_reply(a, b) -> bool:
    """Equal up to case, punctuation and immediate repeats."""
    wa, wb = _collapse(_words(a)), _collapse(_words(b))
    return wa == wb and bool(wa)


def self_repeats(s, times=5) -> bool:
    """Rule (a): the same 1-3 word phrase at least `times` times in a row."""
    w = _words(s)
    return any(
        all(w[i + k * n : i + (k + 1) * n] == w[i : i + n] for k in range(times))
        for n in (1, 2, 3)
        for i in range(len(w) - times * n + 1)
    )


def stuck(reply, previous, check_turns=True) -> bool:
    """Empty, rule (a), or rule (b): the same as both of the student's previous two turns."""
    if not reply.strip() or self_repeats(reply):
        return True
    return (
        check_turns
        and len(previous) == 2
        and same_reply(previous[0], previous[1])
        and same_reply(reply, previous[1])
    )


# ---------------------------------------------------------------- the client


@dataclass
class Reply:
    text: str
    rejected: list[str]
    usage: dict


def _usage(response) -> dict:
    u = getattr(response, "usage", None)
    if u is None:
        return {}
    return {
        "input_tokens": u.prompt_tokens,
        "output_tokens": u.completion_tokens,
        "total_tokens": u.total_tokens,
    }


class FinetunedStudent:
    """Client for the model's endpoint. `next_turn` gives the student's next reply."""

    def __init__(self, settings: dict | None = None, *, client=None, model_id=None):
        self.settings = settings or load_settings()
        self.header = load_header(self.settings["prompt_version"])
        if client is None:
            from huggingface_hub import get_token
            from openai import OpenAI

            env = self.settings["endpoint_env"]
            url = os.environ.get(env)
            if not url:
                raise RuntimeError(
                    f"set {env} to the endpoint's base URL (ending in /v1/)"
                )
            client = OpenAI(base_url=url, api_key=get_token())
        self.client = client
        # vLLM serves the model under one id; read it once.
        self.model_id = model_id or self.client.models.list().data[0].id

    def complete(self, prompt: str, temperature: float) -> tuple[str, dict]:
        d = self.settings["decoding"]
        response = self.client.completions.create(
            model=self.model_id,
            prompt=prompt,
            max_tokens=d["max_tokens"],
            temperature=temperature,
            top_p=d["top_p"],
            stop=d["stop"],
            frequency_penalty=d["frequency_penalty"],
        )
        return response.choices[0].text.strip(), _usage(response)

    def next_turn(self, turns) -> Reply:
        """The student's next turn, resampling stuck replies by the model card's rules.

        Usage covers every sample, rejected ones included.
        """
        r = self.settings["resample"]
        previous = [text for label, text in turns if label == "Student"][-2:]
        prompt = build_prompt(self.header, turns, self.settings["max_words"])
        usage: dict = {}
        reply, u = self.complete(prompt, self.settings["decoding"]["temperature"])
        add_usage(usage, u)
        rejected: list[str] = []
        while stuck(reply, previous, r["check_turns"]) and len(rejected) < r["tries"]:
            rejected.append(reply)
            reply, u = self.complete(prompt, r["temperature"])
            add_usage(usage, u)
        return Reply(reply, rejected, usage)


def short_name(settings: dict) -> str:
    """The model's name without its namespace, for output paths."""
    return settings["model"].split("/")[-1]
