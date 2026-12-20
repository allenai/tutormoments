"""Renders a replay's transcript as chat messages for the tutor or the student.

The tutor and simulated student each see the conversation as turns, as a deployed
chat model would: their own side is `assistant`, the other side is `user`, and
the role prompt is the system prompt. The scorer and taxonomy classifier still
read the flat excerpt text (`excerpts.format_row`); nothing here changes that.

How each row is placed, from the viewer's side:

- Dialogue goes to its speaker's side, without the `Turn N. ROLE:` prefix.
  UNATTRIBUTED dialogue goes to the student's side, labelled.
- A screen interaction whose text names its actor ("Tutor clicks...",
  "Student draws...") goes to that actor's side.
- Every other non-dialogue row (pauses, screen updates, problem changes,
  interactions with no named actor) is an observation of the environment and
  always goes to the `user` side, never into the model's own turn, as tool
  results do in agent harnesses (Qwen's chat template renders them as tagged
  text in a user turn). One between two of the model's own messages splits
  that turn.
- Non-dialogue rows are wrapped in XML elements (`<pause>...</pause>`), so they
  read as events rather than speech; see `content`.

Rows that land on the same side in a row are merged into one message. Two
dialogue messages are joined by `[NEW_MESSAGE]` (the delimiter the prompts ask
the models to split their own replies with); a join next to a non-dialogue row
is a plain newline, since those rows aren't messages. A chat that opens on `assistant` gets the version's `session_start`
message first; a tutor chat that ends on `assistant` (a cut right after a tutor
line) gets its `awaiting_reply` message last, so the model always answers a
`user` turn.
"""

import re

from tutormoments.conversation import NEW_MESSAGE_DELIMITER
from tutormoments_build.v2.common import excerpts

VIEWS = ("tutor", "student")
MESSAGE_JOINER = f"\n{NEW_MESSAGE_DELIMITER}\n"
ROW_JOINER = "\n"
UNATTRIBUTED_LABEL = "[Unattributed speaker]"

# "Tutor clicks...", "the student draws...", "student - drawing — ..."
_ACTOR = re.compile(r"^\s*(?:the\s+)?(tutor|student)\b", re.I)
_INTERACTION = "[SCREEN INTERACTION]"
_XML_TAGS = {
    _INTERACTION: "screen_interaction",
    "[PAUSE]": "pause",
    "[SCREEN UPDATE]": "screen_update",
    "[PROBLEM CHANGE]": "problem_change",
}


def actor(row: dict) -> str | None:
    """Who a row belongs to: 'tutor', 'student', or None for the environment."""
    if row["turn_number"] is not None:
        return "tutor" if row["role"] == "TUTOR" else "student"
    text = row["text"]
    if not text.startswith(_INTERACTION):
        return None
    match = _ACTOR.match(text[len(_INTERACTION) :])
    return match.group(1).lower() if match else None


def content(row: dict) -> str:
    """A row's text as it appears inside a message.

    A non-dialogue row is wrapped in an XML element named for its type, with its
    `[TAG]` prefix dropped, so its full extent (multi-line problem changes
    included) is marked. Interactions with a named actor carry it as an
    attribute. The text is not XML-escaped: it holds math like `3 < 5`.
    """
    if row["turn_number"] is None:
        kind = row["type"]
        tag = _XML_TAGS.get(kind)
        if tag is None or not row["text"].startswith(kind):
            raise ValueError(f"unknown non-dialogue row type {kind!r}")
        body = row["text"][len(kind) :].strip()
        who = actor(row)
        attr = f' actor="{who}"' if who else ""
        return f"<{tag}{attr}>{body}</{tag}>"
    role = row["role"]
    text = excerpts._strip_role_tag(row["text"], role)
    if role == "UNATTRIBUTED":
        return f"{UNATTRIBUTED_LABEL}: {text}"
    return text


def sides(rows: list[dict], view: str) -> list[str]:
    """Each row's message role from `view`'s side (see the module docstring)."""
    return ["assistant" if actor(r) == view else "user" for r in rows]


def _extend(
    messages: list[dict], rows: list[dict], view: str, after_dialogue: bool
) -> None:
    """Append `rows`; `after_dialogue` says whether the last row added was dialogue."""
    for row, side in zip(rows, sides(rows, view)):
        text = content(row)
        dialogue = row["turn_number"] is not None
        if messages and messages[-1]["role"] == side:
            joiner = MESSAGE_JOINER if dialogue and after_dialogue else ROW_JOINER
            messages[-1]["content"] += joiner + text
        else:
            messages.append({"role": side, "content": text})
        after_dialogue = dialogue


def prefix_messages(
    prefix: list[dict],
    view: str,
    *,
    session_start: str,
    awaiting_reply: str | None = None,
) -> list[dict]:
    """The transcript through the cut as messages from `view`'s side.

    Opens on `user` (adding `session_start` if needed). If `awaiting_reply` is
    given and the prefix ends on `assistant`, it is added at the cut, so it stays
    in place once generated turns follow.
    """
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")
    messages: list[dict] = []
    _extend(messages, prefix, view, after_dialogue=False)
    if not messages or messages[0]["role"] == "assistant":
        messages.insert(0, {"role": "user", "content": session_start})
    if awaiting_reply is not None and messages[-1]["role"] == "assistant":
        messages.append({"role": "user", "content": awaiting_reply})
    return messages


def chat_messages(
    prefix: list[dict],
    generated: list[dict],
    view: str,
    *,
    session_start: str,
    awaiting_reply: str | None = None,
) -> list[dict]:
    """The prefix then the generated rows as `{"role", "content"}` messages.

    The result ends on `user`, the turn the model answers; otherwise it raises.
    """
    messages = prefix_messages(
        prefix, view, session_start=session_start, awaiting_reply=awaiting_reply
    )
    ends_on_dialogue = bool(prefix) and prefix[-1]["turn_number"] is not None
    _extend(messages, generated, view, after_dialogue=ends_on_dialogue)
    if messages[-1]["role"] != "user":
        raise ValueError(f"the {view} chat ends on its own turn")
    return messages


_TAG_FOR_XML = {tag: kind for kind, tag in _XML_TAGS.items()}
_XML_ELEMENT = re.compile(
    rf"<({'|'.join(_TAG_FOR_XML)})(?:\s+actor=\"[^\"]*\")?>(.*?)</\1>", re.S
)


def flat_rows(rows: list[dict]) -> list[dict]:
    """Generated rows in the human transcripts' form, for the scorer's excerpt.

    A model that sees screen rows as XML may write them that way itself. In a
    human transcript screen activity is its own row, `[SCREEN INTERACTION] ...`
    with no turn number, and only dialogue is numbered. So each of our XML
    elements in a row's text becomes an unnumbered row of its type (the actor
    attribute is dropped: the flat form never had one), the speech around it
    stays dialogue, and the dialogue is renumbered from the first row's number
    so no number is skipped. A row with none of our elements keeps its text.
    """
    out = []
    number = next(
        (r["turn_number"] for r in rows if r["turn_number"] is not None), None
    )
    for row in rows:
        if row["turn_number"] is None:
            out.append(row)
            continue
        text, pos = row["text"], 0
        matches = list(_XML_ELEMENT.finditer(text))
        if not matches:
            out.append({**row, "turn_number": number})
            number += 1
            continue
        for match in matches:
            number = _add_speech(out, row, text[pos : match.start()], number)
            kind = _TAG_FOR_XML[match.group(1)]
            body = match.group(2).strip()
            out.append(
                {
                    "turn_number": None,
                    "role": "",
                    "type": kind,
                    "text": f"{kind} {body}" if body else kind,
                }
            )
            pos = match.end()
        number = _add_speech(out, row, text[pos:], number)
    return out


def _add_speech(out: list[dict], row: dict, speech: str, number: int) -> int:
    """Appends `speech` as dialogue numbered `number`, if any; the next number."""
    speech = speech.strip()
    if not speech:
        return number
    out.append({**row, "turn_number": number, "text": speech})
    return number + 1


def reference_text(rows: list[dict]) -> str:
    """The student prompt's reference transcript (the real rows after the cut).

    Dialogue keeps its `Turn N. ROLE:` lines, since the reference is an example to
    imitate, not chat history; non-dialogue rows use the chat's XML elements, so
    the simulator sees one convention.
    """
    return "\n".join(
        excerpts.format_row(r) if r["turn_number"] is not None else content(r)
        for r in rows
    )
