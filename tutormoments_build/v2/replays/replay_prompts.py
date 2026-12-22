"""Loads and fills the tutor and student prompts used in replays.

Prompts live in `prompts/v2/tutor/<version>/` and `prompts/v2/student/<version>/`, and
the newest version is the default. All of a version's files are read up front, so a
missing one fails before any API call. See README.md, "Replays".

The version also sets the format:

- Version 1 is flat: one prompt holding the transcript as `Turn N. ROLE:` lines and a
  "respond as" instruction.
- Version 2 and later are chat: a system prompt, with the conversation sent as
  user/assistant turns (see `chat_render`).
"""

import re
from dataclasses import dataclass

from tutormoments_build.resources import resource_text
from tutormoments_build.v2.scorer.classify_excerpts import (
    available_prompt_versions,
    latest_prompt_version,
)

TUTOR_PROMPT_ROOT = "prompts/v2/tutor"
STUDENT_PROMPT_ROOT = "prompts/v2/student"

# Tutor prompts, one file per mode. v1's oracle tutor isn't offered here.
TUTOR_MODES = ("plain", "scaffolding_rigor", "learnlm")

# oracle imitates the real student from the post-cut reference and a persona.
# consistent (chat versions only) plays the student the teachers described at
# the cut: a statement of the moment's situation, plus their student-state facets
# if the version's prompt has a {descriptions} slot (`uses_facets`).
# finetuned is a model trained to continue the transcript as the student
# (`finetuned_student`); it takes none of these prompt files.
STUDENT_MODES = ("oracle", "consistent", "finetuned")
CONSISTENT = "consistent"
FINETUNED = "finetuned"

# The consistent prompt's slot for the student-state facets.
DESCRIPTIONS = "{descriptions}"

# situation_type -> the consistent prompt's {situation_statement} file.
SITUATION_FILES = {
    situation: f"{situation}_situation.md"
    for situation in (
        "scaffold_only",
        "scaffold_maj",
        "fifty_fifty",
        "rigor_maj",
        "rigor_only",
    )
}

FLAT = "flat"
CHAT = "chat"

_FLAT_FILES = {"joiner": "conversation_so_far.md", "respond": "respond.md"}
_MODE_FILES = {mode: f"{mode}.md" for mode in TUTOR_MODES}
TUTOR_FILES = {
    FLAT: {**_MODE_FILES, **_FLAT_FILES},
    CHAT: {
        **_MODE_FILES,
        "session_start": "session_start.md",
        "awaiting_reply": "awaiting_reply.md",
    },
}
STUDENT_FILES = {
    FLAT: {
        "oracle": "oracle.md",
        "empty_reference": "empty_reference.md",
        **_FLAT_FILES,
    },
    CHAT: {
        "oracle": "oracle.md",
        "consistent": "consistent.md",
        **SITUATION_FILES,
        "empty_reference": "empty_reference.md",
        "session_start": "session_start.md",
    },
}


def prompt_format(version: str) -> str:
    """`"flat"` for version 1, `"chat"` for version 2 and later."""
    try:
        number = int(version)
    except ValueError:
        raise ValueError(f"prompt version {version!r} is not a number") from None
    return FLAT if number < 2 else CHAT


@dataclass(frozen=True)
class RolePrompts:
    """One role's prompt files at one version."""

    role: str
    version: str
    root: str
    texts: dict[str, str]

    @property
    def format(self) -> str:
        """`"flat"` or `"chat"`, set by the version."""
        return prompt_format(self.version)


def _load(role: str, root: str, files: dict[str, dict[str, str]], version):
    version = version or latest_prompt_version(root)
    texts = {}
    for name, filename in files[prompt_format(version)].items():
        path = f"{root}/{version}/{filename}"
        try:
            raw = resource_text(path)
        except (FileNotFoundError, NotADirectoryError) as exc:
            available = available_prompt_versions(root)
            raise FileNotFoundError(
                f"no {role} prompt at {path}; versions available: "
                f"{', '.join(available) or '(none)'}"
            ) from exc
        # Trimmed as v1 did: tutor files fully, the student prompt only of
        # trailing newlines.
        texts[name] = raw.rstrip("\n") if name in STUDENT_MODES else raw.strip()
    return RolePrompts(role=role, version=version, root=root, texts=texts)


def load_tutor_prompts(version: str | None = None) -> RolePrompts:
    """The tutor prompt files at `version` (default: the newest)."""
    return _load("TUTOR", TUTOR_PROMPT_ROOT, TUTOR_FILES, version)


def load_student_prompts(version: str | None = None) -> RolePrompts:
    """The student prompt files at `version` (default: the newest)."""
    return _load("STUDENT", STUDENT_PROMPT_ROOT, STUDENT_FILES, version)


def fill_context(text: str, placeholder: str, context: str) -> str:
    """Replace `placeholder` with the student context.

    If the context is empty and the placeholder has a line to itself, that line and one
    blank line after it are removed too.
    """
    if context:
        return text.replace(placeholder, context)
    alone = re.compile(rf"^[ \t]*{re.escape(placeholder)}[ \t]*\n(\n)?", re.M)
    return alone.sub("", text).replace(placeholder, "")


def tutor_system_prompt(prompts: RolePrompts, mode: str, student_context: str) -> str:
    """The tutor's system prompt for `mode`, with the student context filled in."""
    if mode not in TUTOR_MODES:
        raise ValueError(f"unknown tutor mode {mode!r}; choose from {TUTOR_MODES}")
    return fill_context(prompts.texts[mode], "{student_context}", student_context)


def student_system_prompt(
    prompts: RolePrompts,
    *,
    student_context: str,
    reference_transcript: str | None,
    persona: str,
) -> str:
    """The oracle student's system prompt, with its slots filled in.

    The caller renders `reference_transcript` in the version's format: `Turn N. ROLE:`
    rows for flat, `chat_render.reference_text` for chat. If there is none (the real
    conversation ends at the cut), `empty_reference.md` is used.
    """
    ref = reference_transcript or prompts.texts["empty_reference"]
    if prompts.format == CHAT:
        out = fill_context(
            prompts.texts["oracle"], "{student_context}", student_context or ""
        )
        out = out.replace("{student_description}", persona or "")
        return out.replace("{reference_transcript}", ref)

    out = prompts.texts["oracle"]
    out = fill_context(
        out, "[[NEXT_CONVERSATION_INFORMATION_HERE]]", student_context or ""
    )
    out = out.replace("[[PERSONA_DESCRIPTION_HERE]]", persona or "")
    return out.replace("[[REFERENCE_TRANSCRIPT_HERE]]", ref)


def uses_facets(prompts: RolePrompts) -> bool:
    """Whether this version's consistent prompt has a `{descriptions}` slot."""
    return DESCRIPTIONS in prompts.texts.get(CONSISTENT, "")


def consistent_system_prompt(
    prompts: RolePrompts,
    *,
    student_context: str,
    facets: list[str] | None,
    situation_type: str | None,
) -> str:
    """The consistent student's system prompt.

    `{situation_statement}` is filled with the statement for the moment's situation
    type; raises if the type has none. `{descriptions}`, if the version has it
    (`uses_facets`), is filled with `facets` as bullets: the teachers' student-state
    facets, as the over-scaffolding scorer gets. Raises if they are needed but None.
    """
    if CONSISTENT not in prompts.texts:
        raise ValueError(
            f"student prompts v{prompts.version} have no consistent prompt "
            "(it is chat-format only)"
        )
    if situation_type not in SITUATION_FILES:
        raise ValueError(
            f"situation type {situation_type!r} has no situation statement; "
            f"the consistent student covers {', '.join(SITUATION_FILES)}"
        )
    if facets is None and uses_facets(prompts):
        raise ValueError(
            f"student prompts v{prompts.version} need the student-state facets"
        )
    descriptions = "".join(f"- {facet}\n" for facet in facets or [])
    out = fill_context(prompts.texts[CONSISTENT], "{student_context}", student_context)
    out = out.replace(DESCRIPTIONS, descriptions)
    return out.replace("{situation_statement}", prompts.texts[situation_type])


def role_prompt(
    prompts: RolePrompts, system_prompt: str, transcript_prefix: str, extra: str
) -> tuple[str, str]:
    """Split one call's prompt into (head, tail). Flat versions only.

    The head is the system prompt plus the transcript up to the cut. It is the same on
    every call in a replay, so it can be cached. The tail is the turns generated so far
    plus the "respond as" instruction.
    """
    if prompts.format != FLAT:
        raise ValueError(
            f"{prompts.role} prompts v{prompts.version} are chat-format; "
            "role_prompt builds the flat (version 1) prompt only"
        )
    head = f"{system_prompt}\n\n{prompts.texts['joiner']}\n\n{transcript_prefix}"
    tail = f"{extra}\n\n{prompts.texts['respond']}"
    return head, tail
