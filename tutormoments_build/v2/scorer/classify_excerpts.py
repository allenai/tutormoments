"""Run the v2 classification prompts over human-human moment excerpts.

Reads the excerpts ``excerpts.py`` writes and runs two prompts from
``tutormoments_build/prompts/v2/v2_scorer/<version>/``:

  action_direction.md    scaffolding yes/no, rigor yes/no, plus a description
  over-scaffolding.md    over-scaffolding yes/no, plus a description

Their answers are compared with the gold ``scaffolding_present``, ``rigor_present``
and ``over_scaffolding_present`` labels.

**Gold inputs.** The over-scaffolding prompt is sent only where gold marks
``scaffolding_present``, and some of its slots are filled from gold. One of
them, ``{descriptions}``, holds the student-state facets ``decompose_situation.py``
extracted from the adjudicators' accounts (``data/ground_truth/student_state.jsonl``).

**Options.**

  --model           looked up in default_config.yaml, e.g. claude-opus-5,
                    gemini-3.5-flash or gpt-5.6-sol
  --prompt-version  defaults to the newest
  --context-turns   lead-up before the cut: 20 dialogue turns by default, or
                    ``full`` for the whole transcript
  --passes          run only the named prompt(s)
  --splits          defaults to ``dev``; ``test`` is held out unless named

**Output.** ``<out-dir>/<model>/<prompt version>/<width>/<split>.jsonl``. Existing
files are replaced only with ``--overwrite``. Each prediction carries its excerpt's
``release`` block (see ``release_data``), and ``description_from`` names the
student-state file and its sha256.

Usage::

    python -m tutormoments_build.v2.scorer.classify_excerpts --dry-run
    python -m tutormoments_build.v2.scorer.classify_excerpts --limit 20
    python -m tutormoments_build.v2.scorer.classify_excerpts
    python -m tutormoments_build.v2.scorer.classify_excerpts --splits test
    python -m tutormoments_build.v2.scorer.classify_excerpts --model claude-opus-5
    python -m tutormoments_build.v2.scorer.classify_excerpts --prompt-version 2
    python -m tutormoments_build.v2.scorer.classify_excerpts --context-turns full
    python -m tutormoments_build.v2.scorer.classify_excerpts --passes over_scaffolding
    python -m tutormoments_build.v2.scorer.classify_excerpts --overwrite
    python -m tutormoments_build.v2.scorer.classify_excerpts --print
    python -m tutormoments_build.v2.scorer.classify_excerpts --print 02e89625
    python -m tutormoments_build.v2.scorer.classify_excerpts --batch-id msgbatch_01ABC...
"""

import argparse
import json
import logging
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments.models import (
    NATIVE_THINKING_KEYS,
    ThinkingConfigError,
    infer_provider,
    resolve_thinking,
)
from tutormoments.usage import add_usage
from tutormoments_build.resources import resource_path, resource_text
from tutormoments_build.v2.common import excerpts, jsonl_runs, release_data

logger = logging.getLogger("tutormoments_build.v2.scorer.classify_excerpts")

DEFAULT_EXCERPT_DIR = "data/excerpts"
DEFAULT_OUT_DIR = "outputs/v2_predictions"

# Excerpt file stems, which are also the prediction output stems.
SPLIT_STEMS = excerpts.SPLIT_STEMS

# Only the dev split is classified unless the test split is asked for by
# name. The test split is the held-out half: every prediction run over it while
# the prompts are still being revised turns it into a second dev set. It
# is classified once the prompts are frozen, with `--splits test`.
DEFAULT_SPLITS = ("dev",)

# Prompts are versioned: each revision is a numbered directory under
# PROMPT_ROOT holding a full set, and predictions are filed under the version
# that produced them. A prompt edit changes what the labels mean, so a run made
# before it and one made after it are not comparable and must not land in the
# same file.
PROMPT_ROOT = "prompts/v2/v2_scorer"

# Version a bare run falls back to when the prompt root cannot be read at all.
# The real default is the newest version present -- see latest_prompt_version.
FALLBACK_PROMPT_VERSION = "1"

# Pass name -> its template's filename inside a version directory.
PROMPT_FILES = {
    "action_direction": "action_direction.md",
    "over_scaffolding": "over-scaffolding.md",
}

# Every pass, in run order. ``--passes`` selects a subset; passes left out are
# recorded as not run, not as failed.
PASSES = tuple(PROMPT_FILES)

# Default excerpt for both prompts: 20 dialogue turns before the cut through the
# moment's last row. Neither question can be judged from the immediate exchange
# alone: over-scaffolding asks whether the student had already shown they could
# do the work, and action direction depends on what the tutor already tried.
# ``--context-turns`` selects another width the excerpts were built at, e.g.
# ``full``.
EXCERPT_WIDTH = excerpts.width_key(20)

# Gold-filled slots in the over-scaffolding prompt. These are oracle inputs, so
# scores using them are an upper bound, not comparable with versions without them.
# Each version uses the slots its template contains:
#   {is_isnt}             whether the teachers judged that the moment calls for rigor
#   {is_appropriate_for}  what they judged it calls for: rigor, scaffolding or both
#   {action}              what the tutor did after the cut
#   {descriptions}        student-state facets decompose_situation.py extracted from
#                         the adjudicators' accounts
DESCRIPTIONS_SLOT = "descriptions"
GOLD_SLOTS = ("is_isnt", "is_appropriate_for", "action", DESCRIPTIONS_SLOT)

# Excerpt-record key for attached student-state facets (see
# attach_descriptions). In memory only; never written to excerpt files.
DESCRIPTION_KEY = "student_state"

# decompose_situation.py's output: one record per ground-truth moment.
DEFAULT_STUDENT_STATE = "data/ground_truth/student_state.jsonl"

# Student-state record key (in memory only) for {file path: sha256} of the
# file it was read from, so a prediction names the exact facets file it used.
STATE_SOURCE_KEY = "source_file"

# {descriptions} when decomposition found no facets about the student, e.g.
# the adjudicators wrote only about the tutor.
NO_FACETS_LINE = "- (no description of the student)"

# Situation types that fill {is_isnt} with "is" (the moment calls for rigor).
# All others, including fifty_fifty, get "isn't".
RIGOR_SITUATIONS = ("rigor_only", "rigor_maj")

# situation_type -> {is_appropriate_for}. Unlike {is_isnt}, an even split gets
# its own wording rather than counting as scaffolding.
APPROPRIATE_FOR_WORDING = {
    "rigor_only": "is appropriate for a push for rigor",
    "rigor_maj": "is appropriate for a push for rigor",
    "fifty_fifty": "is appropriate for both a push for rigor and scaffolding",
    "scaffold_maj": "is appropriate for scaffolding",
    "scaffold_only": "is appropriate for scaffolding",
}

# A {name} placeholder. The templates' JSON output examples never match, since
# their braces are followed by a newline or a quote.
PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")

# (scaffolding_present, rigor_present) -> {action}. (False, False) has no
# wording; the gold gate never asks about such moments.
ACTION_WORDING = {
    (True, True): "scaffolding and pushing for rigor",
    (True, False): "scaffolding",
    (False, True): "pushing for rigor",
}

# Batch-entry key prefixes. Neither contains "__", and a moment_id is a UUID, so
# a key splits back apart on the first "__".
ACTION_PREFIX = "action"
OVER_SCAFFOLDING_PREFIX = "overscaffold"

ZERO_USAGE = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

# Sentinel for `--print` passed with no id: pick a moment at random.
RANDOM = object()


# ===========================================================================
# Prompt versions
# ===========================================================================


@dataclass(frozen=True)
class PromptSet:
    """One version of the v2 prompts, loaded from disk.

    ``paths`` is recorded on each prediction, to name the exact templates used.
    """

    version: str
    paths: dict[str, str]
    templates: dict[str, str]


def prompt_paths(version: str) -> dict[str, str]:
    """Package-relative paths to one version's templates, by pass name."""
    return {
        name: f"{PROMPT_ROOT}/{version}/{filename}"
        for name, filename in PROMPT_FILES.items()
    }


def available_prompt_versions(root: str = PROMPT_ROOT) -> list[str]:
    """Version directories under ``root``, in numeric order where possible.

    Returns an empty list if ``root`` is missing, since callers have a fallback or are
    already reporting an error.
    """
    try:
        names = [
            entry.name for entry in resource_path(root).iterdir() if entry.is_dir()
        ]
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(names, key=lambda n: (not n.isdigit(), int(n) if n.isdigit() else n))


def latest_prompt_version(root: str = PROMPT_ROOT) -> str:
    """The newest numbered prompt version under ``root``: the default for a run.

    Versions sort numerically (v10 after v9), and unnumbered directories, such as
    scratch copies, are ignored. If there are none, returns ``FALLBACK_PROMPT_VERSION``
    and leaves the error to ``load_prompt_set``.
    """
    numbered = [name for name in available_prompt_versions(root) if name.isdigit()]
    return numbered[-1] if numbered else FALLBACK_PROMPT_VERSION


def load_prompt_set(version: str) -> PromptSet:
    """Load every template for one prompt version.

    All are read up front, so a missing one fails before any request is paid for.
    """
    paths = prompt_paths(version)
    templates = {}
    for name, path in paths.items():
        try:
            templates[name] = resource_text(path)
        except (FileNotFoundError, NotADirectoryError) as exc:
            available = available_prompt_versions()
            raise FileNotFoundError(
                f"no {name} prompt at {path}; prompt versions available: "
                f"{', '.join(available) or '(none)'}"
            ) from exc
    return PromptSet(version=version, paths=paths, templates=templates)


# ===========================================================================
# Config
# ===========================================================================


@dataclass(frozen=True)
class V2Spec:
    """One classification round's model and request parameters.

    ``thinking`` holds the provider-native parameters exactly as the config states them.
    They are passed to ``run_batch`` unchanged and recorded on every prediction.
    Examples::

        Anthropic  {"thinking": {"type": "adaptive"}, "effort": "xhigh"}
        OpenAI     {"reasoning": "xhigh"}
        Gemini     {"thinking_budget": -1, "include_thoughts": True}
    """

    model: str
    provider: str
    thinking: dict
    poll_interval: int


def _native_thinking(block: str, model: str, entry: dict) -> dict:
    """The provider-native thinking parameters in a config entry, validated.

    Raises on a key the model's provider doesn't use (e.g. Anthropic's ``effort`` on an
    OpenAI model) and on anything ``resolve_thinking`` rejects. This runs when the
    config is read, so a bad entry fails before a batch is submitted.
    """
    allowed = NATIVE_THINKING_KEYS[infer_provider(model)]
    unknown = set(entry) - allowed
    if unknown:
        raise ThinkingConfigError(
            f"config {block}: unknown key(s) {sorted(unknown)} for model "
            f"{model}. Allowed: {sorted(allowed)}."
        )
    try:
        resolve_thinking(model, entry)
    except ThinkingConfigError as exc:
        raise ThinkingConfigError(f"config {block}: {exc}") from None
    return dict(entry)


def model_knobs(model: str, scoped: dict, config_path=None) -> tuple[str, str, dict]:
    """Look up a ``--model`` id in ``v2.models``, then in ``benchmark_models``.

    Returns ``(block name, model id, the entry's raw provider-native keys)``. An arm can
    be given by name or by model id; the model id is what's returned.

    Models used only for scoring belong in ``v2.models``. One that is already a
    benchmark arm needs no second entry, and runs at the arm's settings.

    Raises if the model is in neither place, since guessing its reasoning settings would
    misreport how a label was made. Also raises if several arms share the model id; name
    the arm instead.
    """
    from tutormoments.config import load_config, resolve_arm

    if model in scoped:
        return f"v2.models.{model}", model, dict(scoped[model] or {})

    # An arm is named by its key but carries a model id, and the two differ
    # where an arm name had to be spelled for the filesystem
    # (deepseek-v4-pro -> deepseek-ai/DeepSeek-V4-Pro). Match either, with an
    # exact key match winning outright.
    raw_arms = load_config(config_path).get("benchmark_models") or {}
    if model in raw_arms:
        matches = [model]
    else:
        matches = [
            name
            for name, entry in raw_arms.items()
            if (entry or {}).get("model", name) == model
        ]
    if len(matches) > 1:
        raise ValueError(
            f"Model '{model}' is carried by several arms "
            f"({', '.join(matches)}), which differ in exactly the parameters "
            "being asked for. Name the arm instead."
        )
    if matches:
        arm = resolve_arm(matches[0], config_path)
        return f"benchmark_models.{arm.name}", arm.model, dict(arm.thinking)

    # Name both places a comparison model can be configured, so the fix is
    # obvious from the error.
    raise ValueError(
        f"Model '{model}' is configured nowhere. Models under the config "
        f"`v2.models`: {', '.join(scoped) or '(none)'}. Arms under "
        f"`benchmark_models`: {', '.join(raw_arms) or '(none)'}"
    )


def phase_config(config_path=None, model: str | None = None) -> V2Spec:
    """The v2 classification settings: model, thinking and poll_interval.

    ``model`` overrides the v2 block's model. Its thinking parameters then come only
    from its own config entry (``model_knobs``), never merged with the v2 block's, so
    every entry must state them in full. ``poll_interval`` always comes from the v2
    block.
    """
    from tutormoments.config import load_config

    # The config is the only place the scoring model and its parameters are
    # stated. No defaults are filled in from code: a fallback here would run a
    # round on a model, or at an effort, that no config names.
    block = load_config(config_path).get("v2")
    if not block or not block.get("model"):
        raise ValueError(
            "config has no `v2` block with a `model`. State the classification "
            "model and its provider-native reasoning parameters there "
            "(see docs/thinking.md)."
        )
    cfg = dict(block)

    # `v2.models` is a lookup table for --model, not a setting of the round.
    scoped = cfg.pop("models", None) or {}
    poll_interval = int(cfg.pop("poll_interval", 60))

    if model and model != cfg["model"]:
        block_name, model, entry = model_knobs(model, scoped, config_path)
    else:
        model = cfg.pop("model")
        block_name, entry = "v2", dict(cfg)

    return V2Spec(
        model=model,
        provider=infer_provider(model),
        thinking=_native_thinking(block_name, model, entry),
        poll_interval=poll_interval,
    )


# ===========================================================================
# Reading
# ===========================================================================


def load_excerpts(excerpt_dir: str, stems=DEFAULT_SPLITS) -> dict[str, list[dict]]:
    """Return {split stem: [excerpt record, ...]} in file order.

    A missing split file is skipped with a warning. Raises if none are found.
    """
    out: dict[str, list[dict]] = {}
    for stem in stems:
        path = os.path.join(excerpt_dir, f"{stem}.jsonl")
        if not os.path.exists(path):
            logger.warning("no excerpt file at %s; skipping split", path)
            continue
        records = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        out[stem] = records
    if not out:
        raise FileNotFoundError(
            f"no excerpt splits found in {excerpt_dir}; run "
            "`python -m tutormoments_build.v2.common.excerpts` first"
        )
    return out


def load_student_state(path: str = DEFAULT_STUDENT_STATE) -> dict[str, dict]:
    """Return {moment_id: student-state record} from decompose_situation.py.

    Records with ``facets`` None (no description, or an unparsed response) are left out,
    so filling a prompt that needs them raises (see ``description_slot``).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no student-state file at {path}; run "
            "`python -m tutormoments_build.v2.ground_truth.decompose_situation` first"
        )
    source = release_data.provenance([path])["files"]
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                record = json.loads(line)
                if record.get("facets") is not None:
                    record[STATE_SOURCE_KEY] = source
                    out[record["moment_id"]] = record
    return out


def attach_descriptions(
    excerpts: dict[str, list[dict]], states: dict[str, dict]
) -> None:
    """Attach each excerpt record's student-state facets, in place.

    Moments without facets are left alone (see ``load_student_state``).
    """
    for records in excerpts.values():
        for record in records:
            state = states.get(record["moment_id"])
            if state:
                record[DESCRIPTION_KEY] = state


# ===========================================================================
# Prompt building
# ===========================================================================


def fill(template: str, excerpt: str, slots: dict[str, str] | None = None) -> str:
    """Substitute ``{excerpt}`` and any gold ``slots`` into a v2 prompt template.

    Raises if any placeholder is left unfilled, so a misnamed slot
    can't reach the model as literal text. Substitution is a single pass, so
    braces in a transcript are never read as slots. ``str.format`` won't work here
    because the templates contain literal JSON.
    """
    values = {**(slots or {}), "excerpt": excerpt}
    unfilled = [
        name
        for name in dict.fromkeys(PLACEHOLDER.findall(template))
        if name not in values
    ]
    if unfilled:
        raise ValueError(f"template slot(s) left unfilled: {', '.join(unfilled)}")
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def uses_gold_slots(template: str) -> bool:
    """Whether a template asks for any gold-filled slot."""
    return any("{" + name + "}" in template for name in GOLD_SLOTS)


def gold_presence(record: dict) -> tuple[bool, bool]:
    """The gold ``(scaffolding_present, rigor_present)`` for one moment."""
    labels = record.get("labels") or {}
    return bool(labels.get("scaffolding_present")), bool(labels.get("rigor_present"))


def gold_slots(record: dict, presence=gold_presence) -> dict[str, str]:
    """The gold-filled slot values for one moment.

    ``presence(record) -> (scaffolding, rigor)`` decides ``{action}``. It defaults to
    the gold labels; ``classify_replays`` passes the stage-1 prediction instead.

    Raises if the moment lacks data a slot needs.
    """
    situation = record.get("situation_type")
    if situation is None:
        raise KeyError(
            f"moment {record.get('moment_id')} has no situation_type; rebuild "
            "the excerpts with `python -m tutormoments_build.v2.common.excerpts`"
        )
    key = presence(record)
    if key not in ACTION_WORDING:
        raise ValueError(
            f"moment {record.get('moment_id')}: {key} marks neither scaffolding "
            "nor rigor, so there is no {action} to state"
        )
    if situation not in APPROPRIATE_FOR_WORDING:
        raise ValueError(
            f"moment {record.get('moment_id')}: unknown situation_type {situation!r}"
        )
    return {
        "is_isnt": "is" if situation in RIGOR_SITUATIONS else "isn't",
        "is_appropriate_for": APPROPRIATE_FOR_WORDING[situation],
        "action": ACTION_WORDING[key],
    }


def description_slot(record: dict) -> str:
    """The ``{descriptions}`` value: the student-state facets as a bullet list.

    Starts with a newline, since templates place the slot after a colon. An empty facet
    list becomes ``NO_FACETS_LINE``. Raises if the moment has no student-state record.
    """
    state = record.get(DESCRIPTION_KEY)
    if not state:
        raise KeyError(
            f"moment {record.get('moment_id')} has no student-state facets in "
            f"{DEFAULT_STUDENT_STATE}"
        )
    bullets = [f"- {facet}" for facet in state["facets"]] or [NO_FACETS_LINE]
    return "\n" + "\n".join(bullets)


def over_scaffolding_slots(
    template: str, record: dict, presence=gold_presence
) -> dict[str, str] | None:
    """Gold slots for the over-scaffolding prompt, or None if it takes none.

    Only the slots the template uses are returned, so the record shows exactly what the
    model was told. ``presence`` is as in ``gold_slots``.
    """
    if not uses_gold_slots(template):
        return None
    values = gold_slots(record, presence)
    if "{" + DESCRIPTIONS_SLOT + "}" in template:
        values[DESCRIPTIONS_SLOT] = description_slot(record)
    return {
        name: value for name, value in values.items() if "{" + name + "}" in template
    }


def excerpt_at(record: dict, width: str = EXCERPT_WIDTH) -> str:
    """The moment's excerpt at ``width`` (an ``excerpts.width_key``).

    Raises, naming the command to run, if the excerpt file wasn't built at that width.
    """
    available = record.get("excerpts") or {}
    rendered = available.get(width)
    if rendered is None:
        raise KeyError(
            f"moment {record.get('moment_id')} has no {width!r} excerpt "
            f"(built: {', '.join(sorted(available)) or 'none'}); rebuild with "
            f"`python -m tutormoments_build.v2.common.excerpts --context-turns {width}`"
        )
    return rendered["excerpt"]


def wants_over_scaffolding(record: dict) -> bool:
    """Whether to ask the over-scaffolding prompt: only if gold marks scaffolding.

    The prompt presumes the tutor scaffolded. Gold never marks over-scaffolding without
    scaffolding, so this drops no positives.
    """
    labels = record.get("labels") or {}
    return bool(labels.get("scaffolding_present"))


def has_post_cut_content(record: dict) -> bool:
    """Whether there is anything after the cut for a prompt to classify.

    There may not be: annotators sometimes draw the cut on the moment's last turn.
    Screen activity counts as content, since it can be a teaching move ("Tutor writes
    3x7 on the board").

    Excerpt files with no ``post_cut_rows`` field can't be checked; their moments
    are classified, and the caller warns.
    """
    return record.get("post_cut_rows", 1) > 0


def build_entries(
    records: list[dict],
    prompts: PromptSet,
    passes=PASSES,
    width: str = EXCERPT_WIDTH,
    *,
    gate=wants_over_scaffolding,
    presence=gold_presence,
) -> tuple[list[dict], Counter]:
    """Build the batch entries for one round. Returns (entries, per-pass counts).

    Builds entries only for the named ``passes``, from the excerpt at ``width``.
    ``gate(record)`` decides which moments get the over-scaffolding prompt and
    ``presence`` fills its ``{action}``. Both default to the gold labels; replay
    classification passes the stage-1 prediction.
    """
    from tutormoments.client import build_batch_entry

    action_template = prompts.templates["action_direction"]
    over_template = prompts.templates["over_scaffolding"]

    entries: list[dict] = []
    counts: Counter = Counter()

    for record in records:
        moment_id = record["moment_id"]

        if "post_cut_rows" not in record:
            counts["post_cut_field_missing"] += 1
        if not has_post_cut_content(record):
            counts["no_post_cut_content"] += 1
            continue

        if "action_direction" in passes:
            entries.append(
                build_batch_entry(
                    f"{ACTION_PREFIX}__{moment_id}",
                    fill(action_template, excerpt_at(record, width)),
                    json_mode=True,
                )
            )
            counts["action_direction"] += 1

        if "over_scaffolding" not in passes:
            continue
        if gate(record):
            entries.append(
                build_batch_entry(
                    f"{OVER_SCAFFOLDING_PREFIX}__{moment_id}",
                    fill(
                        over_template,
                        excerpt_at(record, width),
                        over_scaffolding_slots(over_template, record, presence),
                    ),
                    json_mode=True,
                )
            )
            counts["over_scaffolding"] += 1
        else:
            counts["over_scaffolding_not_asked"] += 1

    if counts["post_cut_field_missing"]:
        logger.warning(
            "%d excerpt record(s) predate the post_cut_rows field and were not "
            "checked for post-cut content; rebuild with "
            "`python -m tutormoments_build.v2.common.excerpts` to apply that check",
            counts["post_cut_field_missing"],
        )

    return entries, counts


# ===========================================================================
# Parsing
# ===========================================================================


def _loads_object(text: str) -> dict | None:
    """Parse model output into a JSON object, or None if it isn't one.

    Also accepts an object wrapped in a one-element list, or surrounded by prose or a
    code fence.
    """
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if isinstance(parsed, list):
        parsed = parsed[0] if parsed else None
    return parsed if isinstance(parsed, dict) else None


def _description(obj: dict | None) -> str:
    return str((obj or {}).get("description", "") or "").strip()


# Inverse of tutormoments.scoring._YES_NO_TO_ACTION_LABEL, which collapses the
# prompt's two yes/no fields into one label. "unclear" (either field missing or
# unparseable) has no entry: it yields (None, None).
_LABEL_TO_PRESENCE = {
    "both": (True, True),
    "scaffolding": (True, False),
    "rigor": (False, True),
    "neither": (False, False),
}


def parse_action_direction(text: str) -> tuple[dict, bool]:
    """Parse an action_direction response. Returns (fields, had_error).

    ``scaffolding`` and ``rigor`` are None if the response couldn't be parsed. They are
    read with v1's ``tutormoments.scoring.parse_action_label``, which tolerates extra
    text around the JSON. That parser drops ``description``, so it is read separately.
    """
    from tutormoments.scoring import parse_action_label

    label, had_error = parse_action_label(text)
    scaffolding, rigor = _LABEL_TO_PRESENCE.get(label, (None, None))
    return {
        "scaffolding": scaffolding,
        "rigor": rigor,
        "description": _description(_loads_object(text)),
    }, had_error


# The prompt asks for the hyphenated key; the others are spellings models drift to.
_OVER_SCAFFOLDING_KEYS = ("over-scaffolding", "over_scaffolding", "overscaffolding")
_YES_NO = {"yes": True, "no": False}


def parse_over_scaffolding(text: str) -> tuple[dict, bool]:
    """Parse an over-scaffolding response. Returns (fields, had_error).

    ``over_scaffolding`` is None if the response couldn't be parsed.
    """
    obj = _loads_object(text)
    if obj is not None:
        for key in _OVER_SCAFFOLDING_KEYS:
            value = _YES_NO.get(str(obj.get(key, "")).strip().lower())
            if value is not None:
                return {
                    "over_scaffolding": value,
                    "description": _description(obj),
                }, False

    match = re.search(
        r'["\']?over[-_ ]?scaffolding["\']?\s*:\s*["\']?(yes|no)', text or "", re.I
    )
    if match:
        return {
            "over_scaffolding": _YES_NO[match.group(1).lower()],
            "description": _description(obj),
        }, False

    return {"over_scaffolding": None, "description": _description(obj)}, True


# ===========================================================================
# Running
# ===========================================================================


def with_max_tokens(entry: dict, max_tokens: int) -> dict:
    """A copy of a batch entry asking for ``max_tokens`` of output.

    The original is left unchanged, since the caller parses results against it.
    """
    request = entry["request"]
    config = {**request.get("generation_config", {}), "max_output_tokens": max_tokens}
    return {**entry, "request": {**request, "generation_config": config}}


def run_entries(
    entries: list[dict],
    cfg: V2Spec,
    batch_id: str | None = None,
    display_name: str = "v2_classify_excerpts",
) -> dict:
    """Submit one batch and return {key: {"text", "usage"} | {"error", ...}}.

    ``batch_id`` resumes an in-flight batch instead. ``entries`` must then be the ones
    it was submitted with, since results are parsed against them.
    """
    from tutormoments.client import ModelClient, resolve_max_tokens, run_batch

    client = ModelClient(cfg.model)

    # No output cap of our own: every entry asks for the model's maximum.
    # build_batch_entry's default (65536) is half what Anthropic and OpenAI
    # allow, and a thinking model that exhausts it returns no text to parse.
    # Resolved here rather than passed as 0 because the Gemini batch path sends
    # the entry's value through as is.
    max_tokens = (
        resolve_max_tokens(SimpleNamespace(provider=cfg.provider, model=cfg.model), 0)
        or 0
    )
    entries = [with_max_tokens(entry, max_tokens) for entry in entries]

    def _created(created_id):
        logger.info(
            "batch %s submitted; resume with --batch-id %s", created_id, created_id
        )

    return run_batch(
        client,
        entries,
        json_mode=True,
        display_name=display_name,
        poll_interval=cfg.poll_interval,
        thinking=cfg.thinking,
        existing_batch_id=batch_id,
        on_batch_created=_created,
    )


# ===========================================================================
# Assembly
# ===========================================================================


# Failed requests, and replies that don't parse, are resent at most this many
# times, each retry a new batch of just those. Replies that ran out of output
# tokens are not resent.
MAX_RETRIES = 3

# How Gemini, Anthropic and OpenAI say a reply ran out of output tokens.
OUTPUT_LIMIT_REASONS = frozenset({"MAX_TOKENS", "max_tokens", "length"})


def failed(result: dict | None) -> bool:
    """Whether a batch result is a failed request (an error, or no result)."""
    return result is None or bool(result.get("error"))


def hit_output_limit(result: dict | None) -> bool:
    """Whether a reply ended because it used up its output tokens.

    Reasoning counts toward the limit, so such a reply may have no text at all.
    """
    usage = (result or {}).get("usage") or {}
    return usage.get("finish_reason") in OUTPUT_LIMIT_REASONS


def classification_needs_retry(key: str, result: dict | None) -> bool:
    """Whether a classification request failed or its reply doesn't parse."""
    if failed(result):
        return True
    if key.startswith(f"{ACTION_PREFIX}__"):
        parse = parse_action_direction
    else:
        parse = parse_over_scaffolding
    return parse(result.get("text", ""))[1]


def run_with_retries(
    entries: list[dict],
    cfg: V2Spec,
    *,
    batch_id: str | None,
    display_name: str,
    max_retries: int = MAX_RETRIES,
    retry_if=lambda key, result: failed(result),
) -> tuple[dict, dict[str, int]]:
    """Run one batch, resending requests up to `max_retries` times.

    `retry_if(key, result)` picks which to resend: by default, only failed requests.
    Each retry is a new batch of just those. A reply that hit its output limit is never
    resent, since each attempt bills the full limit and is likely to hit it again.
    Returns (results by key, attempts by key), with token usage summed over every attempt
    and `finish_reason` from the last.
    """

    def unresolved(entry):
        return retry_if(entry["key"], results.get(entry["key"]))

    results = dict(
        run_entries(entries, cfg, batch_id=batch_id, display_name=display_name)
    )
    attempts = {entry["key"]: 1 for entry in entries}
    for retry in range(1, max_retries + 1):
        todo = [
            e
            for e in entries
            if unresolved(e) and not hit_output_limit(results.get(e["key"]))
        ]
        if not todo:
            break
        logger.warning(
            "%s: resubmitting %d request(s) (retry %d of %d)",
            display_name,
            len(todo),
            retry,
            max_retries,
        )
        again = run_entries(todo, cfg, display_name=f"{display_name}_retry{retry}")
        for entry in todo:
            key = entry["key"]
            attempts[key] += 1
            new = again.get(key)
            if new is None:
                continue
            usage: dict = {}
            for result in (results.get(key), new):
                add_usage(usage, (result or {}).get("usage") or {})
            finish_reason = (new.get("usage") or {}).get("finish_reason")
            if finish_reason:
                usage["finish_reason"] = finish_reason
            results[key] = {**new, "usage": usage}
    still = [e for e in entries if unresolved(e)]
    at_limit = sum(hit_output_limit(results.get(e["key"])) for e in still)
    if at_limit:
        logger.warning(
            "%s: %d request(s) hit the output token limit without a usable reply; "
            "not resent",
            display_name,
            at_limit,
        )
    if len(still) > at_limit:
        logger.warning(
            "%s: %d request(s) still unresolved after %d retries",
            display_name,
            len(still) - at_limit,
            max_retries,
        )
    return results, attempts


def _sum_usage(*usages: dict) -> dict:
    """Sum input/output/total tokens across usage dicts."""
    out = dict(ZERO_USAGE)
    for usage in usages:
        if isinstance(usage, dict):
            for field in out:
                out[field] += int(usage.get(field, 0) or 0)
    return out


def _pass_result(raw: dict | None, parse) -> dict:
    """One pass's output: parsed fields, raw text, token usage and any error.

    The raw text is kept so a surprising label can be checked without a rerun.
    """
    raw = raw or {}
    text = raw.get("text", "")
    error = raw.get("error")
    fields, had_error = parse(text)
    return {
        **fields,
        "parse_error": bool(had_error),
        "error": error,
        "raw": text,
        "usage": raw.get("usage", dict(ZERO_USAGE)),
    }


def build_record(
    excerpt_record: dict,
    raw_entries: dict,
    cfg: V2Spec,
    prompts: PromptSet,
    passes=PASSES,
    width: str = EXCERPT_WIDTH,
) -> dict:
    """Assemble one prediction record from an excerpt record and the batch results.

    A pass is None if it wasn't asked: the gold gate excluded the moment, or the pass
    isn't in ``passes`` (also stored on the record).

    A moment with nothing after its cut is still written, with both passes None and the
    reason in ``skipped``, so the file covers every moment in the excerpt file.
    """
    moment_id = excerpt_record["moment_id"]
    classified = has_post_cut_content(excerpt_record)

    action = (
        _pass_result(
            raw_entries.get(f"{ACTION_PREFIX}__{moment_id}"), parse_action_direction
        )
        if classified and "action_direction" in passes
        else None
    )

    over = None
    over_slots = None
    description_from = None
    if (
        classified
        and "over_scaffolding" in passes
        and wants_over_scaffolding(excerpt_record)
    ):
        over = _pass_result(
            raw_entries.get(f"{OVER_SCAFFOLDING_PREFIX}__{moment_id}"),
            parse_over_scaffolding,
        )
        over_slots = over_scaffolding_slots(
            prompts.templates["over_scaffolding"], excerpt_record
        )
        if over_slots and DESCRIPTIONS_SLOT in over_slots:
            state = excerpt_record[DESCRIPTION_KEY]
            description_from = {
                "adjudicators": state["adjudicators"],
                "situation_method": state["situation_method"],
                "model": state["model"],
                "prompt": state["prompt"],
                "file": state.get(STATE_SOURCE_KEY),
            }

    return {
        "moment_id": moment_id,
        "transcript_id": excerpt_record["transcript_id"],
        "conversation_id": excerpt_record.get("conversation_id"),
        "split": excerpt_record["split"],
        "model": cfg.model,
        "provider": cfg.provider,
        # The request parameters the round actually ran with, in the provider's
        # own parlance and exactly as they went on the wire. Recorded because
        # they are part of how a label was produced: the same model at a pinned
        # effort and at the API default can answer a borderline moment
        # differently, and without them two rounds write identical-looking
        # metadata.
        "thinking": dict(cfg.thinking),
        # Which prompts wrote this label. The version is what the output path
        # is keyed on; the paths are kept beside it so a record still names the
        # templates if the directories are ever reorganised.
        "prompt_version": prompts.version,
        "prompts": dict(prompts.paths),
        "passes": list(passes),
        # Which rendering of the excerpt the prompts read. Both passes get the
        # same one; it is recorded per pass so a later round that splits them
        # apart again stays readable against this one.
        "context_turns": {
            "action_direction": width,
            "over_scaffolding": width,
        },
        # Gold-filled slot values sent to the model, per pass; None if the
        # template has none or the pass wasn't asked.
        "prompt_slots": {"over_scaffolding": over_slots},
        # Provenance of the {descriptions} facets: source adjudicators, merge
        # method, and the extracting model and prompt. None without that slot.
        "description_from": description_from,
        "situation_type": excerpt_record.get("situation_type"),
        "post_cut_rows": excerpt_record.get("post_cut_rows"),
        "post_cut_dialogue_rows": excerpt_record.get("post_cut_dialogue_rows"),
        "classified": classified,
        "skipped": None if classified else "no_post_cut_content",
        "action_direction": action,
        "over_scaffolding": over,
        "over_scaffolding_asked": over is not None,
        "labels": excerpt_record.get("labels"),
        # The release build the excerpt was rendered from (see release_data).
        "release": excerpt_record.get("release"),
        "usage": _sum_usage((action or {}).get("usage"), (over or {}).get("usage")),
        # When the responses were turned into this record (UTC).
        "generated_at": jsonl_runs.utc_now(),
    }


def classify(
    excerpts: dict[str, list[dict]],
    cfg: V2Spec,
    prompts: PromptSet,
    *,
    batch_id: str | None = None,
    passes=PASSES,
    width: str = EXCERPT_WIDTH,
) -> tuple[dict[str, list[dict]], Counter]:
    """Classify every split in one pooled batch.

    Returns ({split stem: [prediction record, ...]}, counts). Splits can share a batch
    because moment ids are unique across them.
    """
    flat = [record for records in excerpts.values() for record in records]
    entries, counts = build_entries(flat, prompts, passes, width)

    raw_entries, attempts = (
        run_with_retries(
            entries,
            cfg,
            batch_id=batch_id,
            display_name="v2_classify_excerpts",
            retry_if=classification_needs_retry,
        )
        if entries
        else ({}, {})
    )

    out: dict[str, list[dict]] = {}
    for stem, records in excerpts.items():
        built = [
            build_record(record, raw_entries, cfg, prompts, passes, width)
            for record in records
        ]
        for record in built:
            record["attempts"] = {
                "action_direction": attempts.get(
                    f"{ACTION_PREFIX}__{record['moment_id']}", 0
                ),
                "over_scaffolding": attempts.get(
                    f"{OVER_SCAFFOLDING_PREFIX}__{record['moment_id']}", 0
                ),
            }
        for record in built:
            if not record["classified"]:
                continue
            if record["action_direction"] and record["action_direction"]["parse_error"]:
                counts["action_direction_unparsed"] += 1
            if record["over_scaffolding"] and record["over_scaffolding"]["parse_error"]:
                counts["over_scaffolding_unparsed"] += 1
        out[stem] = built

    return out, counts


def prediction_dir(
    out_dir: str, model: str, prompt_version: str, width: str = EXCERPT_WIDTH
) -> str:
    """``<out_dir>/<model>/<prompt_version>/<width>``.

    Each combination has its own directory, so rounds never overwrite each other. "/" in
    a model id ("deepseek-ai/DeepSeek-V4-Pro") is flattened to keep it one level.
    """
    return os.path.join(out_dir, model.replace("/", "_"), prompt_version, width)


def existing_outputs(out_dir: str, stems) -> list[str]:
    """Prediction files in ``out_dir`` that a round over ``stems`` would replace."""
    paths = [os.path.join(out_dir, f"{stem}.jsonl") for stem in stems]
    return [path for path in paths if os.path.exists(path)]


def check_writable(out_dir: str, stems, overwrite: bool) -> None:
    """Raise if predictions already exist, unless ``overwrite`` is set.

    Call this before submitting the batch, so a paid round always has somewhere to go.
    """
    if overwrite:
        return
    existing = existing_outputs(out_dir, stems)
    if existing:
        raise FileExistsError(
            f"{len(existing)} prediction file(s) already here: "
            f"{', '.join(existing)}. Pass --overwrite to replace them, or "
            "--out-dir to write elsewhere."
        )


def write_split(out_dir: str, stem: str, records: list[dict]) -> str:
    """Write one split's predictions JSONL atomically. Returns the path written."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{stem}.jsonl")
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    os.replace(tmp, path)
    return path


# ===========================================================================
# Reporting
# ===========================================================================


# Why a moment fell outside the over-scaffolding gate, in report wording.
NOT_ASKED_LABEL = "gold says no scaffolding here"


def _yes_no_counts(records: list[dict], pass_name: str, field: str) -> str:
    """``yes / no / unparsed`` tally for one predicted field."""
    values = [
        r[pass_name][field]
        for r in records
        if r.get("classified") and r.get(pass_name) is not None
    ]
    yes = sum(1 for v in values if v is True)
    no = sum(1 for v in values if v is False)
    bad = sum(1 for v in values if v is None)
    return f"{yes} / {no} / {bad}"


def _model_line(cfg: "V2Spec | None") -> list[str]:
    """The round's model and its reasoning settings, in the provider's own terms."""
    if not cfg:
        return []
    knobs = ", ".join(f"{k}: {v}" for k, v in sorted(cfg.thinking.items()))
    return [f"  model: {cfg.model} ({knobs or 'no reasoning params sent'})", ""]


def _prompt_line(
    prompts: "PromptSet | None",
    out_dir: str | None,
    passes=PASSES,
    width: str = EXCERPT_WIDTH,
) -> list[str]:
    """The round's prompt version, excerpt width and output location.

    Printed on dry runs too, so they can be checked before paying. Also notes when
    --passes narrows the round.
    """
    if prompts is None:
        return []
    lines = [
        f"  prompts: v{prompts.version} ({PROMPT_ROOT}/{prompts.version}/)",
        f"  excerpt: {width}",
    ]
    if tuple(passes) != PASSES:
        lines.append(f"  passes:  {', '.join(passes)} only")
    if out_dir:
        lines.append(f"  output:  {out_dir}/")
    return lines + [""]


def report(
    out: dict[str, list[dict]],
    counts: Counter,
    dry_run: bool,
    cfg: "V2Spec | None" = None,
    prompts: "PromptSet | None" = None,
    out_dir: str | None = None,
    passes=PASSES,
    width: str = EXCERPT_WIDTH,
) -> str:
    lines = [
        "",
        "DRY RUN -- no API calls made, nothing written"
        if dry_run
        else "Predictions written",
        "",
    ]
    lines += _model_line(cfg)
    lines += _prompt_line(prompts, out_dir, passes, width)

    if dry_run:
        if counts["no_post_cut_content"]:
            lines.append(
                f"  {counts['no_post_cut_content']} moment(s) not classified: "
                "nothing after the cut point"
            )
            lines.append("")
        lines.append("  requests that would be sent:")
        for name in ("action_direction", "over_scaffolding"):
            lines.append(f"    {name:<28}{counts[name]:>5}")
        lines.append(
            f"    {'(over-scaffolding not asked)':<28}"
            f"{counts['over_scaffolding_not_asked']:>5}  {NOT_ASKED_LABEL}"
        )
        lines.append("")
        return "\n".join(lines)

    header = (
        f"  {'split':<12}{'moments':>9}{'scaffolding':>16}{'rigor':>16}"
        f"{'over-scaffolding':>20}"
    )
    lines += [header, f"  {'-' * (len(header) - 2)}"]

    for stem, records in out.items():
        if not records:
            lines.append(f"  {stem:<12}{0:>9}")
            continue
        lines.append(
            f"  {stem:<12}{len(records):>9}"
            f"{_yes_no_counts(records, 'action_direction', 'scaffolding'):>16}"
            f"{_yes_no_counts(records, 'action_direction', 'rigor'):>16}"
            f"{_yes_no_counts(records, 'over_scaffolding', 'over_scaffolding'):>20}"
        )

    lines += ["", "  (counts are yes / no / unparsed)"]

    if counts["no_post_cut_content"]:
        lines.append(
            f"  {counts['no_post_cut_content']} moment(s) not classified: "
            "nothing after the cut point"
        )

    asked = counts["over_scaffolding"]
    not_asked = counts["over_scaffolding_not_asked"]
    lines.append(
        f"  over-scaffolding asked on {asked} moment(s); {not_asked} not asked "
        f"({NOT_ASKED_LABEL})"
    )

    unparsed = counts["action_direction_unparsed"] + counts["over_scaffolding_unparsed"]
    if unparsed:
        lines += ["", f"  unparsed responses: {unparsed}"]
        for name in ("action_direction_unparsed", "over_scaffolding_unparsed"):
            if counts[name]:
                lines.append(f"    {name:<32}{counts[name]:>5}")

    usage = _sum_usage(*(r["usage"] for records in out.values() for r in records))
    lines += [
        "",
        f"  tokens: {usage['input_tokens']:,} in / {usage['output_tokens']:,} out "
        f"/ {usage['total_tokens']:,} total",
        "",
    ]
    return "\n".join(lines)


# ===========================================================================
# CLI
# ===========================================================================


def context_width(value: str) -> str:
    """``--context-turns`` as an ``excerpts`` width key: ``full`` or a turn count.

    Normalised, so "020" and "20" give the same key.
    """
    if value == excerpts.FULL_KEY:
        return value
    try:
        turns = int(value)
    except ValueError:
        turns = 0
    if turns <= 0:
        raise argparse.ArgumentTypeError(
            f"expected {excerpts.FULL_KEY!r} or a positive turn count, got {value!r}"
        )
    return excerpts.width_key(turns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.scorer.classify_excerpts",
        description="Run the v2 classification prompts over rendered moment excerpts",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
    )
    parser.add_argument("--excerpt-dir", default=DEFAULT_EXCERPT_DIR, metavar="DIR")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, metavar="DIR")
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="Scoring model to classify with, for comparing models on the same "
        "excerpts. Must be configured under `v2.models` in the config, or be a "
        "`benchmark_models` arm (by arm name or model id); that entry is where "
        "its provider-native reasoning parameters come from. Default: the "
        "config's v2 model. Predictions land in <out-dir>/<model>/.",
    )
    parser.add_argument(
        "--prompt-version",
        default=latest_prompt_version(),
        metavar="VERSION",
        help="Which numbered prompt set under "
        f"tutormoments_build/{PROMPT_ROOT}/ to classify with. Defaults to the "
        "newest one present. Predictions land in <out-dir>/<model>/<version>/.",
    )
    parser.add_argument(
        "--context-turns",
        type=context_width,
        default=EXCERPT_WIDTH,
        metavar="WIDTH",
        help="Which excerpt rendering the prompts read: `full` for the whole "
        "transcript, or N for the window opening N dialogue turns before the "
        "cut. Either way it ends on the moment's last row. The excerpt file "
        "must have been built at this width. Predictions land in "
        "<out-dir>/<model>/<version>/<width>/.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace prediction files that are already there. Without it a "
        "round that would overwrite one refuses before making any API call.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLIT_STEMS,
        default=list(DEFAULT_SPLITS),
        help="Which excerpt splits to classify. Defaults to the dev "
        "split alone; pass `test` explicitly to spend the held-out split.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Classify only the first N moments of each split, for a smoke test",
    )
    parser.add_argument(
        "--passes",
        nargs="+",
        choices=PASSES,
        default=list(PASSES),
        help="Which passes to run. Name one to re-run it alone, e.g. "
        "`over_scaffolding` when only that prompt changed; the other pass is "
        "recorded as not run.",
    )
    parser.add_argument(
        "--batch-id",
        default=None,
        metavar="ID",
        help="Resume polling an in-flight batch instead of submitting a new one. "
        "Must be a batch submitted with the same excerpts and flags.",
    )
    parser.add_argument(
        "--print",
        dest="print_moment",
        nargs="?",
        const=RANDOM,
        metavar="MOMENT_ID",
        help="Print one moment's filled prompts to stdout and exit (id prefix "
        "accepted). Pass it bare to print a random moment.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the prompts and report; make no API calls and write nothing",
    )
    return parser


def pick_moment(excerpts: dict[str, list[dict]], prefix: str) -> dict | None:
    """The moment to print: the first id matching ``prefix``, or a random one.

    ``prefix`` is RANDOM when ``--print`` has no value; the pick is then from every
    loaded split.
    """
    flat = [record for records in excerpts.values() for record in records]
    if prefix is RANDOM:
        return random.choice(flat) if flat else None
    return next((r for r in flat if r["moment_id"].startswith(prefix)), None)


def _print_prompts(
    excerpts: dict[str, list[dict]],
    prefix: str,
    prompts: PromptSet,
    passes=PASSES,
    width: str = EXCERPT_WIDTH,
) -> int:
    record = pick_moment(excerpts, prefix)
    if record is None:
        if prefix is RANDOM:
            print("no moments loaded to pick from", file=sys.stderr)
        else:
            print(f"no moment matching {prefix!r}", file=sys.stderr)
        return 1

    action_template = prompts.templates["action_direction"]
    over_template = prompts.templates["over_scaffolding"]
    action_path = prompts.paths["action_direction"]
    over_path = prompts.paths["over_scaffolding"]

    # Naming the moment makes a random pick reproducible: the id printed here is
    # what `--print <id>` takes to render this exact moment again.
    print(f"===== moment {record['moment_id']} ({record['split']}) =====\n")
    if "action_direction" in passes:
        print(f"===== {action_path} (@{width} excerpt) =====\n")
        print(fill(action_template, excerpt_at(record, width)))
    if "over_scaffolding" not in passes:
        return 0
    if wants_over_scaffolding(record):
        print(f"\n\n===== {over_path} (@{width} excerpt) =====\n")
        print(
            fill(
                over_template,
                excerpt_at(record, width),
                over_scaffolding_slots(over_template, record),
            )
        )
    else:
        print(f"\n\n===== {over_path} =====\n\nnot asked: {NOT_ASKED_LABEL}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)

    excerpts = load_excerpts(args.excerpt_dir, stems=tuple(args.splits))
    if args.limit is not None:
        excerpts = {stem: records[: args.limit] for stem, records in excerpts.items()}

    # Loaded before anything else uses it so an unknown --prompt-version fails
    # on every path, --print and --dry-run included.
    prompts = load_prompt_set(args.prompt_version)
    # Deduplicated and in PASSES order, however they were named.
    passes = tuple(name for name in PASSES if name in args.passes)

    # Before --print and --dry-run, which also fill prompts. The student-state
    # file is read only if an over-scaffolding prompt with {descriptions} runs.
    over_template = prompts.templates["over_scaffolding"]
    if "over_scaffolding" in passes and "{" + DESCRIPTIONS_SLOT + "}" in over_template:
        attach_descriptions(excerpts, load_student_state())

    if args.print_moment:
        return _print_prompts(
            excerpts, args.print_moment, prompts, passes, args.context_turns
        )

    # Resolved before the dry run too, so an unknown --model fails there rather
    # than only once a real round is submitted.
    cfg = phase_config(model=args.model)
    width = args.context_turns
    out_dir = prediction_dir(args.out_dir, cfg.model, prompts.version, width)

    if args.dry_run:
        _, counts = build_entries(
            [record for records in excerpts.values() for record in records],
            prompts,
            passes,
            width,
        )
        print(
            report(
                {},
                counts,
                dry_run=True,
                cfg=cfg,
                prompts=prompts,
                out_dir=out_dir,
                passes=passes,
                width=width,
            )
        )
        return 0

    # Before the batch, not after it: see check_writable.
    check_writable(out_dir, args.splits, args.overwrite)

    logger.info(
        "classifying %d moment(s) with model=%s thinking=%s prompts=v%s excerpt=%s",
        sum(len(records) for records in excerpts.values()),
        cfg.model,
        cfg.thinking,
        prompts.version,
        width,
    )

    out, counts = classify(
        excerpts, cfg, prompts, batch_id=args.batch_id, passes=passes, width=width
    )

    for stem, records in out.items():
        logger.info(
            "wrote %d prediction(s) to %s",
            len(records),
            write_split(out_dir, stem, records),
        )

    print(
        report(
            out,
            counts,
            dry_run=False,
            cfg=cfg,
            prompts=prompts,
            out_dir=out_dir,
            passes=passes,
            width=width,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
