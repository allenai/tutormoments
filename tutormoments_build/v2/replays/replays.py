"""Replays v2 moments: an LM tutor and a simulated student continue a real
transcript from its cut point.

Usage, what each side sees and the output paths are in README.md, "Replays". The loop
follows v1's `tutormoments.conversation.run_conversation`.

The prompt version sets how the models see the conversation: as one flat prompt or as
chat turns (see `replay_prompts`). The scorer and taxonomy read the flat excerpt either
way.
"""

import argparse
import logging
import os
import random
import sys

from tutormoments.conversation import (
    END_TOKEN,
    NEW_MESSAGE_DELIMITER,
    NEXT_DELIMITER,
    NEXT_PROBLEM_TOKEN,
    PROBLEM_CHANGE_TOKEN,
)
from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments.usage import add_usage
from tutormoments_build.v2.common import (
    chat_render,
    excerpts,
    jsonl_runs,
    release_data,
)
from tutormoments_build.v2.replays import (
    finetuned_student,
    replay_config,
    replay_data,
    replay_prompts,
    traits,
)
from tutormoments_build.v2.scorer import classify_excerpts

logger = logging.getLogger("tutormoments_build.v2.replays.replays")

DEFAULT_OUT_DIR = "outputs/v2_replays"
DEFAULT_TURNS = 3
DEFAULT_STUDENT_PROMPT = replay_prompts.CONSISTENT
# Provider A has no session information, so its context is empty.
NO_CONTEXT = ""
EMPTY_TURN = "..."
# Times a turn is asked for before a blank reply is recorded as EMPTY_TURN.
BLANK_REPLY_ATTEMPTS = 3
# Seconds allowed per model call. Gemini counts the whole reply against it, reasoning
# included, so a short limit would favour replies with less reasoning.
CALL_TIMEOUT = 600


# ===========================================================================
# What the tutor and student see
# ===========================================================================


def transcript_so_far(moment: replay_data.ReplayMoment) -> str:
    """The transcript through the cut row, screen-activity and pause rows included."""
    return "\n".join(
        excerpts.format_row(row) for row in moment.rows[: moment.cut_index + 1]
    )


def reference_transcript(
    moment: replay_data.ReplayMoment, fmt: str = replay_prompts.FLAT
) -> str:
    """The real rows after the cut, through the moment's end ('' if none).

    Chat format renders screen rows as `chat_render`'s XML elements, to match the chat.
    """
    rows = moment.rows[moment.cut_index + 1 : moment.end_index + 1]
    if fmt == replay_prompts.CHAT:
        return chat_render.reference_text(rows)
    return "\n".join(excerpts.format_row(row) for row in rows)


def run_format(
    tutor_prompts: replay_prompts.RolePrompts,
    student_prompts: replay_prompts.RolePrompts,
) -> str:
    """The run's format; one run never mixes flat and chat prompts."""
    if tutor_prompts.format != student_prompts.format:
        raise ValueError(
            f"tutor prompts v{tutor_prompts.version} are {tutor_prompts.format} "
            f"but student prompts v{student_prompts.version} are "
            f"{student_prompts.format}; choose versions of the same format"
        )
    return tutor_prompts.format


def tutor_chat(
    prefix: list[dict], generated: list[dict], prompts: replay_prompts.RolePrompts
) -> tuple[list[dict], int | None]:
    """The tutor's messages for its next call, and the cache breakpoint index."""
    kwargs = {
        "session_start": prompts.texts["session_start"],
        "awaiting_reply": prompts.texts["awaiting_reply"],
    }
    messages = chat_render.chat_messages(prefix, generated, "tutor", **kwargs)
    stable = chat_render.prefix_messages(prefix, "tutor", **kwargs)
    return messages, cache_through(stable, messages)


def student_chat(
    prefix: list[dict], generated: list[dict], prompts: replay_prompts.RolePrompts
) -> tuple[list[dict], int | None]:
    """The student's messages for its next call, and the cache breakpoint index."""
    start = prompts.texts["session_start"]
    messages = chat_render.chat_messages(
        prefix, generated, "student", session_start=start
    )
    stable = chat_render.prefix_messages(prefix, "student", session_start=start)
    return messages, cache_through(stable, messages)


def cache_through(stable: list[dict], messages: list[dict]) -> int | None:
    """Index of the last prefix message that is the same on every call, or None.

    Normally that is the prefix's last message. If the first generated turn merges into
    that message, its content changes, so the index is one earlier. This happens in the
    student view when the prefix ends on the tutor or the environment.
    """
    last = len(stable) - 1
    if messages[last] != stable[last]:
        last -= 1
    return last if last >= 0 else None


def _years(years: list[int]) -> str:
    if len(years) == 1:
        return f"Year {years[0]}."
    if years == list(range(years[0], years[-1] + 1)):
        return f"Years {years[0]}-{years[-1]}."
    # Not consecutive, so list them; a range would imply a missing year.
    return f"Years {', '.join(map(str, years))}."


def student_context(moment: replay_data.ReplayMoment) -> str:
    """The student context: provider C's year(s), then each objective with its slides.

    Empty for provider A, which has none. The transcripts don't say which slide was up
    when, so the whole session's slides are given, in session order.
    """
    if not moment.problems:
        return NO_CONTEXT
    years = sorted({p["year"] for p in moment.problems if p["year"] is not None})
    decks: dict[str, list[str]] = {}
    for problem in moment.problems:
        if problem["objective"]:
            decks.setdefault(problem["objective"], []).append(problem["slide_text"])
    if not decks:
        return NO_CONTEXT
    lines = [_years(years)] if years else []
    for title, slides in decks.items():
        lines += (
            ["", f"Learning objective: {title}"]
            if lines
            else [f"Learning objective: {title}"]
        )
        for number, text in enumerate(slides, 1):
            lines += ["", f"Session Content {number}:", text]
    return "\n".join(lines)


# ===========================================================================
# Turn handling (as in v1)
# ===========================================================================


def parse_tutor_tokens(text: str) -> tuple[str, bool, bool]:
    """Remove `[END]` / `[PROBLEM_CHANGE]` from a tutor reply, as v1 does.

    Returns (text, ended, problem_change).
    """
    has_end = END_TOKEN in text
    has_change = PROBLEM_CHANGE_TOKEN in text or NEXT_PROBLEM_TOKEN in text
    cleaned = (
        text.replace(END_TOKEN, "")
        .replace(PROBLEM_CHANGE_TOKEN, "")
        .replace(NEXT_PROBLEM_TOKEN, "")
        .rstrip()
    )
    if has_end:
        return cleaned, True, False
    return cleaned, False, has_change


def split_messages(text: str) -> list[str]:
    """Split a reply into messages on `[NEW_MESSAGE]` or `[NEXT]`, as v1 does."""
    parts = text.replace(NEW_MESSAGE_DELIMITER, NEXT_DELIMITER).split(NEXT_DELIMITER)
    return [p.strip() for p in parts if p.strip()]


def next_turn_number(moment: replay_data.ReplayMoment) -> int:
    """The first generated turn's number: one past the last real turn up to the cut."""
    numbers = [
        row["turn_number"]
        for row in moment.rows[: moment.cut_index + 1]
        if row["turn_number"] is not None
    ]
    return max(numbers) + 1


# ===========================================================================
# The loop
# ===========================================================================


def is_blank(raw: str) -> bool:
    """Whether a reply says nothing: no text, and no token ending the replay."""
    text, ended, problem_change = parse_tutor_tokens(raw)
    return not (split_messages(text) or ended or problem_change)


def replay(
    moment: replay_data.ReplayMoment,
    *,
    turns: int,
    tutor_client,
    tutor_thinking: dict,
    tutor_mode: str,
    tutor_prompts: replay_prompts.RolePrompts,
    student_client,
    student_thinking: dict,
    student_prompts: replay_prompts.RolePrompts,
    persona: str | None,
    student_mode: str = "oracle",
    facets: list[str] | None = None,
) -> dict:
    """Run one replay and return its generated rows, calls, usage and how it ended.

    The tutor speaks first, then they alternate until there are `turns` tutor turns, or
    the tutor sends `[END]` or `[PROBLEM_CHANGE]`. A blank reply is asked for again, up to
    `BLANK_REPLY_ATTEMPTS` times in all; if the last is blank too, the turn is recorded
    as "...". `calls` has one entry per turn, with any earlier blank attempts under
    `blank_attempts`; `usage` counts every attempt.

    What each student needs:

    - oracle: `persona`.
    - consistent: `facets`, the moment's student-state facets (may be empty), if the
      prompt version uses them (`replay_prompts.uses_facets`).
    - finetuned: neither. `student_client` is a `FinetunedStudent`, given the transcript
      so far as plain turns.
    """
    if turns < 1:
        raise ValueError("a replay needs at least one tutor turn")
    fmt = run_format(tutor_prompts, student_prompts)
    prefix = transcript_so_far(moment)
    prefix_rows = moment.rows[: moment.cut_index + 1]
    context = student_context(moment)
    reference = reference_transcript(moment, fmt) or None

    tutor_system = replay_prompts.tutor_system_prompt(
        tutor_prompts, tutor_mode, context
    )
    student_system = None
    if student_mode == replay_prompts.FINETUNED:
        pass
    elif turns > 1 and student_mode == replay_prompts.CONSISTENT:
        if facets is None and replay_prompts.uses_facets(student_prompts):
            raise ValueError(f"moment {moment.moment_id} has no student-state facets")
        student_system = replay_prompts.consistent_system_prompt(
            student_prompts,
            student_context=context,
            facets=facets,
            situation_type=moment.moment.get("situation_type"),
        )
    elif turns > 1:
        if not persona:
            raise ValueError(f"moment {moment.moment_id} has no persona")
        student_system = replay_prompts.student_system_prompt(
            student_prompts,
            student_context=context,
            reference_transcript=reference,
            persona=persona,
        )

    extra = ""
    number = next_turn_number(moment)
    rows: list[dict] = []
    calls: list[dict] = []
    usage = {"tutor": {}, "student": {}}

    def call(role, client, thinking, prompts, system):
        if role == "student" and student_mode == replay_prompts.FINETUNED:
            generated = (
                chat_render.flat_rows(rows) if fmt == replay_prompts.CHAT else rows
            )
            reply = client.next_turn(
                finetuned_student.turns_from_rows(prefix_rows + generated)
            )
            add_usage(usage[role], reply.usage)
            calls.append(
                {
                    "role": role,
                    "text": reply.text,
                    "usage": reply.usage,
                    # Stuck samples resampled away (the model card's rules).
                    "rejected": reply.rejected,
                }
            )
            return reply.text
        if fmt == replay_prompts.CHAT:
            build = tutor_chat if role == "tutor" else student_chat
            messages, through = build(prefix_rows, rows, prompts)
            # max_tokens=0: the benchmark never caps output.
            response = client.generate_chat(
                system,
                messages,
                cache_through=through,
                max_tokens=0,
                timeout=CALL_TIMEOUT,
                stream=True,
                thinking=thinking,
            )
        else:
            head, tail = replay_prompts.role_prompt(prompts, system, prefix, extra)
            response = client.generate(
                tail,
                json_mode=False,
                max_tokens=0,
                cacheable_prefix=head,
                timeout=CALL_TIMEOUT,
                stream=True,
                thinking=thinking,
            )
        call_usage = dict(response.usage or {})
        add_usage(usage[role], call_usage)
        calls.append({"role": role, "text": response.text or "", "usage": call_usage})
        return response.text or ""

    def ask(role, *args):
        """`call`, repeated while the reply is blank."""
        blanks = []
        while True:
            raw = call(role, *args)
            if not is_blank(raw) or len(blanks) + 1 == BLANK_REPLY_ATTEMPTS:
                break
            blanks.append(calls.pop())
            logger.warning(
                "%s: blank %s reply (attempt %d/%d, finish reason %s)",
                moment.moment_id,
                role,
                len(blanks),
                BLANK_REPLY_ATTEMPTS,
                blanks[-1]["usage"].get("finish_reason"),
            )
        if blanks:
            calls[-1]["blank_attempts"] = blanks
        return raw

    def append(role, messages):
        nonlocal extra, number
        for message in messages:
            row = {"turn_number": number, "role": role.upper(), "text": message}
            rows.append(row)
            extra += f"\n{excerpts.format_row(row)}"
            number += 1

    ended_via = "TURNS"
    for tutor_turn in range(1, turns + 1):
        raw = ask("tutor", tutor_client, tutor_thinking, tutor_prompts, tutor_system)
        text, ended, problem_change = parse_tutor_tokens(raw)
        messages = split_messages(text)
        if not messages and not (ended or problem_change):
            messages = [EMPTY_TURN]
        append("tutor", messages)
        if ended or problem_change:
            ended_via = "END" if ended else "PROBLEM_CHANGE"
            break
        if tutor_turn == turns:
            break
        raw = ask(
            "student", student_client, student_thinking, student_prompts, student_system
        )
        if student_mode == replay_prompts.FINETUNED:
            # One turn, as the model's own `simulate` keeps it: never split.
            append("student", [raw] if raw.strip() else [EMPTY_TURN])
        else:
            append("student", split_messages(raw) or [EMPTY_TURN])

    tutor_turns = sum(c["role"] == "tutor" for c in calls)
    return {
        "generated_rows": rows,
        "tutor_turns": tutor_turns,
        # How the replay stopped, and whether it stopped before `turns`.
        "ended_via": ended_via,
        "ended_early": tutor_turns < turns,
        "calls": calls,
        "usage": usage,
        "student_context": context,
    }


def replay_excerpt(
    moment: replay_data.ReplayMoment,
    rows: list[dict],
    width=excerpts.FULL,
    fmt: str = replay_prompts.FLAT,
) -> tuple[str, int]:
    """The replay as an excerpt: lead-up, CUT POINT marker, then the generated rows.

    Returns (text, index of the first row). The lead-up matches the human excerpt's at
    the same `width`, so both are scored on the same context. In chat format, XML screen
    elements the model wrote are converted to the human transcripts' form
    (`chat_render.flat_rows`).
    """
    if fmt == replay_prompts.CHAT:
        rows = chat_render.flat_rows(rows)
    first = excerpts.context_start(moment.rows, moment.cut_index, width)
    lines = [
        excerpts.format_row(row) for row in moment.rows[first : moment.cut_index + 1]
    ]
    lines.append(excerpts.CUT_POINT)
    lines += [excerpts.format_row(row) for row in rows]
    return "\n".join(lines), first


def replay_excerpts(
    moment: replay_data.ReplayMoment, rows: list[dict], fmt: str = replay_prompts.FLAT
) -> dict:
    """The replay excerpt at each width the human excerpts have."""
    out = {}
    for width in excerpts.DEFAULT_CONTEXT_WIDTHS:
        text, first = replay_excerpt(moment, rows, width, fmt)
        out[excerpts.width_key(width)] = {
            "excerpt": text,
            "context_turns": width,
            "context_start_index": first,
            "context_rows": moment.cut_index - first,
        }
    return out


def build_record(
    moment: replay_data.ReplayMoment,
    result: dict,
    settings: dict,
    release: dict | None = None,
    persona: dict | None = None,
    student_state: dict | None = None,
) -> dict:
    m = moment.moment
    rows = result["generated_rows"]
    return {
        "moment_id": moment.moment_id,
        "source": m.get("source"),
        "transcript_id": m["transcript_id"],
        "conversation_id": moment.conversation_id,
        "start_turn": m["start_turn"],
        "cut_turn": m["cut_turn"],
        "end_turn": m["end_turn"],
        "cut_index": moment.cut_index,
        "end_index": moment.end_index,
        # Gold labels for the moment at the cut. Classification reads
        # situation_type for the over-scaffolding prompt.
        "labels": m["labels"],
        "situation_type": m.get("situation_type"),
        "settings": settings,
        # The student context the tutor and student were given.
        "student_context": result["student_context"],
        "generated_rows": rows,
        "post_cut_rows": len(rows),
        "post_cut_dialogue_rows": len(rows),
        "tutor_turns": result["tutor_turns"],
        "ended_via": result["ended_via"],
        "ended_early": result["ended_early"],
        "usage": result["usage"],
        "calls": result["calls"],
        # The scorer's input; generated_rows keep the models' own text.
        "excerpts": replay_excerpts(
            moment, rows, settings.get("format", replay_prompts.FLAT)
        ),
        # The release build the moment and its transcript came from (release_data).
        "release": release,
        # The persona the oracle student played (traits.persona_provenance); None for
        # the other students and at N=1.
        "persona": persona,
        # The consistent student's facets and their source file
        # (student_state_provenance); None for the other students, prompt versions
        # that don't use facets, and at N=1.
        "student_state": student_state,
        "generated_at": jsonl_runs.utc_now(),
    }


# ===========================================================================
# Settings and paths
# ===========================================================================


def student_state_provenance(state: dict) -> dict:
    """What a replay records of the student-state record it was given."""
    return {
        "facets": state["facets"],
        "source_file": state[classify_excerpts.STATE_SOURCE_KEY],
    }


def settings_for(
    arm,
    tutor_mode,
    tutor_prompts,
    student,
    student_prompts,
    turns,
    student_mode="oracle",
    finetuned=None,
) -> dict:
    """The settings that define a replay run, stored on every record.

    `finetuned`, if given, is the finetuned student's settings
    (`finetuned_student.yaml`), which replace the configured student's.
    """
    student_block = {
        "model": student.model,
        "thinking": student.thinking,
        "prompt": student_mode,
        "prompt_version": student_prompts.version,
    }
    if finetuned is not None:
        student_block = {
            "model": finetuned_student.short_name(finetuned),
            "repository": finetuned["model"],
            "revision": finetuned["revision"],
            "serving": finetuned["serving"],
            "thinking": None,
            "decoding": finetuned["decoding"],
            "resample": finetuned["resample"],
            "max_words": finetuned["max_words"],
            "prompt": student_mode,
            "prompt_version": finetuned["prompt_version"],
        }
    return {
        "tutor": {
            "arm": arm.name,
            "model": arm.model,
            "thinking": arm.thinking,
            "prompt": tutor_mode,
            "prompt_version": tutor_prompts.version,
        },
        "student": student_block,
        "turns": turns,
        "format": run_format(tutor_prompts, student_prompts),
    }


def replay_path(out_dir: str, settings: dict) -> str:
    """Where a run's replays are written (see README.md, "Replays")."""
    tutor, student = settings["tutor"], settings["student"]
    # The oracle student's files carry no mode tag.
    mode = student.get("prompt", "oracle")
    tag = "" if mode == "oracle" else f"_{mode}"
    return os.path.join(
        out_dir,
        tutor["arm"],
        f"{tutor['prompt']}_v{tutor['prompt_version']}",
        f"n{settings['turns']}",
        f"student-{student['model']}{tag}_sp{student['prompt_version']}.jsonl",
    )


# ===========================================================================
# CLI
# ===========================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.replays.replays",
        description="Replay v2 moments with an LM tutor and a simulated student",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
    )
    parser.add_argument(
        "--tutor",
        nargs="+",
        required=True,
        metavar="ARM",
        help="benchmark_models arm(s) to replay as the tutor",
    )
    parser.add_argument(
        "--tutor-prompt", default="plain", choices=replay_prompts.TUTOR_MODES
    )
    parser.add_argument(
        "--tutor-prompt-version",
        default=None,
        metavar="N",
        help="Default: the newest under prompts/v2/tutor/",
    )
    parser.add_argument(
        "--student-prompt",
        default=DEFAULT_STUDENT_PROMPT,
        choices=replay_prompts.STUDENT_MODES,
        help="oracle: imitate the real student from the post-cut reference and a "
        "persona. consistent (chat versions): play the student the teachers "
        "described, from --student-state and the situation type. finetuned: the "
        "fine-tuned next-turn model (finetuned_student.yaml)",
    )
    parser.add_argument(
        "--student-state",
        default=classify_excerpts.DEFAULT_STUDENT_STATE,
        metavar="FILE",
        help="decompose_situation.py's facets, for --student-prompt consistent with "
        "a student prompt version that has a {descriptions} slot",
    )
    parser.add_argument(
        "--student-prompt-version",
        default=None,
        metavar="N",
        help="Default: the newest under prompts/v2/student/",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=DEFAULT_TURNS,
        metavar="N",
        help="Generated tutor turns (a student reply between each)",
    )
    parser.add_argument(
        "--ground-truth", default=excerpts.DEFAULT_GROUND_TRUTH_DIR, metavar="DIR"
    )
    parser.add_argument(
        "--transcripts",
        nargs="+",
        default=list(excerpts.DEFAULT_TRANSCRIPTS),
        metavar="FILE",
    )
    parser.add_argument(
        "--slides",
        default=replay_data.DEFAULT_SLIDES,
        metavar="FILE",
        help="Provider C transcripts whose `problems` carry the slide text "
        "(for the student context)",
    )
    parser.add_argument("--traits", default=traits.DEFAULT_OUT, metavar="FILE")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, metavar="DIR")
    parser.add_argument("--limit", type=int, default=None, metavar="N")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="A seeded random N of all moments. Rerunning finishes the same N; a "
        "larger N may not contain a smaller one",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4, metavar="N")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace replays already written"
    )
    parser.add_argument(
        "--print",
        dest="print_moment",
        metavar="MOMENT_ID",
        help="Print a written replay's excerpt (id prefix accepted) and exit",
    )
    parser.add_argument(
        "--show-prompt",
        metavar="MOMENT_ID",
        help="Print the first tutor call's prompt for a moment and exit "
        "(chat format: the system prompt, then each message with its role)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report without any API call"
    )
    return parser


def _find(moments, prefix):
    for moment in moments:
        if moment.moment_id.startswith(prefix):
            return moment
    return None


def main(argv: list[str] | None = None) -> int:
    from tutormoments.config import resolve_arm

    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)
    if args.turns < 1:
        print("--turns must be at least 1", file=sys.stderr)
        return 2

    # Load config and prompts first, so a mistake fails before any API call.
    arms = [resolve_arm(name) for name in args.tutor]
    student = replay_config.role_spec("student")
    tutor_prompts = replay_prompts.load_tutor_prompts(args.tutor_prompt_version)
    student_prompts = replay_prompts.load_student_prompts(args.student_prompt_version)
    try:
        fmt = run_format(tutor_prompts, student_prompts)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    consistent = args.student_prompt == replay_prompts.CONSISTENT
    if consistent and fmt != replay_prompts.CHAT:
        print(
            f"the consistent student prompt is chat-format only; student prompts "
            f"v{student_prompts.version} are {fmt}",
            file=sys.stderr,
        )
        return 2
    finetuned = args.student_prompt == replay_prompts.FINETUNED
    finetuned_settings = finetuned_student.load_settings() if finetuned else None
    multi = args.turns > 1
    with_facets = multi and consistent and replay_prompts.uses_facets(student_prompts)
    moments, dropped = replay_data.load_moments(
        args.ground_truth, args.transcripts, args.slides
    )
    release = replay_data.release_provenance(
        args.ground_truth, args.transcripts, args.slides
    )
    oracle = args.student_prompt == "oracle"
    personas = traits.load_traits(args.traits) if multi and oracle else {}
    states = (
        classify_excerpts.load_student_state(args.student_state) if with_facets else {}
    )

    if args.show_prompt:
        moment = _find(moments, args.show_prompt)
        if moment is None:
            print(f"no moment matching {args.show_prompt!r}", file=sys.stderr)
            return 1
        system = replay_prompts.tutor_system_prompt(
            tutor_prompts, args.tutor_prompt, student_context(moment)
        )
        if fmt == replay_prompts.CHAT:
            messages, _ = tutor_chat(
                moment.rows[: moment.cut_index + 1], [], tutor_prompts
            )
            print(f"=== system ===\n{system}")
            for message in messages:
                print(f"\n=== {message['role']} ===\n{message['content']}")
            return 0
        head, tail = replay_prompts.role_prompt(
            tutor_prompts, system, transcript_so_far(moment), ""
        )
        print(head + tail)
        return 0

    incomplete = False
    for arm in arms:
        settings = settings_for(
            arm,
            args.tutor_prompt,
            tutor_prompts,
            student,
            student_prompts,
            args.turns,
            args.student_prompt,
            finetuned_settings,
        )
        path = replay_path(args.out_dir, settings)

        if args.print_moment:
            record = next(
                (
                    r
                    for k, r in jsonl_runs.load_by_id(path).items()
                    if k.startswith(args.print_moment)
                ),
                None,
            )
            if record is None:
                print(
                    f"no replay matching {args.print_moment!r} in {path}",
                    file=sys.stderr,
                )
                return 1
            print(record["excerpts"][excerpts.FULL_KEY]["excerpt"])
            continue

        chosen = moments
        if args.sample is not None:
            # Drawn before finished moments are skipped, so a rerun completes
            # the same sample.
            chosen = random.Random(args.seed).sample(
                moments, min(args.sample, len(moments))
            )
        todo = jsonl_runs.pending(chosen, path, args.overwrite)
        if args.limit is not None:
            todo = todo[: args.limit]
        if multi and consistent:
            missing = [m.moment_id for m in todo if m.moment_id not in states]
            if with_facets and missing:
                print(
                    f"{len(missing)} moment(s) have no student-state facets in "
                    f"{args.student_state} (e.g. {missing[0]}); run `python -m "
                    "tutormoments_build.v2.ground_truth.decompose_situation`",
                    file=sys.stderr,
                )
                return 1
            unstated = [
                m.moment_id
                for m in todo
                if m.moment.get("situation_type") not in replay_prompts.SITUATION_FILES
            ]
            if unstated:
                print(
                    f"{len(unstated)} moment(s) have a situation type with no "
                    f"situation statement (e.g. {unstated[0]}); the consistent "
                    f"student covers {', '.join(replay_prompts.SITUATION_FILES)}",
                    file=sys.stderr,
                )
                return 1
        elif multi and oracle:
            missing = [m.moment_id for m in todo if m.moment_id not in personas]
            if missing:
                print(
                    f"{len(missing)} moment(s) have no persona in {args.traits} "
                    f"(e.g. {missing[0]}); run `python -m tutormoments_build.v2.replays.traits`",
                    file=sys.stderr,
                )
                return 1
            other, unbuilt = traits.persona_builds(
                personas, [m.moment_id for m in todo], release["build_id"]
            )
            if other:
                print(
                    f"{len(other)} persona(s) in {args.traits} were made from a "
                    f"release build other than {release['build_id']} (e.g. "
                    f"{other[0]}); regenerate them with `python -m "
                    "tutormoments_build.v2.replays.traits --overwrite`",
                    file=sys.stderr,
                )
                return 1
            if unbuilt:
                logger.warning(
                    "%d persona(s) in %s name no release build (made before builds "
                    "were recorded); using them",
                    len(unbuilt),
                    args.traits,
                )
        if todo:
            # Checked here too so --dry-run shows it; jsonl_runs.run checks again.
            redo = {m.moment_id for m in todo}
            try:
                jsonl_runs.check_one_build(
                    [
                        r
                        for k, r in jsonl_runs.load_by_id(path).items()
                        if k not in redo
                    ],
                    path,
                    release,
                )
            except release_data.ReleaseDataError as error:
                print(error, file=sys.stderr)
                return 1

        print(
            f"replays: tutor {arm.name} ({arm.model} {arm.thinking}), "
            f"prompt {args.tutor_prompt} v{tutor_prompts.version}, N={args.turns}, "
            f"{fmt} format\n"
            + (
                f"  student: {finetuned_settings['model']} "
                f"@{finetuned_settings['revision'][:8]}, finetuned "
                f"v{finetuned_settings['prompt_version']}"
                if finetuned
                else f"  student: {student.model} {student.thinking}, "
                f"{args.student_prompt} v{student_prompts.version}"
            )
            + ("" if args.turns > 1 else " (not called at N=1)")
            + f"\n  moments: {len(moments)} located"
            + (f", dropped {dict(dropped)}" if dropped else "")
            + f"\n  output: {path}\n  to replay: {len(todo)} "
            f"({len(todo) * args.turns} tutor + {len(todo) * (args.turns - 1)} "
            "student call(s) at most)"
        )
        if args.dry_run or not todo:
            continue

        from tutormoments.client import get_client

        tutor_client = get_client(arm.model)
        if not multi:
            student_client = None
        elif finetuned:
            student_client = finetuned_student.FinetunedStudent(finetuned_settings)
        else:
            student_client = get_client(student.model)

        def work(
            moment,
            settings=settings,
            tutor_client=tutor_client,
            student_client=student_client,
        ):
            result = replay(
                moment,
                turns=args.turns,
                tutor_client=tutor_client,
                tutor_thinking=arm.thinking,
                tutor_mode=args.tutor_prompt,
                tutor_prompts=tutor_prompts,
                student_client=student_client,
                student_thinking=student.thinking,
                student_prompts=student_prompts,
                persona=(
                    traits.persona_for(personas, moment.moment_id)
                    if multi and oracle
                    else None
                ),
                student_mode=args.student_prompt,
                facets=states[moment.moment_id]["facets"] if with_facets else None,
            )
            persona = (
                traits.persona_provenance(personas[moment.moment_id])
                if multi and oracle
                else None
            )
            state = (
                student_state_provenance(states[moment.moment_id])
                if with_facets
                else None
            )
            return build_record(moment, result, settings, release, persona, state)

        written = jsonl_runs.run(
            todo,
            path,
            work,
            overwrite=args.overwrite,
            concurrency=args.concurrency,
            release=release,
        )
        totals = {"tutor": {}, "student": {}}
        for record in written:
            for role in totals:
                add_usage(totals[role], record["usage"][role])
        print(f"  wrote {len(written)} replay(s)")
        for role, usage in totals.items():
            if usage:
                print(
                    f"  {role} tokens: {usage.get('input_tokens', 0)} in / "
                    f"{usage.get('output_tokens', 0)} out / "
                    f"{usage.get('total_tokens', 0)} total"
                )
        if len(written) < len(todo):
            print(
                f"  {len(todo) - len(written)} moment(s) failed; rerun to retry them",
                file=sys.stderr,
            )
            incomplete = True
    return 1 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
