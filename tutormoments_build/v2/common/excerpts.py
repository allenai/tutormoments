"""Render transcript excerpts for the v2 ground-truth moments.

Joins the release build's ``benchmark/{dev,test}.jsonl`` with its
``transcripts/<provider>.jsonl`` files (see ``release_data``) and writes the
excerpts the classification prompts read. A moment's ``source`` names its
transcripts file. Each record's ``release`` block names the build and the sha256 of
every input read.

A transcript is a list of rows: dialogue, plus enrichments (screen activity,
pauses) where the provider has them. tutoring_provider_a does;
tutoring_provider_c's transcripts are dialogue only.

Boundaries come in two forms:

- ``start_turn``/``cut_turn``/``end_turn``, from the ground truth, count dialogue
  only.
- ``start_index``/``cut_index``/``end_index`` are row positions, enrichments
  included. Excerpts are cut on these. ``locate_span`` resolves them, as in the
  annotation viewer: the start is the first row of its turn; the cut and end are
  the last rows of theirs.

An excerpt runs from its lead-up through the moment's last row. Each moment is
rendered once per ``--context-turns`` width: a number of turns before the cut, or
``full`` for the transcript from its first row.

Usage:
    python -m tutormoments_build.v2.common.excerpts --dry-run
    python -m tutormoments_build.v2.common.excerpts --context-turns 8
    python -m tutormoments_build.v2.common.excerpts --context-turns full 20
    python -m tutormoments_build.v2.common.excerpts --print 02e89625-9d6b-5e00-b40d-5d38a6adb2b3
"""

import argparse
import json
import logging
import os
import sys
from collections import Counter

from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments_build.annotation_viewer.transcripts import (
    TranscriptIndex,
    locate_span,
)
from tutormoments_build.v2.common import release_data

logger = logging.getLogger("tutormoments_build.v2.common.excerpts")

# Inside the pinned release build (or $TUTORMOMENTS_V2_RELEASE), resolved at
# import. Other v2 modules take their defaults from these names.
DEFAULT_GROUND_TRUTH_DIR = release_data.build_path("benchmark")
# One file per provider, named ``<provider>.jsonl`` after the ``source`` its
# moments carry in the ground truth.
DEFAULT_TRANSCRIPTS = (
    release_data.build_path("transcripts", "tutoring_provider_a.jsonl"),
    release_data.build_path("transcripts", "tutoring_provider_c.jsonl"),
)
DEFAULT_OUT_DIR = "data/excerpts"

# The release's split files, which are also the excerpt output stems.
SPLIT_STEMS = ("dev", "test")

DEFAULT_CONTEXT_TURNS = 20

# The "no window at all" width: the excerpt opens on the transcript's first row
# and runs to the moment's end. Spelled ``None`` in code and ``"full"`` in the
# record, because it is not a turn count and writing it as a very large one
# would read as a window that happens not to bind.
FULL = None
FULL_KEY = "full"

# Lead-up widths every excerpt is rendered at. One moment yields one excerpt per
# width, and a consumer picks the one its prompt calls for. Both v2
# classification prompts read the full transcript, so ``FULL`` is the width that
# is actually sent; 20 and 5 are kept so a round can be re-run against a narrow
# window without rebuilding this file.
DEFAULT_CONTEXT_WIDTHS = (FULL, 20, 5)

# The excerpt's one marker, and the literal string both v2 prompts name. It is
# bare: its position in the text is the whole signal. Row indices are a
# build-side artifact and turn numbers a lossy projection of them (see above),
# so printing either would add noise a reader cannot act on.
CUT_POINT = ">>> CUT POINT <<<"

# A tutor dialogue row's role in the rendered row list.
TUTOR = "TUTOR"


def width_key(width: int | None) -> str:
    """The key a width is stored under in ``excerpts``: its digits, or ``"full"``."""
    return FULL_KEY if width is FULL else str(width)


def sort_widths(keys) -> list[str]:
    """Width keys widest-first: ``full``, then descending turn counts."""
    return sorted(
        set(keys), key=lambda key: (0, 0) if key == FULL_KEY else (1, -int(key))
    )


# ===========================================================================
# Reading
# ===========================================================================


def load_ground_truth(ground_truth_dir: str) -> dict[str, list[dict]]:
    """Return {split stem: [ground-truth record, ...]} in file order.

    A missing split file is skipped, since a round may have produced only one.
    """
    out: dict[str, list[dict]] = {}
    for stem in SPLIT_STEMS:
        path = os.path.join(ground_truth_dir, f"{stem}.jsonl")
        if not os.path.exists(path):
            logger.warning("no ground-truth file at %s; skipping split", path)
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
            f"no ground-truth splits found in {ground_truth_dir} "
            f"(expected {', '.join(f'{s}.jsonl' for s in SPLIT_STEMS)})"
        )
    return out


# ===========================================================================
# Rendering
# ===========================================================================


def context_start(
    rows: list[dict],
    anchor_row: int,
    context_turns: int | None,
    max_context_rows: int | None = None,
) -> int:
    """First row of the lead-up window before ``anchor_row``.

    The window opens on the ``context_turns``-th dialogue row before the anchor, or on
    row 0 if there are fewer. Enrichments after that row are included; those just before
    it are not, so the window opens on speech.

    ``max_context_rows`` caps the window's length, for stretches of dense screen
    activity. It is ignored when ``context_turns`` is ``FULL``, which always returns row
    0.
    """
    if context_turns is FULL:
        return 0
    if context_turns <= 0:
        first = anchor_row
    else:
        seen = 0
        first = 0
        for index in range(anchor_row - 1, -1, -1):
            if rows[index]["turn_number"] is None:
                continue
            seen += 1
            first = index
            if seen == context_turns:
                break
    if max_context_rows is not None:
        first = max(first, anchor_row - max_context_rows)
    return first


def _strip_role_tag(text: str, role: str) -> str:
    """Drop a leading ``[TUTOR]`` / ``[STUDENT]`` tag that repeats the row's role.

    A tag that disagrees with the role is kept, so the mismatch stays visible.
    """
    tag = f"[{role}]"
    if role and text.startswith(tag):
        return text[len(tag) :].lstrip()
    return text


def format_row(row: dict) -> str:
    """One transcript row as a line of excerpt text.

    Dialogue prints as ``Turn N. ROLE: text``. An enrichment prints its text alone: it
    already has a tag such as ``[SCREEN INTERACTION]`` and has no turn number.
    """
    if row["turn_number"] is None:
        return row["text"]
    role = row["role"]
    return f"Turn {row['turn_number']}. {role}: {_strip_role_tag(row['text'], role)}"


def render_excerpt(
    rows: list[dict],
    boundaries: dict,
    *,
    context_turns: int | None = DEFAULT_CONTEXT_TURNS,
    max_context_rows: int | None = None,
) -> tuple[str, int]:
    """Render one moment's excerpt. Returns (text, first row rendered).

    ``boundaries`` supplies ``start_index``/``cut_index``/``end_index``. Only the cut
    is marked in the text, because it is the only boundary the prompts refer to.

    The excerpt ends at ``end_index``. Its opening is measured back from the cut, not
    from the moment's start, so every moment gets the same lead-up at a given width
    however long it is. It can therefore open inside the moment. See ``context_start``.
    """
    start_row = boundaries["start_index"]
    end_row = boundaries["end_index"]
    cut_row = boundaries["cut_index"]
    if not 0 <= start_row <= end_row < len(rows):
        raise IndexError(
            f"moment rows [{start_row}, {end_row}] fall outside the transcript's "
            f"{len(rows)} row(s)"
        )

    # Anchored on the cut alone. May land after start_row, inside the moment.
    first = context_start(rows, cut_row, context_turns, max_context_rows)

    lines = []
    for index in range(first, end_row + 1):
        lines.append(format_row(rows[index]))
        if index == cut_row:
            lines.append(CUT_POINT)

    return "\n".join(lines), first


# ===========================================================================
# Assembly
# ===========================================================================


def source_of_transcripts(path: str) -> str:
    """``.../tutoring_provider_a.jsonl`` -> ``tutoring_provider_a``."""
    return os.path.splitext(os.path.basename(path))[0]


def resolve_boundaries(moment: dict, turn_rows: dict) -> dict:
    """The moment's ``*_turn`` values as ``*_index`` row positions.

    ``turn_rows`` is ``TranscriptIndex.turn_rows``. Raises ``IndexError`` if a boundary
    has no dialogue on its side of the transcript to resolve to.
    """
    located = locate_span(turn_rows, moment)
    resolved = {
        "start_index": located["start_row"],
        "cut_index": located["cut_row"],
        "end_index": located["end_row"],
    }
    missing = [field for field, row in resolved.items() if row is None]
    if missing:
        raise IndexError(
            f"turns {moment['start_turn']}/{moment['cut_turn']}/{moment['end_turn']} "
            f"resolve to no row for {', '.join(missing)}"
        )
    return resolved


def build_record(
    moment: dict,
    rows: list[dict],
    conversation_id: str,
    *,
    context_widths: "tuple[int | None, ...]" = DEFAULT_CONTEXT_WIDTHS,
    max_context_rows: int | None = None,
) -> dict:
    """Assemble one excerpt record from a ground-truth record and its rows.

    ``excerpts`` holds one rendering per width in ``context_widths``, keyed by
    ``width_key``. Only the lead-up differs between them, so everything else is stored
    once at the top level. The labels are included so the file is usable on its own;
    join on ``moment_id`` for the rest.
    """
    excerpts = {}
    for width in context_widths:
        text, first = render_excerpt(
            rows,
            moment,
            context_turns=width,
            max_context_rows=max_context_rows,
        )
        excerpts[width_key(width)] = {
            "excerpt": text,
            # The width as asked for: a turn count, or null for FULL, whose
            # own name is the key this rendering sits under.
            "context_turns": width,
            "context_start_index": first,
            # Rows rendered before the cut -- the lead-up as the prompt sees it.
            # Measured from the cut, not the moment start, because the window is
            # the cut's: against start_index this count would go negative on a
            # window that opens inside the moment.
            "context_rows": moment["cut_index"] - first,
            # Whether the width was narrower than the moment's own pre-cut run.
            # Recorded per width so a later round can tell how much of the
            # annotated moment a given prompt actually saw.
            "opens_inside_moment": first > moment["start_index"],
        }
    span = rows[moment["start_index"] : moment["end_index"] + 1]
    enrichments = sum(1 for row in span if row["turn_number"] is None)

    # What lies after the cut is what a v2 prompt is actually asked to classify.
    # Screen activity counts: "[SCREEN INTERACTION] Tutor writes 3x7 on the
    # board" is a pedagogical move, so the two are counted separately rather
    # than folded together.
    post_cut = rows[moment["cut_index"] + 1 : moment["end_index"] + 1]
    post_cut_dialogue = sum(1 for row in post_cut if row["turn_number"] is not None)

    return {
        "moment_id": moment["moment_id"],
        "source": moment.get("source"),
        "transcript_id": moment["transcript_id"],
        "conversation_id": conversation_id,
        "split": moment["split"],
        "start_turn": moment["start_turn"],
        "cut_turn": moment["cut_turn"],
        "end_turn": moment["end_turn"],
        "start_index": moment["start_index"],
        "cut_index": moment["cut_index"],
        "end_index": moment["end_index"],
        "moment_rows": len(span),
        "moment_dialogue_rows": len(span) - enrichments,
        "moment_enrichment_rows": enrichments,
        "post_cut_rows": len(post_cut),
        "post_cut_dialogue_rows": post_cut_dialogue,
        "labels": moment["labels"],
        # The teachers' situation judgement. From prompt v5 the
        # over-scaffolding prompt is given it.
        "situation_type": moment.get("situation_type"),
        "excerpts": excerpts,
    }


def _transcript_indexes(
    moments: list[dict], transcripts_paths: "tuple[str, ...] | list[str]"
) -> dict[str, TranscriptIndex]:
    """{provider: TranscriptIndex}, each loading only its own moments' transcripts."""
    indexes: dict[str, TranscriptIndex] = {}
    for path in transcripts_paths:
        source = source_of_transcripts(path)
        if source in indexes:
            raise ValueError(f"two transcripts files for provider {source!r}")
        wanted = {m["transcript_id"] for m in moments if m.get("source") == source}
        index = indexes[source] = TranscriptIndex(path, wanted)
        logger.info(
            "%s: %d of %d transcript(s) found in %s (%d in the file)",
            source,
            len(index),
            len(wanted),
            path,
            index.total,
        )
    return indexes


def _resolved_moments(
    ground_truth: dict[str, list[dict]],
    indexes: dict[str, TranscriptIndex],
    dropped: Counter,
):
    """Yield (split stem, moment, transcript rows, conversation id) per moment.

    Each moment has its ``*_index`` boundaries added. Moments that don't resolve are
    skipped and counted by reason in ``dropped``.
    """
    for stem, records in ground_truth.items():
        for moment in records:
            source = moment.get("source")
            transcript_id = moment["transcript_id"]
            index = indexes.get(source)
            if index is None:
                dropped["no_transcripts_for_source"] += 1
                logger.warning(
                    "no transcripts file given for source %r; skipping moment %s",
                    source,
                    moment["moment_id"],
                )
                continue
            if transcript_id not in index:
                dropped["transcript_not_in_export"] += 1
                logger.warning(
                    "transcript %s is not in %s; skipping moment %s",
                    transcript_id,
                    index.path,
                    moment["moment_id"],
                )
                continue
            try:
                resolved = moment | resolve_boundaries(
                    moment, index.turn_rows(transcript_id)
                )
            except IndexError as error:
                dropped["boundaries_out_of_range"] += 1
                logger.warning("moment %s: %s", moment["moment_id"], error)
                continue
            yield (
                stem,
                resolved,
                index.rows(transcript_id),
                index.conversation_id(transcript_id) or transcript_id,
            )


def build(
    ground_truth_dir: str,
    transcripts_paths: "tuple[str, ...] | list[str]",
    *,
    context_widths: "tuple[int | None, ...]" = DEFAULT_CONTEXT_WIDTHS,
    max_context_rows: int | None = None,
) -> tuple[dict[str, list[dict]], Counter]:
    """Return ({output stem: [excerpt record, ...]}, per-reason drop counts).

    ``transcripts_paths`` holds one file per provider; each moment is looked up only in
    its own provider's file.
    """
    release_data.require_local([ground_truth_dir, *transcripts_paths])
    ground_truth = load_ground_truth(ground_truth_dir)
    moments = [moment for records in ground_truth.values() for moment in records]
    release = release_data.provenance(
        [os.path.join(ground_truth_dir, f"{stem}.jsonl") for stem in ground_truth]
        + list(transcripts_paths)
    )
    indexes = _transcript_indexes(moments, transcripts_paths)

    out: dict[str, list[dict]] = {stem: [] for stem in ground_truth}
    dropped: Counter = Counter()
    for stem, resolved, rows, conversation_id in _resolved_moments(
        ground_truth, indexes, dropped
    ):
        record = build_record(
            resolved,
            rows,
            conversation_id,
            context_widths=context_widths,
            max_context_rows=max_context_rows,
        )
        record["release"] = release
        out[stem].append(record)

    return out, dropped


def count_tutor_turns(rows: list[dict], cut_index: int, end_index: int) -> int:
    """Tutor turns after the cut, through ``end_index``.

    Consecutive tutor rows are one turn. Any other dialogue row ends the turn;
    enrichment rows don't. Counting starts fresh at the cut, so if the tutor is
    mid-turn there, the rows after it count as turn 1, like a replay's first reply.
    """
    turns, prev_role = 0, None
    for row in rows[cut_index + 1 : end_index + 1]:
        if row["turn_number"] is None:
            continue
        if row["role"] == TUTOR and prev_role != TUTOR:
            turns += 1
        prev_role = row["role"]
    return turns


def tutor_turns_by_moment(
    ground_truth_dir: str, transcripts_paths: "tuple[str, ...] | list[str]"
) -> dict[str, int]:
    """{moment_id: tutor turns between the cut and the annotated moment's end}.

    Counted from the transcripts, so it doesn't depend on any excerpt or replay.
    Moments that don't resolve are left out.
    """
    release_data.require_local([ground_truth_dir, *transcripts_paths])
    ground_truth = load_ground_truth(ground_truth_dir)
    moments = [moment for records in ground_truth.values() for moment in records]
    indexes = _transcript_indexes(moments, transcripts_paths)
    return {
        resolved["moment_id"]: count_tutor_turns(
            rows, resolved["cut_index"], resolved["end_index"]
        )
        for _, resolved, rows, _ in _resolved_moments(ground_truth, indexes, Counter())
    }


def write_split(out_dir: str, stem: str, records: list[dict]) -> str:
    """Write one split's excerpts JSONL atomically. Returns the path written."""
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


def _inside_moment_lines(out: dict[str, list[dict]], widths: list[str]) -> list[str]:
    """How often each width's excerpt opened inside the moment, not before it.

    In those moments the prompt sees less than the annotator marked. If that is nearly
    all of them, the width is probably too narrow.
    """
    records = [r for records in out.values() for r in records]
    if not records:
        return []
    lines = []
    for key in widths:
        inside = sum(1 for r in records if r["excerpts"][key]["opens_inside_moment"])
        lines.append(
            f"    @{key:<5}{inside:>5} of {len(records)} ({inside / len(records):.0%})"
        )
    return ["", "  windows opening inside the moment:", *lines] if lines else []


def report(out: dict[str, list[dict]], dropped: Counter, dry_run: bool) -> str:
    lines = [
        "",
        "DRY RUN -- nothing written" if dry_run else "Excerpts written",
        "",
    ]
    widths = sort_widths(
        w for records in out.values() for r in records for w in r["excerpts"]
    )

    lead_up = "".join(f"{f'lead-up @{w}':>15}" for w in widths)
    header = (
        f"  {'split':<12}{'source':<24}{'moments':>9}{lead_up}{'moment rows':>14}"
        f"{'enrichment rows':>18}{'with enrichments':>19}"
    )
    lines += [header, f"  {'-' * (len(header) - 2)}"]

    for stem, records in out.items():
        if not records:
            lines.append(f"  {stem:<12}{'':<24}{0:>9}")
            continue
        # Per provider, because enrichments are: a provider whose transcripts
        # carry none reads as a zero here, not as a broken join.
        by_source: dict[str, list[dict]] = {}
        for r in records:
            by_source.setdefault(r["source"] or "?", []).append(r)
        for source, group in sorted(by_source.items()):
            per_width = "".join(
                f"{sum(r['excerpts'][w]['context_rows'] for r in group) / len(group):>15.1f}"
                for w in widths
            )
            moment = sum(r["moment_rows"] for r in group) / len(group)
            enrich = sum(r["moment_enrichment_rows"] for r in group) / len(group)
            with_enrich = sum(1 for r in group if r["moment_enrichment_rows"])
            share = f"{with_enrich / len(group):.0%}"
            lines.append(
                f"  {stem:<12}{source:<24}{len(group):>9}{per_width}{moment:>14.1f}"
                f"{enrich:>18.1f}{f'{with_enrich} ({share})':>19}"
            )

    lines.append("")
    lines.append(
        "  (row counts are means per moment; lead-up @N is the N-turn window, "
        "counted back from the cut; @full is the transcript from its first row)"
    )

    lines += _inside_moment_lines(out, widths)

    if dropped:
        lines += ["", "  moments not emitted:"]
        for reason, count in sorted(dropped.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {reason:<28}{count:>5}")
    lines.append("")
    return "\n".join(lines)


# ===========================================================================
# CLI
# ===========================================================================


def context_width(value: str) -> int | None:
    """Parse one ``--context-turns`` value: a turn count, or ``full``."""
    if value.strip().lower() == FULL_KEY:
        return FULL
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a turn count or {FULL_KEY!r}, got {value!r}"
        ) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.common.excerpts",
        description="Render transcript excerpts for the v2 ground-truth moments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
    )
    parser.add_argument(
        "--ground-truth", default=DEFAULT_GROUND_TRUTH_DIR, metavar="DIR"
    )
    parser.add_argument(
        "--transcripts",
        nargs="+",
        default=list(DEFAULT_TRANSCRIPTS),
        metavar="FILE",
        help="Transcripts JSONL, one per provider, named <provider>.jsonl after "
        "the source its moments carry",
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, metavar="DIR")
    parser.add_argument(
        "--context-turns",
        type=context_width,
        nargs="+",
        default=list(DEFAULT_CONTEXT_WIDTHS),
        metavar="N",
        help="Dialogue turns of lead-up before the CUT POINT (0 for none, "
        f"{FULL_KEY!r} for the whole transcript before it). Enrichments "
        "interleaved with those turns are included. A turn window is measured "
        "from the cut alone: on a moment with a long pre-cut run it opens "
        "inside the moment, so every excerpt at a width carries the same "
        "lead-up. Pass several widths to render an excerpt at each; consumers "
        "pick the one their prompt calls for.",
    )
    parser.add_argument(
        "--max-context-rows",
        type=int,
        default=None,
        metavar="N",
        help="Cap the lead-up at N rows, for stretches of dense screen activity",
    )
    parser.add_argument(
        "--print",
        dest="print_moment",
        metavar="MOMENT_ID",
        help="Print one moment's excerpt to stdout and exit (id prefix accepted)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report without writing any file"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)

    out, dropped = build(
        args.ground_truth,
        args.transcripts,
        context_widths=tuple(args.context_turns),
        max_context_rows=args.max_context_rows,
    )

    if args.print_moment:
        for records in out.values():
            for record in records:
                if record["moment_id"].startswith(args.print_moment):
                    for key in sort_widths(record["excerpts"]):
                        rendered = record["excerpts"][key]
                        label = (
                            "whole transcript"
                            if key == FULL_KEY
                            else f"{key}-turn window"
                        )
                        print(f"===== {label} =====\n")
                        print(rendered["excerpt"])
                        print()
                    return 0
        print(f"no moment matching {args.print_moment!r}", file=sys.stderr)
        return 1

    if not args.dry_run:
        for stem, records in out.items():
            logger.info(
                "wrote %d excerpt(s) to %s",
                len(records),
                write_split(args.out_dir, stem, records),
            )

    print(report(out, dropped, dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
