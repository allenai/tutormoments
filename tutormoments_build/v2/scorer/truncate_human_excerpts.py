"""Human excerpts cut to at most N tutor turns after the cut, for a matched reference.

Replays stop after a fixed number of tutor turns while the human excerpts run to
the annotated moment's end. This writes a copy of the excerpt files whose
moments end after the Nth tutor turn following the cut, so the human tutors are
scored on a span the length of a replay's. The source excerpt files are only
read.

Replays are not bounded by the annotated moment's end, so by default neither is
this: a moment with fewer than N tutor turns before its end runs on into the
transcript until the Nth tutor turn (or the transcript ends). The span is then
the transcript after the cut, not only the annotated moment; the gold labels
still describe the annotated moment. `--within-moment` stops at the moment's
end instead, writing `..._within_moment` files.

A turn is a run of consecutive dialogue rows from one role. Enrichment rows
(screen activity, pauses) do not start or end a turn. Any other dialogue row
(the student's, or an unattributed one) ends a tutor turn. The new end is the
last row of the Nth tutor turn, by the convention `excerpts` already uses for a
moment's end: enrichments between that turn's rows are inside it, and those
after its last dialogue row are not. With `--within-moment`, a moment with N
or fewer tutor turns after the cut, and nothing after the last one, is unchanged.

Each excerpt is re-rendered from the transcripts with `excerpts.build_record`,
after checking that the moment's original boundaries reproduce its stored
excerpts exactly.

    python -m tutormoments_build.v2.scorer.truncate_human_excerpts --max-tutor-turns 3

Output: `data/excerpts_human_<N>turns/{dev,test}.jsonl`, and the same moments as
one replay-format file, `outputs/v2_human_reference/human_<N>turns.jsonl`.

The replay-format file is what makes the human reference comparable to LM
replays: `classify_replays` and `taxonomy_replays` run on it unchanged, so the
human tutor is scored by the same code, gates and prompt slots as a replay
(`{action}` and the over-scaffolding gate from the scorer's own predictions,
not gold). Its tutor is `human`; there is no simulated student.

    python -m tutormoments_build.v2.replays.classify_replays \
        outputs/v2_human_reference/human_3turns.jsonl --model claude-opus-5-5
    python -m tutormoments_build.v2.replays.taxonomy_replays \
        outputs/v2_human_reference/human_3turns__scorer-claude-opus-5-5_v9_ctx20.jsonl
"""

import argparse
import json
import os
import sys
from collections import Counter

from tutormoments_build.annotation_viewer.transcripts import TranscriptIndex
from tutormoments_build.v2.common import excerpts as X

TUTOR = "TUTOR"
DEFAULT_REPLAY_DIR = "outputs/v2_human_reference"
# ended_via for a human span that ran out before N tutor turns.
MOMENT_END = "MOMENT_END"
TRANSCRIPT_END = "TRANSCRIPT_END"


def tutor_turn_end(
    rows: list[dict], cut_index: int, end_index: int, max_turns: int
) -> int | None:
    """Index of the last dialogue row of the `max_turns`-th tutor turn after the cut.

    None when the moment ends inside or at that turn, so there is nothing to cut.
    """
    turns = 0
    prev_role = None
    last_tutor = None
    for i in range(cut_index + 1, end_index + 1):
        row = rows[i]
        if row["turn_number"] is None:
            continue
        role = row["role"]
        if role == TUTOR and prev_role != TUTOR:
            turns += 1
        if turns > max_turns or (turns == max_turns and role != TUTOR):
            return last_tutor
        if role == TUTOR:
            last_tutor = i
        prev_role = role
    return None


def count_tutor_turns(rows: list[dict], cut_index: int, end_index: int) -> int:
    """Tutor turns after the cut, through `end_index`, counted as `tutor_turn_end` does."""
    turns, prev_role = 0, None
    for row in rows[cut_index + 1 : end_index + 1]:
        if row["turn_number"] is None:
            continue
        if row["role"] == TUTOR and prev_role != TUTOR:
            turns += 1
        prev_role = row["role"]
    return turns


def as_replay(record: dict, tutor_turns: int) -> dict:
    """A truncated excerpt record in `replays.build_record`'s shape, tutor `human`.

    Carries what `classify_replays` and `taxonomy_replays` read: the excerpts,
    gold labels and situation (for the over-scaffolding prompt's oracle slots,
    as replays get), post-cut counts, and settings naming the human tutor.
    """
    max_turns = record["truncated"]["max_tutor_turns"]
    return {
        "moment_id": record["moment_id"],
        "source": record.get("source"),
        "transcript_id": record["transcript_id"],
        "conversation_id": record.get("conversation_id"),
        "split": record.get("split"),
        "start_turn": record["start_turn"],
        "cut_turn": record["cut_turn"],
        "end_turn": record["end_turn"],
        "cut_index": record["cut_index"],
        "end_index": record["end_index"],
        "labels": record["labels"],
        "situation_type": record.get("situation_type"),
        "settings": {
            "tutor": {"arm": "human", "model": "human"},
            "student": None,
            "turns": max_turns,
            "format": "flat",
        },
        "student_context": None,
        # The human's rows are in the excerpt; nothing was generated.
        "generated_rows": None,
        "post_cut_rows": record["post_cut_rows"],
        "post_cut_dialogue_rows": record["post_cut_dialogue_rows"],
        "tutor_turns": tutor_turns,
        "ended_via": {
            "turns": "TURNS",
            "moment_end": MOMENT_END,
            "transcript_end": TRANSCRIPT_END,
        }[record["truncated"]["stop"]],
        "ended_early": tutor_turns < max_turns,
        "excerpts": record["excerpts"],
        "release": record.get("release"),
        "truncated": record["truncated"],
        "persona": None,
        "student_state": None,
    }


def turn_close(rows: list[dict], turn_rows: dict, index: int) -> int:
    """The last row carrying this row's turn number (see `TranscriptIndex.turn_rows`)."""
    return turn_rows[rows[index]["turn_number"]][1]


def new_end(
    record: dict,
    rows: list[dict],
    turn_rows: dict,
    max_turns: int,
    past_moment_end: bool,
) -> tuple[int, str]:
    """(end index, why it stops there): "turns", "moment_end" or "transcript_end"."""
    cut, end = record["cut_index"], record["end_index"]
    limit = len(rows) - 1 if past_moment_end else end
    last = tutor_turn_end(rows, cut, limit, max_turns)
    if last is not None:
        return turn_close(rows, turn_rows, last), "turns"
    if not past_moment_end:
        return end, "moment_end"
    # The transcript ran out inside or before the Nth tutor turn: end on its
    # last dialogue turn, never before the moment's own end.
    dialogue = [i for i in range(cut + 1, limit + 1) if rows[i]["turn_number"]]
    if not dialogue:
        return end, "transcript_end"
    return max(end, turn_close(rows, turn_rows, dialogue[-1])), "transcript_end"


def truncate(
    record: dict,
    rows: list[dict],
    turn_rows: dict,
    max_turns: int,
    past_moment_end: bool = True,
) -> dict:
    """The excerpt record ending after `max_turns` tutor turns after the cut."""
    check = X.build_record(record, rows, record["conversation_id"])
    if check["excerpts"] != record["excerpts"]:
        raise ValueError(
            f"moment {record['moment_id']}: the transcripts no longer reproduce its "
            "stored excerpts; rebuild the excerpt files first"
        )
    end_index, stop = new_end(record, rows, turn_rows, max_turns, past_moment_end)
    end_turn = next(
        rows[i]["turn_number"]
        for i in range(end_index, -1, -1)
        if rows[i]["turn_number"] is not None
    )
    moment = record | {"end_index": end_index, "end_turn": end_turn}
    out = X.build_record(moment, rows, record["conversation_id"])
    out["release"] = record.get("release")
    out["truncated"] = {
        "max_tutor_turns": max_turns,
        "past_moment_end": past_moment_end,
        "stop": stop,
        "cut": end_index < record["end_index"],
        "extended": end_index > record["end_index"],
        "original_end_turn": record["end_turn"],
        "original_end_index": record["end_index"],
        "original_post_cut_rows": record["post_cut_rows"],
    }
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.scorer.truncate_human_excerpts",
        description="Cut human excerpts to at most N tutor turns after the cut",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--max-tutor-turns", type=int, default=3, metavar="N")
    parser.add_argument("--excerpt-dir", default=X.DEFAULT_OUT_DIR, metavar="DIR")
    parser.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help="Default: data/excerpts_human_<N>turns[_within_moment]",
    )
    parser.add_argument(
        "--within-moment",
        action="store_true",
        help="Stop at the annotated moment's end instead of running on into "
        "the transcript to reach N tutor turns",
    )
    parser.add_argument(
        "--replay-out",
        default=None,
        metavar="FILE",
        help=f"Default: {DEFAULT_REPLAY_DIR}/human_<N>turns[_within_moment].jsonl",
    )
    parser.add_argument(
        "--skip-excerpts",
        action="store_true",
        help="Write only the replay-format file",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_tutor_turns < 1:
        print("--max-tutor-turns must be at least 1", file=sys.stderr)
        return 2
    name = f"human_{args.max_tutor_turns}turns" + (
        "_within_moment" if args.within_moment else ""
    )
    out_dir = args.out_dir or f"data/excerpts_{name}"
    if os.path.abspath(out_dir) == os.path.abspath(args.excerpt_dir):
        print("--out-dir must differ from --excerpt-dir", file=sys.stderr)
        return 2
    splits = {}
    for stem in X.SPLIT_STEMS:
        path = os.path.join(args.excerpt_dir, f"{stem}.jsonl")
        with open(path, encoding="utf-8") as fh:
            splits[stem] = [json.loads(line) for line in fh if line.strip()]
    replay_out = args.replay_out or os.path.join(DEFAULT_REPLAY_DIR, f"{name}.jsonl")
    targets = [replay_out]
    if not args.skip_excerpts:
        targets += [os.path.join(out_dir, f"{stem}.jsonl") for stem in splits]
    existing = [p for p in targets if os.path.exists(p)]
    if existing and not args.overwrite and not args.dry_run:
        print(f"{', '.join(existing)} exist; pass --overwrite", file=sys.stderr)
        return 1

    records = [r for rs in splits.values() for r in rs]
    indexes = {}
    for path in X.DEFAULT_TRANSCRIPTS:
        source = X.source_of_transcripts(path)
        wanted = {r["transcript_id"] for r in records if r.get("source") == source}
        indexes[source] = TranscriptIndex(path, wanted)

    replays = []
    for stem, rs in splits.items():
        out, counts = [], Counter()
        for r in rs:
            index = indexes[r["source"]]
            tid = r["transcript_id"]
            rows = index.rows(tid)
            t = truncate(
                r,
                rows,
                index.turn_rows(tid),
                args.max_tutor_turns,
                past_moment_end=not args.within_moment,
            )
            tr = t["truncated"]
            counts[
                "cut" if tr["cut"] else "extended" if tr["extended"] else "unchanged"
            ] += 1
            counts["rows_before"] += r["post_cut_rows"]
            counts["rows_after"] += t["post_cut_rows"]
            out.append(t)
            turns = count_tutor_turns(rows, t["cut_index"], t["end_index"])
            counts[f"tutor_turns_{min(turns, args.max_tutor_turns)}"] += 1
            replays.append(as_replay(t, turns))
        print(
            f"{stem}: {len(out)} moments, {counts['cut']} cut, "
            f"{counts['extended']} extended past the moment's end, "
            f"{counts['unchanged']} unchanged; post-cut rows "
            f"{counts['rows_before']:,} -> {counts['rows_after']:,}\n"
            "  tutor turns after the cut: "
            + ", ".join(
                f"{n}: {counts[f'tutor_turns_{n}']}"
                for n in range(args.max_tutor_turns + 1)
            )
        )
        if not args.dry_run and not args.skip_excerpts:
            print(f"  -> {X.write_split(out_dir, stem, out)}")
    if not args.dry_run:
        os.makedirs(os.path.dirname(replay_out) or ".", exist_ok=True)
        tmp = f"{replay_out}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for record in replays:
                fh.write(json.dumps(record) + "\n")
        os.replace(tmp, replay_out)
        print(f"{len(replays)} moments as replays -> {replay_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
