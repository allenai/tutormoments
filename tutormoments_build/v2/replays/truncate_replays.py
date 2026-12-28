"""Cuts replays down to their first N tutor turns, for scoring a shorter span.

Keeps the same generations, so a truncated file is a paired comparison with the
file it came from: no new tutor or student calls. Each replay keeps its rows before
the Nth student turn and its excerpts are re-rendered from their own lead-up,
so the scorer sees exactly what `replays.py` would have written had the replay
stopped there.

    python -m tutormoments_build.v2.replays.truncate_replays <replays.jsonl> --keep-turns 1

Output: `<arm>/<prompt>/n<N>-of-n<source turns>/<same file name>`, beside the source's
turns directory, so it is kept apart as its own condition. Classify and
run the taxonomy on it as on any replay file. `calls` and `usage` are kept
whole: they record the generation that was paid for, not what is scored.
"""

import argparse
import json
import os
import sys

from tutormoments_build.v2.common import chat_render, excerpts, jsonl_runs
from tutormoments_build.v2.replays import replay_prompts

STUDENT = "STUDENT"


def kept_rows(rows: list[dict], keep_turns: int) -> list[dict]:
    """The first N tutor turns: rows before the Nth student turn starts.

    A student turn can be several rows in a row, so turns are counted where the
    role changes to the student, not per row.
    """
    seen = 0
    for i, row in enumerate(rows):
        if row["role"] == STUDENT and (i == 0 or rows[i - 1]["role"] != STUDENT):
            seen += 1
            if seen == keep_turns:
                return rows[:i]
    return list(rows)


def cut_excerpt(text: str, rows: list[dict], fmt: str) -> str:
    """`text` with everything after the CUT POINT marker replaced by `rows`.

    Mirrors `replays.replay_excerpt`: chat rows are flattened, then each row is
    one line after the marker.
    """
    if fmt == replay_prompts.CHAT:
        rows = chat_render.flat_rows(rows)
    at = text.index(excerpts.CUT_POINT) + len(excerpts.CUT_POINT)
    return "\n".join([text[:at], *(excerpts.format_row(r) for r in rows)])


def truncate_record(record: dict, keep_turns: int, source_file: str) -> dict:
    rows = kept_rows(record["generated_rows"], keep_turns)
    fmt = record["settings"].get("format", replay_prompts.FLAT)
    out = dict(record)
    out["generated_rows"] = rows
    out["post_cut_rows"] = len(rows)
    out["post_cut_dialogue_rows"] = len(rows)
    out["tutor_turns"] = min(record["tutor_turns"], keep_turns)
    out["excerpts"] = {
        key: {**e, "excerpt": cut_excerpt(e["excerpt"], rows, fmt)}
        for key, e in record["excerpts"].items()
    }
    out["truncated_from"] = {
        "file": source_file,
        "tutor_turns": record["tutor_turns"],
        "post_cut_rows": record["post_cut_rows"],
        "keep_turns": keep_turns,
    }
    return out


def output_path(replay_file: str, keep_turns: int) -> str:
    """`.../n3/<file>` -> `.../n1-of-n3/<file>`, for `keep_turns` 1."""
    turns_dir = os.path.dirname(replay_file)
    parent, turns = os.path.split(turns_dir)
    name = os.path.basename(replay_file)
    return os.path.join(parent, f"n{keep_turns}-of-{turns}", name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.replays.truncate_replays",
        description="Cut replays to their first N tutor turns (no API calls)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("replays", metavar="REPLAYS.jsonl", help="A replays.py file")
    parser.add_argument("--keep-turns", type=int, default=1, metavar="N")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.keep_turns < 1:
        print("--keep-turns must be at least 1", file=sys.stderr)
        return 2
    if "__scorer-" in os.path.basename(args.replays):
        print("pass a replays.py file, not a classification", file=sys.stderr)
        return 2
    replays = list(jsonl_runs.load_by_id(args.replays).values())
    if not replays:
        print(f"no replays in {args.replays}", file=sys.stderr)
        return 1
    out_path = output_path(args.replays, args.keep_turns)
    if os.path.exists(out_path) and not args.overwrite:
        print(f"{out_path} exists; pass --overwrite to replace it", file=sys.stderr)
        return 1

    records = [truncate_record(r, args.keep_turns, args.replays) for r in replays]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = f"{out_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    os.replace(tmp, out_path)
    before = sum(r["post_cut_rows"] for r in replays)
    after = sum(r["post_cut_rows"] for r in records)
    print(
        f"{len(records)} replays -> {out_path}\n"
        f"  kept {after:,} of {before:,} generated rows (first {args.keep_turns} "
        "tutor turn(s))"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
