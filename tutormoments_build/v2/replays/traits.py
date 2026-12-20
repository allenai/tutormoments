"""Generates one student persona per moment and saves them for replays to read.

Runs v1's trait generator on the dialogue up to the cut, with these changes:
- no output token cap (v1 capped at 1024),
- token usage is recorded,
- the description is taken after the last `DESCRIPTION:` marker, not the first,
- each dimension's raw output is kept.

Personas are made once; reruns skip moments already in the file. See README.md,
"Replays", for usage.
"""

import argparse
import hashlib
import logging
import random
import sys

from tutormoments.logging_setup import logging_args_parent, setup_logging
from tutormoments.usage import add_usage
from tutormoments_build.traits import (
    ALL_DIMENSIONS,
    DEFAULT_TRAIT_MODE,
    TraitGenerator,
)
from tutormoments_build.v2.common import excerpts, jsonl_runs, release_data
from tutormoments_build.v2.replays import replay_config, replay_data

logger = logging.getLogger("tutormoments_build.v2.replays.traits")

# Beside the replays that read them (replays.DEFAULT_OUT_DIR).
DEFAULT_OUT = "outputs/v2_replays/student_traits.jsonl"


class UsageRecordingAdapter:
    """Connects v1's `TraitGenerator` to the model client.

    Like v1's adapter, but it sends no output token cap and adds up the token usage
    of every call.
    """

    def __init__(self, client, thinking: dict) -> None:
        self._client = client
        self._thinking = thinking
        self.usage: dict = {}
        self.calls = 0

    def call(self, non_system_messages, system_prompt, **_ignored) -> str:
        # max_tokens and temperature from TraitGenerator are ignored: there is no
        # output cap, and v1 didn't send temperature either.
        user_text = "\n\n".join(
            m.get("content", "")
            for m in (non_system_messages or [])
            if m.get("role") in (None, "user")
        )
        response = self._client.generate(
            user_text,
            json_mode=False,
            max_tokens=0,
            thinking=self._thinking,
            cacheable_prefix=system_prompt or None,
        )
        add_usage(self.usage, response.usage)
        self.calls += 1
        return response.text or ""


MARKER = "DESCRIPTION:"


class LastMarkerTraitGenerator(TraitGenerator):
    """v1's trait generator, keeping the text after the last `DESCRIPTION:` marker.

    The model sometimes writes the marker while planning, before its real answer.
    v1 kept everything after the first marker, which could include that plan. Each
    dimension's raw output is also saved, so it can be re-parsed without another
    call.
    """

    def __init__(self, model) -> None:
        super().__init__(model)
        self.raw_outputs: dict[str, str] = {}
        self._last_raw = ""

    def parse_trait_output(self, raw_output: str) -> tuple:
        self._last_raw = raw_output
        if MARKER in raw_output:
            return raw_output.rsplit(MARKER, 1)[1].strip(), raw_output
        return raw_output.strip(), raw_output

    def generate_trait(self, conversation_text, trait_mode, **kwargs) -> str:
        description = super().generate_trait(
            conversation_text=conversation_text, trait_mode=trait_mode, **kwargs
        )
        base, _ = self.parse_trait_type(trait_mode)
        if base in ALL_DIMENSIONS:
            if not description:
                raise ValueError(f"empty {base} description")
            self.raw_outputs[base] = self._last_raw
        return description


def generate_persona(
    prefix: str, client, thinking: dict, trait_mode: str = DEFAULT_TRAIT_MODE
) -> tuple[str, dict, int, dict]:
    """One persona: (persona, token usage, call count, raw output by dimension)."""
    adapter = UsageRecordingAdapter(client, thinking)
    generator = LastMarkerTraitGenerator(adapter)
    persona = generator.generate_trait(conversation_text=prefix, trait_mode=trait_mode)
    return persona.strip(), adapter.usage, adapter.calls, generator.raw_outputs


def build_record(
    moment, persona, usage, calls, raw, spec, trait_mode, release=None
) -> dict:
    return {
        "moment_id": moment.moment_id,
        "transcript_id": moment.moment["transcript_id"],
        "cut_turn": moment.moment["cut_turn"],
        "persona": persona,
        "trait_mode": trait_mode,
        "parse": f"text after the last {MARKER!r}",
        "raw_outputs": raw,
        "generator_model": spec.model,
        "thinking": spec.thinking,
        "calls": calls,
        "usage": usage,
        # The release build the moment and its transcript came from (release_data).
        "release": release,
        "generated_at": jsonl_runs.utc_now(),
    }


def load_traits(path: str = DEFAULT_OUT) -> dict[str, dict]:
    """Saved personas by `moment_id`; empty if the file doesn't exist yet."""
    return jsonl_runs.load_by_id(path)


def persona_provenance(record: dict) -> dict:
    """What a replay records about the persona it used.

    The persona text's sha256 rather than the personas file's: the file grows
    as personas are added, so its hash would change under replays that used
    the same persona.
    """
    return {
        "sha256": hashlib.sha256(record["persona"].encode("utf-8")).hexdigest(),
        "generator_model": record.get("generator_model"),
        "thinking": record.get("thinking"),
        "trait_mode": record.get("trait_mode"),
        "generated_at": record.get("generated_at"),
        "build_id": (record.get("release") or {}).get("build_id"),
    }


def persona_builds(
    traits: dict[str, dict], moment_ids, build_id: str | None
) -> tuple[list[str], list[str]]:
    """``(other_build, no_build)``: moment IDs whose persona isn't from ``build_id``.

    ``other_build`` names another build; ``no_build`` names none (made before
    builds were recorded). Moments without a persona are left out.
    """
    other, unbuilt = [], []
    for moment_id in moment_ids:
        record = traits.get(moment_id)
        if not record:
            continue
        persona_build = (record.get("release") or {}).get("build_id")
        if persona_build is None:
            unbuilt.append(moment_id)
        elif persona_build != build_id:
            other.append(moment_id)
    return other, unbuilt


def persona_for(traits: dict[str, dict], moment_id: str) -> str:
    """The saved persona for a moment. Raises if missing; replays never make one."""
    record = traits.get(moment_id)
    if not record or not record.get("persona"):
        raise KeyError(
            f"no frozen persona for moment {moment_id}; run "
            "`python -m tutormoments_build.v2.replays.traits` first"
        )
    return record["persona"]


def generate(
    moments,
    out_path: str,
    *,
    client,
    spec,
    overwrite: bool = False,
    concurrency: int = 4,
    trait_mode: str = DEFAULT_TRAIT_MODE,
    release: dict | None = None,
) -> list[dict]:
    """Generate personas for moments not yet in `out_path`, saving each as it's made.

    See `jsonl_runs.run` for how reruns and `overwrite` work.
    """

    def one(moment):
        prefix = replay_data.dialogue_prefix(moment)
        persona, usage, calls, raw = generate_persona(
            prefix, client, spec.thinking, trait_mode
        )
        return build_record(
            moment, persona, usage, calls, raw, spec, trait_mode, release
        )

    return jsonl_runs.run(
        moments,
        out_path,
        one,
        overwrite=overwrite,
        concurrency=concurrency,
        release=release,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tutormoments_build.v2.replays.traits",
        description="Generate frozen student personas for v2 replays",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[logging_args_parent()],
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
    parser.add_argument("--out", default=DEFAULT_OUT, metavar="FILE")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Generate for at most N moments still missing a persona",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Generate for a seeded random N of the moments still missing a "
        "persona (file order clusters by provider and transcript)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4, metavar="N")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate personas already in the file",
    )
    parser.add_argument(
        "--print",
        dest="print_moment",
        metavar="MOMENT_ID",
        help="Print one moment's persona source (id prefix accepted) and exit",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report without any API call"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(level=args.log_level, log_file=args.log_file)

    spec = replay_config.role_spec("traits")
    moments, dropped = replay_data.load_moments(
        args.ground_truth, args.transcripts, slides_path=None
    )

    if args.print_moment:
        for moment in moments:
            if moment.moment_id.startswith(args.print_moment):
                print(replay_data.dialogue_prefix(moment))
                return 0
        print(f"no moment matching {args.print_moment!r}", file=sys.stderr)
        return 1

    existing = load_traits(args.out)
    todo = [m for m in moments if args.overwrite or m.moment_id not in existing]
    if args.sample is not None:
        todo = random.Random(args.seed).sample(todo, min(args.sample, len(todo)))
    if args.limit is not None:
        todo = todo[: args.limit]
    release = replay_data.release_provenance(
        args.ground_truth, args.transcripts, slides_path=None
    )
    if todo:
        # Checked here too so --dry-run shows it; generate checks again.
        redo = {m.moment_id for m in todo}
        try:
            jsonl_runs.check_one_build(
                [r for k, r in existing.items() if k not in redo], args.out, release
            )
        except release_data.ReleaseDataError as error:
            print(error, file=sys.stderr)
            return 1

    print(
        f"traits: {spec.model} {spec.thinking}, mode {DEFAULT_TRAIT_MODE}\n"
        f"  moments: {len(moments)} located"
        + (f", dropped {dict(dropped)}" if dropped else "")
        + f"\n  already in {args.out}: "
        f"{sum(m.moment_id in existing for m in moments)}\n"
        f"  to generate: {len(todo)}"
    )
    if args.dry_run or not todo:
        return 0

    from tutormoments.client import get_client

    written = generate(
        todo,
        args.out,
        client=get_client(spec.model),
        spec=spec,
        overwrite=args.overwrite,
        concurrency=args.concurrency,
        release=release,
    )
    usage: dict = {}
    for record in written:
        add_usage(usage, record["usage"])
    print(
        f"  wrote {len(written)} persona(s) to {args.out}\n"
        f"  tokens: {usage.get('input_tokens', 0)} in / "
        f"{usage.get('output_tokens', 0)} out / {usage.get('total_tokens', 0)} total"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
