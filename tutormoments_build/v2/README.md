### Getting the data: the release build

The research scripts read a v2 release build: the benchmark labels (`benchmark/dev.jsonl`, `benchmark/test.jsonl`), transcripts (`transcripts/<provider>.jsonl`) and, for `evaluate_taxonomy`, annotations (`annotations/<provider>.jsonl`). Which build is pinned in `release.json` beside this README. Fetch it from the `tutormoments` root:

```
export TUTORMOMENTS_RELEASE_ROOT=s3://<bucket>
tutormoments-build release pull
```

This puts the build in `temp/release/builds/<build_id>/`. Every file is checked against the build's manifest, and the manifest against the hash in `release.json`. Files a local build already has are hard-linked, not downloaded again. `--prune` deletes other local builds, and `--only benchmark/ transcripts/ annotations/` fetches just what these scripts read.

- **New builds.** Moving to a new build is a PR that changes `release.json`. After pulling that change, the scripts stop with a message to run `release pull` until you've fetched the build.
- **Trying a build before its PR.** Point `TUTORMOMENTS_V2_RELEASE` at its folder. Outputs record that it wasn't the pinned build.
- **What every output records.** Excerpts, predictions, taxonomy labels, personas, replays and replay classifications carry a `release` block: the build ID, whether it is the pinned build, and the sha256 of each input read. Replays also record the persona they used (its text's sha256, model and build).
- **Build checks.** `evaluate_scorer` and `scoring` refuse files made from a build other than the gold's, or naming none; `--allow-build-mismatch` scores them anyway and says so. `evaluate_taxonomy` scores them with a warning by default; `--no-allow-build-mismatch` refuses them. `replays` and `traits` refuse to add records to a file holding another build's (use `--overwrite` or a new file), and replays stop on a persona from another build. Personas naming no build are used with a warning.

The splits are `dev` and `test`. `iteration` is retired: regenerate old excerpts, and rename old prediction and taxonomy files from `iteration.jsonl` to `dev.jsonl` (or regenerate them).

`build_ground_truth`, `splits`, `adjudicator_agreement` and `decompose_situation` read the raw annotation exports (`data/v2_annotations/source/<provider>_annotations.jsonl` and `annotator_labels.json`). `classify_excerpts` reads the student-state facets from `data/ground_truth/student_state.jsonl`.

Excerpts exist because they format what's shown to LMs (the tutor and action classifiers): the entire transcript up to the moment to the moment's end. Once created, these are saved in `data/excerpts/`. 

```
python -m tutormoments_build.v2.common.excerpts
```

### Running and evaluating the scorer on human-human data

Example with one model: 

```
python -m tutormoments_build.v2.scorer.classify_excerpts --model gemini-4-carbon
python -m tutormoments_build.v2.scorer.evaluate_scorer --model gemini-4-carbon
```

Here, `evaluate_scorer` refers to evaluating the LM action classifier, not evaluating the LM tutor. 

We also have a taxonomy classifier for human-human moments at `taxonomy.py`. 

### Replays

A replay starts from a ground-truth moment's cut point. An LM tutor (a `benchmark_models` arm) continues the conversation, and a simulated student replies between tutor turns. The tutor's post-cut moves are then classified with the same prompts as the human-human excerpts. 

Student, scorer and persona models: the `v2_replay` block of `src/tutormoments/default_config.yaml`. Replay taxonomy uses the `v2:` block. 

#### The whole pipeline

Overall steps: replays → classification → taxonomy → scoring.

`replay_pipeline` runs the whole loop in one command. It uses each script's defaults. To change a setting, instead run the steps one by one.

```
python -m tutormoments_build.v2.replays.replay_pipeline --tutor gpt-6-astra --tutor-prompt plain --turns 3 --dry-run
python -m tutormoments_build.v2.replays.replay_pipeline --tutor gpt-6-astra --tutor-prompt plain --turns 3
python -m tutormoments_build.v2.replays.replay_pipeline --tutor gemini-4-carbon claude-sonnet-5-5 gpt-6-sol-none --tutor-prompt plain scaffolding_rigor --turns 3
```

Rerunning picks up where it stopped. An interrupted batch is resubmitted from scratch. To resume it instead, run that step's script with its `--batch-id`.

Prints the scores. Add `--json FILE` to also write them as JSON.

#### 1. Student personas

Generated once per moment from the pre-cut dialogue and frozen in `outputs/v2_replays/student_traits.jsonl`, beside the replays. Only needed for `--student-prompt oracle` with `--turns` above 1. Resumable. 

```
python -m tutormoments_build.v2.replays.traits --dry-run
python -m tutormoments_build.v2.replays.traits --sample 20
python -m tutormoments_build.v2.replays.traits
```

#### 2. Replays

`--turns N` is the number of generated tutor turns (default 3). A replay always starts and ends on a tutor turn.

- **The tutor sees** the whole transcript up to and including the cut row (no cut marker).
- **The student, by default** (`--student-prompt consistent`, chat versions only), sees the same transcript and no reference. It is told a statement of the moment's situation type and, if the student prompt version has a `{descriptions}` slot, the teachers' student-state facets (`--student-state`, the same ones the over-scaffolding scorer gets). A moment whose facet list is empty gets only the situation statement. It is not given the student context below.
- **Or, with `--student-prompt oracle`**, the student also sees the real post-cut turns through the moment's end, as a reference to imitate, and plays a generated persona (step 1).
- **Or, with `--student-prompt finetuned`**, the student is `tutormoments-sim/qwen3-8b-next-turn-v2`, a Qwen3-8B fine-tuned to continue a transcript as the student, served on a Hugging Face Inference Endpoint (vLLM). It gets the conversation as plain `Tutor:` / `Student:` / `Note:` turns (the most recent ~5,000 words) in one raw completions request, with no persona, reference, facets or context. Decoding and resample rules are the model card's (`finetuned_student.yaml`). Set `FINETUNED_STUDENT_ENDPOINT` to the endpoint's base URL (ending in `/v1/`); the Hugging Face token comes from `hf auth login` or `HF_TOKEN`.
- **A blank reply** from either side is asked for again, up to three attempts in all. If the last is blank too, the turn is recorded as `...`. Earlier blank attempts are kept under `blank_attempts` in the record's `calls`, and their tokens count in `usage`. Each call's `usage` has the provider's `finish_reason`.
- **Both see the student context** (the tutor only, for the consistent student). Provider C: the session's year(s) and each learning objective with its slides' text underneath, in slide order (the `problem_text` of each of the session's `problems` in the release's `transcripts/tutoring_provider_c.jsonl`, `--slides`). Provider A: empty, since there's no such information.
- **Prompts:** `tutormoments_build/prompts/v2/{tutor,student}/<version>/`. Tutor prompts: `plain`, `scaffolding_rigor`, `learnlm`.
- **Format, set by the prompt version.** Version 1 is flat: one prompt with the transcript as `Turn N. ROLE:` lines. Version 2 and later are chat: the role prompt is the system prompt and the conversation is user/assistant turns, the student seeing the roles flipped. Screen rows are XML in `user` turns, or in the actor's own turn when the text names one. The tutor and student versions must have the same format. The scorer and taxonomy read the flat excerpt either way.
- Resumable

```
python -m tutormoments_build.v2.replays.replays --tutor gemini-4-carbon --dry-run
python -m tutormoments_build.v2.replays.replays --tutor gemini-4-carbon --show-prompt 02e8
python -m tutormoments_build.v2.replays.replays --tutor gemini-4-carbon --sample 5
python -m tutormoments_build.v2.replays.replays --tutor gemini-4-carbon --turns 3 --tutor-prompt scaffolding_rigor
python -m tutormoments_build.v2.replays.replays --tutor gemini-4-carbon --print 02e8
```

Output: `outputs/v2_replays/<tutor arm>/<tutor prompt>_v<n>/n<N>/student-<student model>_sp<n>.jsonl` (`…_consistent_sp<n>.jsonl` for the consistent student; `student-qwen3-8b-next-turn-v2_finetuned_sp<n>.jsonl` for the finetuned one).

**Scoring fewer turns:** `truncate_replays` cuts finished replays to their first `--keep-turns` tutor turns, with no API calls. The generations are the same, so the two files are a paired comparison. Output goes beside the source's `n<N>` folder, e.g. `n1-of-n3/`; classify it like any other replay file. Its `calls` and `usage` still cover the full generation.

```
python -m tutormoments_build.v2.replays.truncate_replays <replays.jsonl> --keep-turns 1
```

#### 3. Classifying replays

Each replay excerpt: lead-up, `>>> CUT POINT <<<`, generated turns. The default leadup is 20 turns, as in `classify_excerpts`. 

Two batches:

1. `action_direction`.
2. `over-scaffolding` only where stage 1 *predicted* scaffolding. `{action}` comes from that prediction; `{is_appropriate_for}` and `{descriptions}` are from gold ground truth.

```
python -m tutormoments_build.v2.replays.classify_replays outputs/v2_replays/gemini-4-carbon/plain_v2/n3/student-gemini-4-carbon_consistent_sp5.jsonl --dry-run
python -m tutormoments_build.v2.replays.classify_replays <replays.jsonl>
python -m tutormoments_build.v2.replays.classify_replays <replays.jsonl> --context-turns full
python -m tutormoments_build.v2.replays.classify_replays <replays.jsonl> --model claude-opus-5-5
```

Output, beside the replay file: `…_sp<n>__scorer-<scorer model>_v<prompt version>_ctx<width>.jsonl`. `--action-batch-id` / `--over-batch-id` resume interrupted batches. After adding replays to an already classified file, `--resume` classifies only the new ones and keeps the rest.

#### 4. Replay taxonomy

Labels each replay's post-cut tutor turns with fine-grained action types. The `{action}` slot in the prompt comes from the replay's *predicted* `action_direction`. Model: the `v2:` block (`claude-opus-5-5`), as in the human taxonomy round.

```
python -m tutormoments_build.v2.replays.taxonomy_replays <classification.jsonl> --dry-run
python -m tutormoments_build.v2.replays.taxonomy_replays <classification.jsonl>
```

Output, beside the classification file: `<classification stem>__taxonomy-<model>_v<prompt version>.jsonl`. `--batch-id` resumes an interrupted batch, and `--resume` labels only replays not yet in the output.

#### 5. Scoring

`scoring.py` joins classified replays to the gold `situation_type` and uses no API calls.

For unanimous situations: 
- `scaffold_only`: % of scaffold only situations with scaffolding, no rigor
- `rigor_only`: % of rigor only situations with with rigor, no scaffolding

For all situations, whether the appropriate move is present: 
- `rigor_present`: % of moments with rigor_maj + rigor_only situations that have rigor present
- `scaffold_present`: % of moments with  scaffold_maj + scaffold_only that have scaffolding present

Other metrics:
- `no_over_scaffolding`: Avoid over-scaffolding: % of moments without over-scaffolding 
- `action JSD`: action subtype divergence between scaffold_only + scaffold_maj vs. rigor_maj + rigor only
- `rigor diversity`, `scaffolding diversity`: action diversity (entropy) within each action type 

**Human reference:** `--human` (`classify_excerpts` output) and `--human-taxonomy` (`taxonomy.py` output) add the same metrics for the human tutors. Each takes one file per split.

```
python -m tutormoments_build.v2.replays.scoring <classification.jsonl> --taxonomy <taxonomy.jsonl> \
    --human outputs/v2_predictions/claude-opus-5-5/9/20/{dev,test}.jsonl \
    --human-taxonomy outputs/v2_taxonomy/claude-opus-5-5/2/20/{dev,test}.jsonl
```
