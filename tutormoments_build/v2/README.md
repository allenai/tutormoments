### Putting together teacher-annotated human-human data

Data is first pulled from AWS. From the `tutormoments` root:  

```
cd data/v2_annotations/source
aws s3 cp s3://<bucket>/v2_annotations/source/tutoring_provider_a_annotations.jsonl ./
aws s3 cp s3://<bucket>/v2_annotations/source/tutoring_provider_c_annotations.jsonl ./
aws s3 cp s3://<bucket>/source/tutoring_provider_a.jsonl ./
aws s3 cp s3://<bucket>/source/tutoring_provider_c.jsonl ./
```

Two files that are not in the repo also go in `data/v2_annotations/`, both keyed on `annotator_id`: `annotator_labels.json` (id → de-identified label) and `excluded_annotators.json` (a list of project staff ids to drop).

Ground truth files are also on s3: 

```
cd data/ground_truth
aws s3 cp s3://<bucket>/synthetic/ground_truth_v2/*.jsonl ./ 
```

Excerpts exist because they format what's shown to LMs (the tutor and action classifiers): the entire transcript up to the moment to the moment's end. Once created, these are saved in `data/excerpts/`. 

```
python -m tutormoments_build.v2.excerpts
```

### Running and evaluating the scorer on human-human data

Example with one model: 

```
python -m tutormoments_build.v2.classify_excerpts --model gemini-4-argon
python -m tutormoments_build.v2.evaluate_scorer --model gemini-4-argon
```

Here, `evaluate_scorer` refers to evaluating the LM action classifier, not evaluating the LM tutor. 

### Replays

A replay starts from a ground-truth moment's cut point. An LM tutor (a `benchmark_models` arm) continues the conversation, a simulated student replies between tutor turns, and the result is classified with the same v2 scorer prompts as the human-human excerpts. Both ground-truth splits are replayed. Models for the student, scorer and persona roles are in the `v2_replay` block of `src/tutormoments/default_config.yaml`.

**1. Student personas.** These are generated once per moment from the pre-cut dialogue and frozen in `data/ground_truth/v2_student_traits.jsonl`. They're only needed when the student speaks (`--turns` above 1). The run is resumable: moments already in the file are skipped.

```
python -m tutormoments_build.v2.traits --dry-run
python -m tutormoments_build.v2.traits --sample 20
python -m tutormoments_build.v2.traits
```

**2. Replays.** `--turns N` is the number of generated tutor turns; the replay always starts and ends on a tutor turn. The tutor sees the whole transcript up to and including the cut row, but not the cut marker. The student also sees the real post-cut turns through the moment's end, as a reference to imitate. Both see the student context: for provider C, the session's year(s) and each learning objective with its slides' text underneath, in slide order (slide text from `data/v2_annotations/source/tutoring_provider_c_lesson_slides.jsonl`, `--slides`). Provider A has no such information, so its context is empty. Prompts are in `tutormoments_build/prompts/v2/{tutor,student}/<version>/`. The run is resumable, and `--overwrite` regenerates.

```
python -m tutormoments_build.v2.replays --tutor gemini-4-argon --dry-run
python -m tutormoments_build.v2.replays --tutor gemini-4-argon --show-prompt 02e8
python -m tutormoments_build.v2.replays --tutor gemini-4-argon --sample 5
python -m tutormoments_build.v2.replays --tutor gemini-4-argon --turns 3 --tutor-prompt scaffolding_rigor
python -m tutormoments_build.v2.replays --tutor gemini-4-argon --print 02e8
```

Output: `outputs/v2_replays/<tutor arm>/<tutor prompt>_v<n>/n<N>/student-<student model>_sp<n>.jsonl`.

**3. Classifying replays.** Each replay record holds excerpts shaped like the human ones: the lead-up, `>>> CUT POINT <<<`, then the generated turns. The lead-up at each width (`full`, `20`, `5`) is identical to the human excerpt's, and the default is 20 turns, as in `classify_excerpts`. Classification runs as two batches:

1. `action_direction` on every replay.
2. `over-scaffolding` only where stage 1 *predicted* scaffolding. `{action}` comes from that prediction; `{is_appropriate_for}` and `{descriptions}` are gold, since they describe the moment at the cut.

Replays that aren't sent to stage 2 record why ("not routed: predicted no scaffolding", "not routed: action_direction unparseable" or "not routed: action_direction request failed"), so they're never counted as a "no".

A request that fails (an API error or no result) is resubmitted in a new batch of just the failures, up to 3 times. Usage is summed over every attempt, and each record stores its `attempts`. A response that arrives but doesn't parse is not resubmitted, since that would re-roll the model's answer.

```
python -m tutormoments_build.v2.classify_replays outputs/v2_replays/gemini-4-argon/plain_v1/n1/student-gemini-4-argon_sp1.jsonl --dry-run
python -m tutormoments_build.v2.classify_replays <replays.jsonl>
python -m tutormoments_build.v2.classify_replays <replays.jsonl> --context-turns full
python -m tutormoments_build.v2.classify_replays <replays.jsonl> --model claude-opus-5-5
```

Output sits beside the replay file: `…_sp<n>__scorer-<scorer model>_v<prompt version>_ctx<width>.jsonl`. If a run is interrupted, `--action-batch-id` / `--over-batch-id` resume its batches.

Every record stores the settings it was made with: tutor arm and prompt version, N, student model and prompt version, scorer model, prompt version and width. Every call records its token usage.

> **TODO:** sections 4 and 5 below were drafted by Claude. Refine the wording before sharing.

**4. Replay taxonomy.** This classifies each replay's post-cut tutor turns into fine-grained action types, with the same `prompts/v2/classify_action/` prompt, parsing and batching as the human round (`taxonomy.py`). It reads a `classify_replays` file. `{action}`, and whether a replay is asked at all, come from the replay's own *predicted* `action_direction`, not the gold labels. A replay predicted to do neither is not asked (`predicted_neither`), and neither are replays whose stage 1 failed or didn't parse, or that have nothing after the cut. The model defaults to the `v2:` block (`claude-opus-5-5`), like the human taxonomy round. Failed requests are retried up to 3 times.

```
python -m tutormoments_build.v2.taxonomy_replays <classification.jsonl> --dry-run
python -m tutormoments_build.v2.taxonomy_replays <classification.jsonl>
```

Output sits beside the classification file: `<classification stem>__taxonomy-<model>_v<prompt version>.jsonl`.

**5. Scoring.** `scoring.py` joins classified replays to the gold `situation_type` and reports, as a % of moments:

- Decisions (from `classify_replays`): `scaffold_only`, `rigor_only`, `rigor_present`, `scaffolding_present`, `no_over_scaffolding`. A moment whose needed prediction is missing (failed, unparseable, nothing after the cut) is excluded and counted, never scored as a hit or a miss.
- Action divergence (`--taxonomy`): the Jensen-Shannon divergence (base 2, 0 to 1) between the action-type distributions of scaffolding moments (`scaffold_only` + `scaffold_maj`) and rigor moments (`rigor_maj` + `rigor_only`). Each moment weighs the same, and its distinct types share it equally. Moments with no listed type count toward a `none` bucket.
- Action diversity (`--taxonomy`): the Shannon entropy (bits) of the called-for family's types across moments: scaffolding types in scaffolding moments, rigor types in rigor moments.

`--human` (a `classify_excerpts` file) and `--human-taxonomy` (a `taxonomy.py` file) add the same metrics for the human tutors as a reference. Each takes one file per split, joined into one reference. All files of a kind are then scored on the same moments: those in every file, minus the ones the human round skipped for having nothing after the cut. The scorer settings (model, thinking, prompt version, width) must match the reference's, or the run stops (`--allow-settings-mismatch` overrides this). Two differences remain. The human over-scaffolding pass is gated on gold scaffolding, so human moments predicted to scaffold where gold says they don't are excluded from `no_over_scaffolding`. And the human taxonomy is gated on gold labels, while the replay taxonomy is gated on predicted ones.

```
python -m tutormoments_build.v2.scoring <classification.jsonl> --taxonomy <taxonomy.jsonl> \
    --human outputs/v2_predictions/gemini-4-argon/9/20/{iteration,test}.jsonl \
    --human-taxonomy outputs/v2_taxonomy/claude-opus-5-5/2/20/iteration.jsonl
```

Every result is reported for all providers combined, then for each provider (`source` in the ground truth). `--json FILE` also writes the results as JSON, with the per-provider results under `by_provider`.
