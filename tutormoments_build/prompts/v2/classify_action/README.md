# classify_action: prediction → gold mapping

`tutormoments_build/v2/scorer/evaluate_taxonomy.py` scores this prompt's labels against
the adjudicators' strategy lists. The gold vocabulary and the prompt's vocabulary
are not identical, so the evaluator maps one onto the other. This file records
every change to that mapping and why, so a score can be read against the mapping
it was computed under.

Keep it in sync with `GOLD_ALIASES` and the comparison rules in
`evaluate_taxonomy.py`.

## Current mapping

### Label aliases (`GOLD_ALIASES`)

Applied to **gold only**. Predicted labels are compared as the model emits them.

| Gold label | Scored as | Added | Why |
|---|---|---|---|
| `re_explain_procedure` | `re_explain` | 2026-11-13 | The annotation form splits re-explaining a concept from re-explaining a procedure; the prompt has one `re_explain`. |
| `different_representation` | `diff_rep` | 2026-11-13 | Naming only: same category, shorter name in the prompt. |
| `simpler_language` | `re_explain` | 2026-11-14 | Annotators file "simpler alternative" moves under `re_explain` (e.g. `48a5b4a6`: both adjudicators wrote "uses a simpler comparison" and labelled it `re_explain`). Gold only, so a predicted `simpler_language` never matches and always counts as a false positive. |

### Grouped versions (`GOLD_GROUPS`)

A version whose scaffolding labels are groups of the annotators' strategies has
its own gold map, used instead of `GOLD_ALIASES` for that version's predictions
(and for the first/second pass comparison while it is the newest version).
Gold only. Rigor names are unchanged, except from version 11 on (below).

**Version 7** (added 2026-12-20), five scaffolding groups:

| Group | Gold strategies |
|---|---|
| `guided_solving` | `guiding_questions`, `break_into_steps`, `co_solve` |
| `explaining_and_modeling` | `re_explain`, `re_explain_procedure`, `simpler_language`, `different_representation`, `draw_diagram`, `model_example` |
| `cue` | `hint`, `highlight_problem_text`, `reduce_options`, `remind_prior_problem` |
| `give_answer` | `give_answer` |
| `state_correction` | `state_correction` |

Why: the first and second passes agree poorly on the fine-grained labels, and
they most often swap guiding questions, breaking into steps and co-solving for
one another. Grouping raised agreement between passes on the release
annotations (mean per-label κ 0.13 on the raw labels, 0.22 grouped) and between
adjudicators (0.56 → 0.62). `cue` stays near chance between passes even
grouped. `model_example` sits under `explaining_and_modeling`, where agreement was slightly
better than leaving it on its own.

### Comparison rules

- **Gold is the union of the adjudicators' labels.** First pass (selector) and
  second pass (reannotator) strategies are not used as gold.
- **A family is compared only where the gold label marks it present.**
  Scaffolding strategies count when `scaffolding_present`, rigor strategies when
  `rigor_present`. These are the same families the prompt's `{action}` slot is
  filled from.
- **Predicted labels the prompt doesn't list are set aside** (`unknown_labels`),
  not counted as false positives.
- **Free-text "other" strategies are not compared.** They have no category.

**Version 8** (added 2026-12-20) uses version 7's groups unchanged
(`GOLD_GROUPS["8"]`). Only the label definitions changed, to cut scaffolding
false positives: label the main strategies, not every passing move.

**Version 9** (added 2026-12-20), three scaffolding groups (`GOLD_GROUPS["9"]`):

| Group | Gold strategies |
|---|---|
| `guided_solving` | `guiding_questions`, `break_into_steps`, `co_solve`, `hint`, `highlight_problem_text`, `reduce_options`, `remind_prior_problem` |
| `explaining_and_modeling` | `re_explain`, `re_explain_procedure`, `simpler_language`, `different_representation`, `draw_diagram`, `model_example` |
| `telling` | `give_answer`, `state_correction` |

Why: version 7's `cue` had the lowest agreement (first vs second pass F1 0.22
on dev; the model 0.32), and most of its disagreements were swaps with
`guided_solving`. `give_answer` and `state_correction` were each weak alone
(pass F1 0.32 and 0.44); together they are the tutor telling the student
something they were meant to work out. Re-scoring version 8's dev
predictions under this map: scaffolding micro-F1 0.66 → 0.76 (passes 0.62 → 0.71).

**Version 10** (added 2026-12-20) uses version 9's groups with `telling`
renamed `answer_or_correction` (`GOLD_GROUPS["10"]`): gold `give_answer` and
`state_correction` map to `answer_or_correction`. The definitions of
`answer_or_correction` and `increase_complexity` also changed.

**Version 11** (added 2026-12-20) uses version 10's groups and drops the rigor
label `define_term`: asking the student to define or use a key term is now a
case of `justify_explain` (`GOLD_GROUPS["11"]`), so gold `define_term` maps to
`justify_explain`. This is the first group map that changes a rigor name.

## Change log

- **2026-12-20:** version 11 folds rigor `define_term` into `justify_explain`.

- **2026-12-20:** version 10 renames `telling` to `answer_or_correction`.

- **2026-12-20:** version 9 folds `cue` into `guided_solving` and merges
  `give_answer` and `state_correction` into `telling`.

- **2026-12-20:** version 8 reuses version 7's groups.
- **2026-12-20:** version 7 groups the scaffolding labels (`GOLD_GROUPS["7"]`).

- **2026-11-14:** gold `simpler_language` → `re_explain` (gold only).
- **2026-11-13:** initial aliases `re_explain_procedure` → `re_explain` and
  `different_representation` → `diff_rep`.
