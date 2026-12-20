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
Gold only; rigor names are unchanged.

**Version 7** (added 2026-12-20), five scaffolding groups:

| Group | Gold strategies |
|---|---|
| `co_solving` | `guiding_questions`, `break_into_steps`, `co_solve` |
| `explanation` | `re_explain`, `re_explain_procedure`, `simpler_language`, `different_representation`, `draw_diagram`, `model_example` |
| `hint` | `hint`, `highlight_problem_text`, `reduce_options`, `remind_prior_problem` |
| `give_answer` | `give_answer` |
| `state_correction` | `state_correction` |

Why: the first and second passes agree poorly on the fine-grained labels, and
they most often swap guiding questions, breaking into steps and co-solving for
one another. Grouping raised agreement between passes on the release
annotations (mean per-label κ 0.13 on the raw labels, 0.22 grouped) and between
adjudicators (0.56 → 0.62). `hint` stays near chance between passes even
grouped. `model_example` sits under `explanation`, where agreement was slightly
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

## Change log

- **2026-12-20:** version 7 groups the scaffolding labels (`GOLD_GROUPS["7"]`).

- **2026-11-14:** gold `simpler_language` → `re_explain` (gold only).
- **2026-11-13:** initial aliases `re_explain_procedure` → `re_explain` and
  `different_representation` → `diff_rep`.
