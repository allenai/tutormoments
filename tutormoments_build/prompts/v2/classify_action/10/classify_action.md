You will be given a K-12 tutoring transcript that contains a cut point. Your job is to determine strategies a tutor is employing after the cut point. Identify which of the listed action types are occurring after the cut point, and output a json of turn numbers and labels. 

**How to differentiate guiding questions (scaffolding) from rigor-pushing questions?**
- Guiding questions usually narrow the problem space: break a problem into pieces or draw attention to specific content that makes a problem accessible. Example: “What do we multiply first?” → scaffolding
- Justify & explain reasoning questions require higher cognitive demand and critical thinking. These questions ask students to make arguments, engage with higher-level concepts, consider why and how, or generalize their thinking. Example: “Why do we multiply before we add here?” → push for rigor
- Other rigor-pushing questions may ask the student to complete a problem or key step independently.

## Action types

### Scaffolding

Label the tutor's main scaffolding strategies after the cut. Most moments have one or two. Each label below groups together related moves. Do not give a brief move its own label when it is part of a larger strategy.

`guided_solving`:
- the tutor asks guiding questions to lead the student towards the solution.
- the tutor breaks a problem into smaller steps and guides the student through them one at a time, by asking for or announcing each next step.
- the tutor co-solves with the student by setting the problem up, writing out or computing a step, or supplying an intermediate value for the student.
- the tutor gives a hint, such as a fact, rule, or strategy, and leaves the next move to the student.
- the tutor draws the student's attention to a specific part of the problem (words, numbers, or a part of its figure), e.g. by circling or underlining it or explicitly asking the student to look at it.
- the tutor narrows the options, operations, or values the student must choose among.
- the tutor reminds the student of an earlier problem, step, or session.

`explaining_and_modeling`:
- the tutor explains or re-explains a concept or a procedure, e.g. using a different or simpler example, metaphor, or phrasing.
- the tutor restates the problem or a term in simpler words.
- the tutor presents the problem or concept in a different form, e.g. a different numerical representation, a real-world analogy, a diagram, or a video.
- the tutor draws a new picture, table, or visual model, or draws on or annotates an existing diagram to support an explanation of a concept.
- the tutor models an example solution or method, which could be for the current problem or an alternate problem.

Restating the task or goal in a sentence while guiding the student is `guided_solving`, not `explaining_and_modeling`.

`answer_or_correction`:
- the tutor gives the student the answer to the problem.
- the tutor says explicitly what is wrong with the student's answer or step, or how to fix it.

These are not `answer_or_correction`:
- steps the tutor supplies during `guided_solving`.
- a brief "no" or "are you sure?".
- restating or confirming the student's answer.

### Rigor

`justify_explain`: The tutor asks the student to justify or explain an answer, solution, or process, including why an answer may be wrong, and holds this demand open for the student.

`withdraw_support`: The tutor withdraws support and the student works on problems independently and/or struggles productively. If the student is working alone on a harder problem, label the tutor's strategy as `increase_complexity` instead. 

`increase_complexity`: The tutor increases problem complexity or difficulty, e.g. whole numbers to decimals, one-step to two-step equations, a new kind of problem that builds on the last one. This counts even when the tutor doesn't announce the step up, and when the harder problem was just set before the cut and the student works on it after the cut.

`define_term`: The tutor asks the student to define and/or use a key mathematical term.

`find_fix_errors`: The tutor asks the student to find and fix their own errors.

## Instructions

A previous pass by an LM already determined that the tutor has decided to {action} *after the cut point* in the excerpt below. Output category labels that fall under these action types using the action list/s above, in the following format: 

```json
[{"evidence": "turn number/s", "category": "answer_or_correction"}, {"evidence": "turn number/s", "category": "guided_solving"}]
```

If there are no relevant category labels for this moment, output an empty list.

EXCERPT:
{excerpt}
