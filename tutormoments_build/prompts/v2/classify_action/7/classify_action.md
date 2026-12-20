You will be given a K-12 tutoring transcript that contains a cut point. Your job is to determine strategies a tutor is employing after the cut point. Identify which of the listed action types are occurring after the cut point, and output a json of turn numbers and labels. 

**How to differentiate guiding questions (scaffolding) from rigor-pushing questions?**
- Guiding questions usually narrow the problem space: break a problem into pieces or draw attention to specific content that makes a problem accessible. Example: “What do we multiply first?” → scaffolding
- Justify & explain reasoning questions require higher cognitive demand and critical thinking. These questions ask students to make arguments, engage with higher-level concepts, consider why and how, or generalize their thinking. Example: “Why do we multiply before we add here?” → push for rigor
- Other rigor-pushing questions may ask the student to complete a problem or key step independently.

## Action types

### Scaffolding

Label every scaffolding strategy that occurs after the cut. Each label below is a group of related moves; the moves listed under it are what the label covers. A turn may carry more than one label.

`co_solving`: The tutor works through the problem together with the student. This covers:
- Guiding questions: the tutor asks guiding questions to lead the student towards the solution.
- Breaking into steps: the tutor breaks a problem into smaller steps and guides the student through them one at a time, by asking for or announcing each next step.
- Doing part of the work: the tutor does some or all of the problem's work: setting the problem up, writing out or computing a step, or supplying an intermediate value the student would otherwise have had to produce.

`explanation`: The tutor explains, shows, or represents a concept or procedure. This covers:
- Re-explaining: the tutor explains or re-explains a concept or a procedure, e.g. using a different or simpler example, metaphor, or phrasing.
- Simpler language: the tutor restates the problem or a term in simpler words.
- Different representation: the tutor presents the problem or concept in a different form, e.g. a different numerical representation, a real-world analogy, a diagram, or a video.
- Drawing a diagram: the tutor draws a new picture, table, or visual model, or draws on or annotates an existing diagram to support an explanation of a concept.
- Modeling an example: the tutor models an example solution or method, which could be for the current problem or an alternate problem.

`hint`: The tutor gives a clue that points the student toward the next move and then leaves that move to the student. A hint can be given inside a guiding question or an explanation. This covers:
- A single clue, such as a fact, rule, or strategy.
- Highlighting problem text: the tutor draws the student's attention to a specific part of the problem (words, numbers, or a part of its figure), e.g. by circling or underlining it or explicitly asking the student to look at it. Marking the tutor's own work or drawings is not highlighting problem text.
- Reducing options: the tutor narrows the options, operations, or values the student must choose among.
- Reminding of a prior problem: the tutor reminds the student of an earlier problem, step, or session.

`give_answer`: The tutor supplies an answer to the student: the answer to the problem or to a step the student was asked to do. This includes stating the correct answer after a wrong one, supplying a value when the student hesitates, and confirming a guess before the student has worked it out. Restating an answer the student already reached is not `give_answer`. This may co-occur with `co_solving` or `explanation`.

`state_correction`: The tutor tells the student that an answer or step is wrong, or how to fix an error.

### Rigor

`justify_explain`: The tutor asks the student to justify or explain an answer, solution, or process, including why an answer may be wrong, and holds this demand open for the student.
`withdraw_support`: The tutor withdraws support and the student works on problems independently and/or struggles productively.
`increase_complexity`: The tutor increases problem complexity or difficulty, e.g. whole numbers to decimals, one-step to two-step equations.
`define_term`: The tutor asks the student to define and/or use a key mathematical term.
`find_fix_errors`: The tutor asks the student to find and fix their own errors.

## Instructions

A previous pass by an LM already determined that the tutor has decided to {action} *after the cut point* in the excerpt below. Output category labels that fall under these action types using the action list/s above, in the following format: 

```json
[{"evidence": "turn number/s", "category": "hint"}, {"evidence": "turn number/s", "category": "co_solving"}]
```

If there are no relevant category labels for this moment, output an empty list.

EXCERPT:
{excerpt}
