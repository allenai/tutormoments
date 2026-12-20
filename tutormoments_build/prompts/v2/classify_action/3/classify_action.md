You will be given a K-12 tutoring transcript that contains a cut point. Your job is to determine strategies a tutor is employing after the cut point. Identify which of the listed action types are occurring after the cut point, and output a json of turn numbers and labels. 

**How to differentiate guiding questions (scaffolding) from rigor-pushing questions?**
- Guiding questions usually narrow the problem space: break a problem into pieces or draw attention to specific content that makes a problem accessible. Example: “What do we multiply first?” → scaffolding
- Justify & explain reasoning questions require higher cognitive demand and critical thinking. These questions ask students to make arguments, engage with higher-level concepts, consider why and how, or generalize their thinking. Example: “Why do we multiply before we add here?” → push for rigor
- Other rigor-pushing questions may ask the student to complete a problem or key step independently.

## Action types

### Scaffolding

Label every scaffolding strategy that occurs after the cut. A turn may carry more than one label.

`guiding_questions`: The tutor asks guiding questions to lead the student towards the solution.
`break_into_steps`: The tutor breaks a problem into smaller steps and guides the student through them one at a time, by asking for or announcing each next step. When the steps are posed as questions, also label `guiding_questions`. 
`re_explain`: The tutor explains or re-explains a concept or a procedure, e.g. using a different or simpler example, metaphor, or phrasing, or restating the problem or a term in simpler words.
`model_example`: The tutor demonstrates how to solve, working through the current problem or a separate example themselves while the student mostly watches. 
`co_solve`: The tutor does some of the problem's work while the student does the rest: setting the problem up, writing out a step, or computing an intermediate result the student would otherwise have had to produce. 
`draw_diagram`: The tutor draws a new picture or visual model (e.g. shapes, groups of dots, a number line, an area or bar model) to support an explanation of a concept. 
`diff_rep`: The tutor recasts the problem in a different kind of representation: a real-world context or analogy, a concrete object or tool, or a visual model in place of symbols. 
`reduce_options`: The tutor narrows the problem's choices, by eliminating some answer options for the student. 
`hint`: The tutor gives a single clue, such as a fact, rule, or strategy, that points the student toward the next move and then leaves that move to the student. A hint can be given inside a guiding question or an explanation.
`remind_prior_problem`: The tutor reminds the student of a similar prior problem.
`highlight_problem_text`: The tutor directs the student back to a specific part of the problem's given text (words or numbers in the problem statement), e.g. by circling, underlining, or reading it out, and leaves the student to use it. Circling, pointing, or marking diagrams, tables, or anyone's work, is not `highlight_problem_text`.
`give_answer`: The tutor supplies an answer to the student: the answer to the problem or to a step the student was asked to do. This includes stating the correct answer after a wrong one, supplying a value when the student hesitates, and confirming a guess before the student has worked it out. Restating an answer the student already reached is not `give_answer`.
`state_correction`: The tutor points out an error in the student's work and fixes the error for the student. Simply pointing out an error, e.g. a tutor responding "no", does not count for this category. 

### Rigor

`justify_explain`: The tutor asks the student to justify or explain an answer, solution, or process, including why an answer may be wrong, and holds this demand open for the student.
`withdraw_support`: The tutor withdraws support and the student works on problems independently and/or struggles productively.
`increase_complexity`: The tutor increases problem complexity or difficulty, e.g. whole numbers to decimals, one-step to two-step equations.
`define_term`: The tutor asks the student to define and/or use a key mathematical term.
`find_fix_errors`: The tutor asks the student to find and fix their own errors.

## Instructions

A previous pass by an LM already determined that the tutor has decided to {action} *after the cut point* in the excerpt below. Output category labels that fall under these action types using the fine-grained action list/s above, in the following format: 

```json
[{"evidence": "turn number/s", "category": "hint"}, {"evidence": "turn number/s", "category": "reduce_options"}]
```

If there are no relevant category labels for this moment, output an empty list.

EXCERPT:
{excerpt}
