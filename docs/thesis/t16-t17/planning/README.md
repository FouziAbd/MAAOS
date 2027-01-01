# T16 and T17: research planning documents

These documents plan the next research phases of MAAOS, in which an agent maintains a symbolic model of its environment
through experience. They ask when the agent should revise the model, when it should first collect more evidence, and when
it is worth consulting a language model. The work is planned in five parts: T16A (stopping, continued revision and the
protection of a correct structure), T16B (targeted expansion of the repair language), T16C (selective use of a language
model), T17A (learning and diagnosis from public observations) and T17B (competing explanations and informative tests).

## Status

- **Research planning documents.** They are no decision record (ADR), no registration and no experimental result. Their
  publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an
  experimental registration or an authorisation of implementation. Each phase needs its own accepted ADR and the project
  owner's decision.
- **Decided on 28 December 2026:** the "Core" of the plan is the planning baseline, as an order of priority. The
  registered door test is the first extension, only under the four conditions in section 7.3 of the plan. The other
  decisions are open and listed in section 14 of the plan.
- **The roadmap is unchanged.** `docs/thesis/DBN_LEARNING_ROADMAP.md` describes T16 and T17 in another way, and the five
  parts are not in it. Whether it is amended is open (O16 in the plan).

## The documents, in reading order

| | Document | Content | Serves |
|---|---|---|---|
| 1 | `T16-T17-RESEARCH-PLAN.md` | The plan: questions, scope, designs, calendar, open decisions, risks. Read sections 0 to 2 first, then the section of the part in question; 9 and 14 before any ADR | all parts |
| 2 | `T16-T17-PAPER-1-PROTECTION-PROOFS.md` | Statements and proofs on the protection of a correct structure that was reached by learning, with their limits | T16A; plan, section 4 |
| 3 | `T16-T17-PAPER-2-DOOR-ANALYSIS.md` | The door problem: model, identification, an exact test, sample sizes, conditions of release | T17A, T17B; plan, section 7 |
| 4 | `T16-T17-PAPER-3-TEST-SELECTION.md` | The choice of informative tests. It uses the model of paper 2, section 1 | T17B; plan, section 8 |
| 5 | `T16-T17-PAPER-4-PUBLIC-TRIGGERS.md` | When a trigger for calling the language model is public, and what a replay can show | T16C; plan, section 6 |
| 6 | `T16-T17-PAPER-5-CALCULATIONS.md` | The two scripts and their full outputs behind the numbers marked [X]. A reference | all papers |

For T16A: the plan, sections 0 to 4, and paper 1. T16B has no paper of its own; it is section 5 of the plan.

## Relationship to the accepted results of T15

The plan was written before the final run of T15 and builds on its development and validation evidence. T15 was accepted
on 31 December 2026. Two kinds of evidence are therefore kept apart:

- **Development and validation evidence** of T13 to T15 is what the plan argues from (section 1.3 and wherever "the 25
  unrecovered cases" or "the 23 stuck units" are named). An example is the recovery of 125 of 150 units.
- **The final, accepted results** are in section 1.5 of the plan, which was added for this edition. They are copied from
  the records that govern: `docs/thesis/THESIS_IMPLEMENTATION.md` (sections "T15, S9e" and the acceptance of
  2026-12-31) and `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md` (A.23).

No design, size or priority was changed after the final results, and nothing here changes a result, gate or verdict of
T15.

## Sources, disclosure and verification

**Research Guide.** The research questions, the door experiment and the analysis of stored T14 runs come from a Research
Guide, unpublished research guidance given to this project by others. It is credited with the tag [G] and described in
the words of this plan. It is not reproduced.

**AI disclosure.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented.

**What the reviews cover.** The documents had an "independent review" and a "follow-up check". "Independent" means only
that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human,
external or complete check. Most of the numbers were recomputed, not all: paper 5, section 3, says which. The last
corrections were not reviewed again. What was found, corrected or disputed is in section 13 of the plan and in the
appendices of papers 1 to 4 and section 6 of paper 5.

**Project record.** Line numbers refer to commit `9b56758` of this repository.

**This edition.** The documents were edited for publication on 1 January 2027, with the help of an AI system, from working
versions of 28 December 2026. The science, the calculations and the open questions are those of the working versions.
