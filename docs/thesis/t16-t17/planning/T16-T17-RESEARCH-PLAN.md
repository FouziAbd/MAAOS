# T16–T17 consolidated research plan: stopping, revising, testing and asking

**Plan of 28 December 2026 · Public edition of 1 January 2027 · Thesis submission 28 February 2027**

**Status.** This is a research planning document. Its publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an experimental registration or an authorisation of implementation. On 28 December 2026 the project owner selected the Core (section 2) as the planning baseline, named the registered door test the first conditional extension, and authorised seven days of work on paper [O]. Nothing else here is approved, and nothing is implemented or run. No decision record (ADR) is drafted here. Phase T15, on which this plan builds, was completed and accepted by the project owner on 31 December 2026, after the plan was written. That acceptance does not start T16 or T17: each needs its own accepted ADR and the owner's decision to begin.

**About this edition.** The plan was prepared as a working document in four versions. This edition is version 4, edited for publication: unpublished sources are described and not quoted, the history of the text is shortened, and statements about the status of the project are brought up to date. Section 1.5, with the accepted final results of T15, is new. The editing was done with the help of an AI system. The questions, designs, calculations, priorities and limits are those of version 4; none was changed in the light of T15's final results.

**Companion papers.** The work on paper is reported in five papers.

| File | Content |
|---|---|
| `T16-T17-PAPER-1-PROTECTION-PROOFS.md` (paper 1) | Statements and full proofs for section 4; the analysis of the ways out of a model |
| `T16-T17-PAPER-2-DOOR-ANALYSIS.md` (paper 2) | The door model, identification, the exact test with its proof, sizing alternatives, release conditions |
| `T16-T17-PAPER-3-TEST-SELECTION.md` (paper 3) | Informative, random and adaptive choice of tests; decision value |
| `T16-T17-PAPER-4-PUBLIC-TRIGGERS.md` (paper 4) | Definitions of a public trigger, the audit, what a replay can certify |
| `T16-T17-PAPER-5-CALCULATIONS.md` (paper 5) | The two scripts and their complete outputs behind the numbers tagged [X] |

**What this document is.** One plan for five parts, T16A, T16B, T16C, T17A and T17B. They are proposals of this plan. The roadmap of the repository (`docs/thesis/DBN_LEARNING_ROADMAP.md`) describes T16 and T17 in another way and has not been amended (O16).

**Working documents behind the plan.** The plan merges a discussion in several steps. Its documents are not published. They are named here so that the source of a correction or of a disagreement can be stated.

| Name used here | What it is |
|---|---|
| First draft | Literature review, and the larger designs that are now deferred |
| Revised draft | The plan built on the Research Guide; corrected below |
| First review | A critical review of the two drafts, with an alternative strategy |
| Reply | The answer to the first review: verification of its points, and counter-points |
| Second review | The second reading, with a revised strategy |
| Baseline note | Conditions under which version 1 of this plan could serve as the baseline |
| Independent review | The review of version 2 of this plan and of the first versions of the five papers |
| Follow-up check | The check of how the corrections of the independent review were applied |

Where this plan differs from one of them, this plan states the corrected position. The formal choice of the governing document is an open decision (O16).

**What was verified, and by whom.** The reviews were made separately from the drafting of the plan. The second review's numbers were recomputed for this plan as exact finite sums: the door test's power table to six decimals, its count of 6,015 rejection cells, and its paired-power table. All reproduce. The numbers tagged [X] that were new in version 2 come from the first script in paper 5, run twice with identical output. The independent review recomputed most of them by its own calculations, and those agree; paper 5, section 3, lists which comparisons were made. Numbers tagged [X: R…] come from a second script in the same paper, also run twice with identical output. It checks selected figures of the independent review; a second script from the same side is not an independent recomputation. The follow-up check has since confirmed the three items that had one implementation. The scripts use the standard library only and touch no project file. Effort figures are estimates [A] and come from no script; the weekday counts are computed in part H of the first script.

**AI disclosure and limits of that verification.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented. The reviews are also no certification under the project's integrity rules, and whether a human reader must check the proofs is an open decision (O2). In the name "independent review", the word "independent" means only that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human, external or complete check. The final corrections of version 4 and of the papers were not read again after they were applied.

**Evidence tags.**

| Tag | Meaning |
|---|---|
| [S] | The project record in this repository. File names are shortened: T12, T13, T14 and T15 are the decision records `docs/decisions/T12_…` to `T15_…`; IMPL is `docs/thesis/THESIS_IMPLEMENTATION.md`; ROADMAP is `docs/thesis/DBN_LEARNING_ROADMAP.md`. **Line numbers refer to commit `9b56758` of this repository**, not to the current files |
| [G] | The Research Guide: unpublished research guidance given to this project, of 27 December 2026. It is not the work of this plan's authors. The research questions, the door experiment with its two hypotheses, and the analysis of the stored T14 runs in 1.3 originate there and are credited to it. It is described here and not quoted |
| [O] | Decided or supplied by the project owner |
| [X] | A calculation or derivation, reproduced for this plan unless marked |
| [A] | An assumption |
| [U] | Not verified |

RI 1 to RI 9 are the nine sections of the project's research-integrity rules (`.claude/rules/research-integrity.md` in this repository). Decisions that remain open carry a label: O1 to O20 for the project owner, SQ1 to SQ10 for supervision (section 14).

**Terms used throughout.**

| Term | Meaning |
|---|---|
| S0 | The historical learner: T13's order with a threshold factor (19, 100, 1,000 or 10,000) |
| S1, S1h, H1 | T15's evidence rule; the same with half the sweep weight; the same with language-model entries in the other half |
| P, START, T | Refit probabilities only; the unchanged start model; the true model as reference |
| FIRST, SAME, FRESH | Stop after the first accepted change; continue on all data; continue on data collected after the latest adoption |
| Wedge | The harder of the project's two door domains, `domains/cooperative_grid_wedge_po/` (ADR T7): a cooperative opening attempted on a jammed door wedges it |
| Strata E, B and O of T15 | Starting models with injected defects, grouped by what the repair language can do. E: an exact repair can be written. B: no exact repair is assured, but a few forced repairs can leave no record contradicted. O: outside the language |
| Block O, block E | A comparison run under the historical order; one run under T15's rule |
| F1, F2, T, W | T15's repair categories: forced relaxation, other forced repair, tested structural change, withdrawal of a relaxation |
| SPP, PSP | The two door scripts: shake, pull, pull; pull, shake, pull |
| Core, Extension, Conditional study, Deferred | The four scope tiers of section 2 |
| Stages A to D | A: a cheap check on development or stored data, feasibility only. B: validation, to measure cost, variance and eligibility. C: a registered test on fresh final seeds. D: a closed-loop run |

---

## 0. The plan in one page

**The question** [G]. An agent acts with a symbolic model that may be wrong. At which point should it change the model, when should it first gather more evidence, and when is it worth consulting a language model? The subject is the upkeep of a model that exists, not the construction of one.

**The planning baseline is the Core** (project owner, 28 December 2026 [O]; the reviews had recommended it as well). It is a discussion package, built mostly on evidence that already exists. The Core is a priority order: what is committed is the Core at the scope the actual calendar allows (section 11).

1. T15's registered comparison, reported with its gate status, strict baselines, both planning strata, measured costs and gaps.
2. T16A diagnosis: the three rows of the T14 table reconstructed, one trace of a correct repair that was lost, one of a wrong repair that was kept, the 25 unrecovered T15 cases classified, recovery and relapse by threshold factor, and a conditional protection argument with its limits.
3. T17A and T17B: the door problem analysed on paper, an exact test designed, the public reset contract established, and a small pilot if authorised.
4. T16C: a table of what each controller sees, and a trigger defined from public information only.
5. T16B: the wildcard question and its two endpoints defined.

**What the Core can and cannot support** (second review; adopted). It can establish a diagnosis on existing evidence, a mathematical guarantee under explicit assumptions, and the feasibility of a public-observation experiment. It cannot support a general claim that fresh evidence improves return, that a language model should be called selectively, or that the five subphases are complete.

**Effort.** The work on paper, budgeted at seven researcher-days, is delivered as papers 1 to 5. Seven days was a budget, not a timed record. The Core after T15's acceptance was first estimated at 13.5 days. With the integrity rules applied to every newly reported result (section 9) the estimate is 14.5 to 15.5 [A, section 10.1]. The independent review finds this a reasonable range for a sensitivity analysis and notes that its inputs are unmeasured; the added 1 to 2 days have no measured basis. With a freeze on 31 January (O3), a start on Monday 11 January gives 15 weekdays and a start on Tuesday 12 January gives 14. Against that range, 15 weekdays leave between −0.5 and +0.5 days and 14 leave a shortfall of 0.5 to 1.5 days. So the full Core is borderline from 11 January, and from 12 January it does not fit unless an item yields or a measured forecast improves. From 18 January there are 10 weekdays and the ten-day fallback of section 11 applies. Neither fallback has been repriced under the corrected integrity scope. Under the recorded freeze of 17 to 23 January, a start on 11 January gives 5 to 10 weekdays.

**No new confirmatory experiment is inside the Core.** The cheapest one is a registered exact test on the door problem. The project owner has named it the first *conditional* extension [O]. It is released only when the four conditions of section 7.3 hold; none of them is met by the paper work. Its cost has not been measured: the 1.5 days of the first estimate were obtained by subtraction. A prospective stopping comparison needs at least seven more days and does not fit before the freeze on one stream.

**2R is withdrawn.** 2R was the recommended scope of the revised draft: two subphases confirmed by experiment. It needed 33 days after acceptance with review, against 15 on one stream.

**Two questions of scope come first** (section 14.2): whether a results freeze on 31 January is acceptable (SQ2), and what the work must contain (SQ1):

> Do the T15 comparison, two diagnostic traces, a conditional protection argument and a public door pilot meet the immediate objective, with a powered stopping comparison conditional on capacity? Or is a new powered comparison essential for submission? If it is essential, which other work should yield?

**Level each subphase reaches.** "Analysis" means a completed study of existing evidence or mathematics. "Feasibility" means a pilot or a design shown to be runnable. "Confirmatory" means a registered experiment on fresh data.

| Subphase | Core | With Extensions | Conditional study | Deferred |
|---|---|---|---|---|
| T16A, stopping, revision, protection | Analysis and theory | The same, with the coordinated-edit search | One confirmatory comparison | Block E, reversal on new cases, changing environment, closed loop |
| T16B, repair-language expansion | Definition | Eligibility census | — | The wildcard experiment; new outcomes and state variables; migration |
| T16C, selective invocation | Design: public trigger, access table | Feasibility: first-decision replay | — | Policy comparison and prompt study, both live |
| T17A, learning from public observations | Analysis and pilot feasibility | One confirmatory test, if the four release conditions of 7.3 hold | — | General observation-only fit |
| T17B, competing explanations | Analysis | Two separately specified assessments of the two tabulated models, reported as a retained set with a stated error criterion (secondary; 8.1) | — | Test-selection run; tests suggested by the language model; separability map |

---

## 1. Basis

### 1.1 The Research Guide's order of work [G]

The Research Guide sets priorities and leaves the designs open. Three things come first: the completed comparison of T15 with two traces of repairs, a pilot of the door experiment, and the selective use of a language model (P1). Work on timing, retention and decision value (P2) and on the value of computation (P3) follows only on the evidence of P1. A second domain depends on the outcome of the central comparison. Section 12 lists every subject with its place and tier in this plan, and what is out of scope.

### 1.2 Constraints that stand

| Constraint | Source |
|---|---|
| No T16 or T17 implementation before T15 is accepted; both are named "not authorised" | [S] T15 Part D; A.17, A.18. The first condition was met on 31 December 2026; T16 and T17 remain without authorisation |
| "One phase at a time; an ADR before code; acceptance criteria fixed before a run"; the owner merges | [S] ROADMAP 335–336 |
| The recorded results freeze is 17 to 23 January 2027 | [S] ROADMAP 300 |
| Inspected T13, T14 and T15 evidence is development evidence. It is never reported as a fresh test | [O]; RI 1 |
| No learner is rerun to fill a gap in T15's outputs | [O]; second review |
| Every newly reported result, whether registered, descriptive or from a pilot, is regenerated twice, byte for byte, and its numbers are recomputed once independently. A relaxation needs an owner decision that names the rule | RI 6; the rules' preamble |
| Three Python workers and one Julia solver; 8 GiB in aggregate; 4 GiB for Julia | [O] |
| No live request, paid service or extra hardware is assumed | [O] |
| Sample sizes are not reduced to meet the date | [O] |

### 1.3 What the record showed when the plan was written

Apart from the gate verdicts of T13 and T14, which are final for those phases, this subsection is development or validation evidence, known on 28 December 2026. None of it is a final result of T15; those are in 1.5.

**T14: when a second change helps and when it harms** [G]. An exploratory analysis of stored T14 runs on the Wedge door domain with 20 episodes of evidence, 200 cases for each source of proposals. Entries count the models that are equivalent to the true one.

| Proposals from | After the first accepted change, if any | At the end of the run | Were equivalent, then not | Became equivalent later |
|---|---|---|---|---|
| Statistical search | 187 | 118 | 69 | 0 |
| Language model | 112 | 163 | 0 | 51 |
| Both pooled | 187 | 118 | 69 | 0 |

In all three the selection was statistical. The cases come from ten single deletions that share 20 evidence streams, so they are far from independent, and the limits on the number of changes differ between the methods.

**T15 validation, by rule** [S, IMPL 8812–8819, 8832–8834].

| | S1 | S0 at 19 | S0 at 100 | S0 at 1,000 | S0 at 10,000 |
|---|---|---|---|---|---|
| Units on a correct Wedge model in which it was changed, of 25 | 0 | 11 | 0 | 0 | 0 |
| Units on a correct generated model in which it was changed, of 200, open loop | 0 | 38 | 8 | 0 | 0 |
| Stratum E recovered at the horizon, of 150 | 125 | 88 | 141 | 144 | 144 |
| Mean episodes to recovery | 176 | 117 | 83 | 108 | 132 |
| Mean return, relevant starts | 1.329 | 1.329 | 1.329 | 1.329 | 1.329 |

At factor 19 the historical rule "recovers at some look in 131 units and loses it again in 46 of them", while S1 "recovers in 125 and loses none". So 43 units ended unrecovered after a recovery, and three relapsed and came back [X, second review]. At the two strictest factors at most six units can have ended unrecovered after a recovery. The record does not say how many relapsed and returned.

**The 23 stuck units** [S, IMPL 9039–9062]. A forced relaxation put the right label beside a wrong one. A later split left in the relaxed case only the states where the new label is right. There the new label occurred 124 to 203 times and the old one never. In 22 of the 23 "a single admissible change at the horizon would end in the meaning of the true model", and the rule does not take it because "the parameter at 1 already explains every record". Unit 143 needs more than one step. Units 86 and 178 fail for a different reason, a tie of two forced repairs.

**The value of that structure for decisions** [S, IMPL 9080–9081]. "The return hardly shows it": 1.3629 under S1 and 1.3634 under S0 at 1,000 in those 23 units.

**Where return improved** [S, IMPL 9101–9106]. In 11 of the 22 relevant starts the planner under P stops without an allowed action; 64 percent of the mean gain comes from those.

**Wildcard effects** [S, IMPL 6156–6159]. Over eight runs the hybrid wrote the removed element back in eight and the statistical search in none; seven against four were family-equivalent.

**Gate status at the time of writing** [S]. Gate G-L of T13 is "not met, and it stays not met" (T13 617). The owner accepted T14's results "with gate G-H not met" (T14 591). Under T15's amendment A.18, items 5, 6, 11a and 12 are exploratory, and gate G-CP is "not evaluable when item 4 is met and missed when item 4 is missed" (T15 610–611). These verdicts are reported as they stand. Nothing in this plan reopens a gate. The final verdicts are in 1.5.

### 1.4 Five meanings of "correct"

Earlier drafts used one word for all five. They are kept apart from here on (first review; adopted).

| Object | Definition | Used for |
|---|---|---|
| Law-correct | One parameter vector in the closed cube reproduces the true law, jointly for all records on the protected support | The assumption of a test of the current head; sections 4.2 and 4.3 |
| Interior-correct; boundary-only | Law-correct with a vector strictly inside the cube; law-correct only with a vector that has a coordinate at 0 or 1 | Section 4.2 |
| Family recovered | T13's and T15's comparison of families on the reachable support | The evaluator's recovery measure |
| ε-minimal for a declared menu | Law-correct, and every permitted reduction is at least ε away in a declared distance | A possible target of two-sided protection |
| Decision-equivalent | The same decision value for a declared task | A separate analysis of value |

No count of one object is used to estimate coverage of another.

Paper 1, section 7, states them formally and separates them by four counterexamples. Earlier versions of the plan and of the paper used two of these terms differently from each other; both now use the vocabulary above (independent review).

### 1.5 The accepted final results of T15 (added for this edition)

T15's final run was made after this plan was written. The project owner accepted the phase on 31 December 2026 (ADR T15, A.23). The figures below are **final-evaluation results**, on fresh seeds and with the method frozen before the run. They are copied from IMPL, sections "T15, S9e", and that record governs wherever a document of this plan differs. Learning in T15 is from simulator states and not from observations.

**Verdicts.** Gate G-CN, the control on correct start models, is met. Gate G-CP, planning, is not evaluable. Items 1 to 4 and 7 to 10 are met. Items 5, 6, 11a and 12 are not evaluable and are reported as exploratory. Item 11b is missed: no effect of the language model's hypotheses on the time to recovery was shown.

**By rule.** Stratum E, 30 starts, 740 units; a start keeps equal weight.

| | S1 | S0 at 19 | S0 at 100 | S0 at 1,000 | S0 at 10,000 |
|---|---|---|---|---|---|
| Recovered at the horizon | 0.754 | 0.670 | 0.939 | 0.954 | 0.944 |
| Mean episodes to the first recovery, 640 when there was none | 223 | 106 | 94 | 119 | 146 |
| Ever an incorrect addition | 0.069 | 0.146 | 0.150 | 0.153 | 0.153 |
| Horizon return | 1.345 | 1.341 | 1.342 | 1.342 | 1.342 |
| Units on a correct start model in which it was changed, of 200 (five models, 40 streams each) | 0 | 88 | 5 | 0 | 0 |

- **Loss after recovery.** S1 lost the true model again in 0 of 568 units at risk. S0 lost it in 191 of 673 at factor 19, in 17 of 703 at 100, and in none at 1,000 and 10,000.
- **S1 against stricter factors.** S1 was observed to recover more often than S0 at factor 19 (0.754 against 0.670). Item 7, which is met, tests non-inferiority with a margin of 0.10 only; no test of superiority was registered. S1 recovered less often than S0 at 100, 1,000 and 10,000. It made fewer incorrect additions than each of them. The differences in return at the stricter factors are not decided. An overall superiority of S1 over the stronger S0 baselines is not demonstrated.
- **Structure against values alone.** On the 22 planning-relevant starts of stratum E the return of S1 exceeded that of P by 1.567, with a 95 percent interval of 1.541 to 1.583 (item 4, met).
- **Language model.** With T15's rule its hypotheses changed almost nothing: H1 and S1h deployed the same documents in 187 of 192 injected units and in all 200 correct ones. No benefit is demonstrated.

**How this bears on the plan.** The pattern by factor points in the same direction as the hypothesis of A5 in 3.2, that the loss of correct repairs belongs largely to factor 19. The unit-level analysis of A5 and the traces have not been made. No design, size or priority of this plan was revised after these results; a revision belongs to the ADR of the phase concerned. The final data of T15 have now been inspected, so for any later method they are development evidence (RI 1).

**A lesson for later runs.** Two kinds of operational log were not written in T15's final run, and the gap is documented in its record. Before an experiment of T16 or T17 starts, it is verified that every record it must keep is being written (IMPL, section "Debt", DEBT-T15-RUN-LOGS).

---

## 2. Scope tiers

| Tier | Content | Effort after acceptance | Status |
|---|---|---|---|
| **Core** | Section 0, items 1 to 5 | First estimate 13.5 days with review; 14.5 to 15.5 as re-estimated in 10.1 [A] | Planning baseline, decided by the owner on 28 December (O1). A priority order: the committed scope is what the calendar allows |
| **Extension** | Items added one at a time. First, by the owner's decision, the registered door test, conditional on the four release conditions of 7.3. Then trigger replay; wildcard census; coordinated-edit search | 7.5 days in all; none of it measured, and not repriced under the corrected integrity scope | Only on confirmed capacity and a measured forecast (O6) |
| **Conditional study** | One prospective stopping comparison (section 3.4) | 7 / 10 / 14 days, provisional | Only on an independent forecast and approval (O11) |
| **Deferred** | Everything else in sections 3 to 8 | — | After submission, or by a separate decision |

All five research objectives are kept. What changes is the level each reaches before submission.

A move between tiers depends on capacity, readiness, measured cost and the time left for writing. It never depends on whether a result is favourable.

---

## 3. T16A: stopping, continued revision, fresh evidence and protection

### 3.1 Question

After a learner has accepted a change, should it stop, keep testing on everything it has seen, or test only on what it sees from then on? And why does it sometimes undo a correct repair, and sometimes fail to undo a bad one?

### 3.2 Diagnosis on stored evidence (Core)

Every item reads the released, verified outputs of T14 and T15, which are both closed. None reruns a learner. All results are descriptive. Each table reported from them is a new result file and falls under RI 6 (section 9).

**A1. The three-row table.** Reconstruct the table of 1.3 from stored digests. Verify the mapping from first models to evaluated final models, the unmatched and unedited cases, and the patch limits of each method. Classify all 69 losses and all 51 gains by the kind of change: a one-label conversion; a free tying of parameters; an unsupported extra edit; a new dependency; a different representative of the same class; insufficient coverage. A context that was never visited is not a negative instance.

**A2. Trace of a correct repair that was lost.** The run is one of T14 in which the learner put back a lost precondition for getting to the door handle and afterwards, wrongly, wrote the opening as certain [G]. It is followed look by look: numerator, denominator, counts, every site that uses each parameter, the alternatives considered, the tie rule and the accepted operation. The prior must be read from the run. Under an isolated uniform prior the comparison is n + 1 > 19, strictly, so 19 like outcomes pass and 18 tie [S, T13 126–127, 145–147; IMPL 6544]. Under a declared prior the count differs: for Beta(9, 1), an illustration only, it is 163 [X].

**A3. Trace of a wrong repair that was kept.** Units 35 and 36 as a contrast on one start: in 36 the split won "by 48.342 to 48.316 in the logarithm" and the unit never recovered; in 35 the other change won and it recovered [S, IMPL 8858–8859]. This is a contrast, not a randomised comparison. Unit 143 and the tied units 86 and 178 are shown beside it so that no single mechanism is claimed.

**A4. The 25 unrecovered cases, classified.** For each case, on its stored prefix, four questions (first review; adopted):

1. Can the original relaxation be undone without breaking dependents or contradicting a retained record? In the 23 it cannot: that would remove the supported new label.
2. Can the old, unseen label be dropped while the split is kept? Was that alternative generated, and what score or threshold excluded it?
3. Would another qualifying split or narrowing at the original look have kept the relaxation removable? The record says one had passed the threshold in each of the 23, behind by 0.03 to 3.45 in the logarithm [S, IMPL 9050–9053].
4. If none of these, is a coordinated edit needed, or is the mechanism outside the language?

For each candidate, five things are recorded apart: whether it was generated, whether it is legal, its score, its exposure after registration, and whether it could have been deployed. A fifth hypothesis, a forced repair that narrows at once, is about the original decision and is noted, not replayed. The first point at which a different choice would have changed later data is marked; beyond it the stored tail proves nothing. Where necessity is not proved the entry is "unknown". An exhaustive search for coordinated edits is an Extension.

This is a diagnostic on 25 selected failures. It gives no recovery rate.

**A5. Recovery and relapse by factor.** A hypothesis from 1.3 (reply, adopted by the second review): the loss of correct repairs is largely a property of factor 19. The check reads the existing relapse tables for the injected stratum E, 30 starts by five streams, at each of the four factors. The source is corrected from the reply: the forty generated models are correct starts and can only show false changes, not loss after a repair (second review) [S, T15 1779].

For each unit: the first recovery; whether any follow-up was possible; any later loss and how many; the status at the horizon; episodes at risk before the first loss; total episodes recovered. Losses are counted among all starts and among eligible recoveries, and the two are reported as different populations. If patch-level histories exist, a first-patch table is built separately; where they are missing the entry is "unknown".

Budget: half a day, on the assumption that a usable verified table exists. Otherwise the item stops at a documented gap (O8).

What the check decides, fixed now (second review):

| Finding | Consequence for any later study |
|---|---|
| Strict rules still lose recoveries, with adequate follow-up | The retention question comes first |
| Few lasting losses remain, but interacting errors need further edits | The cost of FRESH against SAME on those cases comes first |
| Exposure or eligibility is too low | That fact is reported. No subgroup or threshold is searched for a favourable contrast |

Two cautions. A stricter threshold changes which repairs are acquired and when, so stability cannot be attributed to the threshold alone. And a rule that finishes at 144 of 150 leaves four points of room on that sample.

### 3.3 Theory

Section 4, with the full statements and proofs in paper 1. The independent review reports that it read them once in full, and they were corrected twice. Independent human verification of them has not been documented.

### 3.4 One stopping comparison (Conditional study)

Not in the Core and not in the Extensions. It is planned only if capacity is confirmed by an independent forecast (O11). The draft plan and the reviews agree on the design below.

**Rule.** The historical order, block O. It needs the least new learner code and it is the setting of the Research Guide's table. It cannot validate the theorem of section 4.3, which concerns T15's rule.

**Arms at one matched factor: eleven.**

| Arm | Definition |
|---|---|
| FIRST | Structure frozen after one accepted group. Parameters are still refitted |
| SAME | Continues, scoring on the cumulative prefix |
| FRESH | Continues, scoring later changes on records collected after the last adoption |
| S0 at 19, 100, 1,000, 10,000 | The historical learner without restriction, as references |
| S1 | T15's rule, as a reference |
| START, P, T | No change; refit only; the true model, which is a reference and not an upper bound |

Crossing the three matched arms with all four factors gives twenty arms. That is a different and larger study (O11).

**Held identical across the matched arms:** the first decision; one transaction per window; candidate vocabulary and generation inputs; eligibility and full-history compatibility checks; interaction and proposal limits; priors; refits; the factor; tie handling; the failure policy. Whether the fresh score uses the original prior or a predictor trained on the past must be specified, because the second keeps information. The smallest design has one shared discovery window and one later opportunity.

**Starting models.** Fresh, generated after every rule is frozen.

| Class | Start | What it shows |
|---|---|---|
| C0 | No error | How often a correct model is changed under each rule |
| C1a, C1b | One omitted effect; one removed condition | Recovery and retention |
| C1c | One extra dependency or surplus label, reported apart | Whether the rule can simplify |
| C1d | One incorrect probability, structure correct | A second null |
| C2 | Two interacting errors | Whether stopping after one change is too early |

C2 stays: with single errors only, the comparison favours FIRST. A single error can still need more than one edit, so favour is not a guarantee. Interactions that one legal group resolves are separated from those that need several transactions. The wildcard class is outside this study.

**Units.** Independent starts where the eligible population allows, one stream each. The number of distinct eligible mechanisms is counted before the sample is fixed. A distinct seed need not give an independent defect family; with a finite menu, inference is about the fixed starts.

**Endpoint.** One protected contrast, chosen after A5 and before any final data. If it concerns recovery at the horizon it is a paired binary endpoint. If it concerns time recovered, relapse or return, that quantity is sized separately.

**Power** [X, second review and reply; i.i.d. pairs; a sample with fewer than ten discordant pairs cannot reject].

| Pairs | Net gain | Level, two-sided | Disagreement 0.19 | 0.25 | 0.35 |
|---|---|---|---|---|---|
| 100 | 0.15 | 0.0125 | 0.844 | 0.664 | 0.461 |
| 300 | 0.15 | 0.0125 | above 0.999 | 0.998 | 0.973 |
| 300 | 0.10 | 0.05 | 0.980 | 0.929 | 0.816 |

A five-point effect alone does not determine the sample size: the power depends on how often the two arms disagree. For a net gain of 0.05 at two-sided level 0.05, with at least ten discordant pairs required [X; agrees with the baseline note]:

| Disagreement rate | 300 pairs | 600 pairs | 1,000 pairs |
|---|---|---|---|
| 0.05, all one way | 0.935 | above 0.999 | above 0.999 |
| 0.13 | 0.625 | 0.917 | 0.992 |
| 0.19 | 0.465 | 0.782 | 0.948 |
| 0.25 | 0.367 | 0.663 | 0.876 |
| 0.35 | 0.277 | 0.518 | 0.748 |

Three hundred independent pairs are ample for 15 points over the disagreement rates of the first table, 0.19 to 0.35. That is not uniform: if every pair were discordant, with 0.575 wins against 0.425, the same test would have power 0.501 [X: R6; the independent review]. This is an illustration at the boundary, not a planning scenario. They are not ample for 5 unless disagreement is rare, and at a strict factor 5 may be all the room there is. The feasible disagreement follows from the marginal rates: if recovery were 0.96 and 0.91 it would lie between 0.05 and 0.13, and a five-point gain over a rate of 0.96 is impossible. The endpoint, the plausible marginals and the feasible disagreement are reassessed after A5, before any size is fixed. The T14 table of 1.3 shows one-way disagreement (69 lost, none gained), but on shared streams at factor 19; it motivates a sensitivity analysis and sizes nothing.

**What it cannot show.** On fixed streams no training return is executed. A sum of checkpoint values is an integrated checkpoint value, not the return realised during training, which the Research Guide asks to see.

Cost is in section 10.3.

### 3.5 Deferred within T16A

| Item | Why deferred |
|---|---|
| A matched FRESH against SAME under T15's rule (block E) | Needs a new ledger schedule. In the revised draft it also changed thresholds and the reverse test; a matched schedule is required, with S1 as registered as a separate reference |
| Reversal tested on new cases | Needs the removal machinery of 4.4 and an owner decision on restriction (O10). It has the lowest measured value for decisions (1.3) |
| A changing environment | No statement of section 4 covers it. Joining independently reset episodes at a change point is a switch between episodes, not inside one |
| The closed loop | Needed for realised training return and cost |

---

## 4. Protection of correct structures acquired during learning

The Research Guide raises this as a theoretical question: T15 bounds the risk of altering a structure that is correct from the start; can the same risk be bounded for a correct structure that the learner has reached by its own changes? It suggests beginning with an unchanging environment, with evidence collected anew after every adoption, and with an explicit budget of error for repeated testing [G].

This section summarises. The full statements and proofs are in paper 1. Result A is T15's own. The independent review reports a line-by-line reading of the proofs. It accepts Results B, C and D with added precisions, found one proposition false as stated (B3, now corrected) and the analysis of exits wrong in three places (rewritten), and supplied a second proof of Result C. The follow-up check accepts the corrected B3 and that second proof (C″), and asked for further corrections, which are applied (13.6). Neither is a formal proof verification. Whether a named human reader is also required is the project owner's decision (O2).

### 4.1 Result A: what T15 already states

For a head M fixed in advance for which P1 to P5 hold, T15 bounds by α the event that M's ledger crosses at some look, whether M is the initial head or reached later. T15 says so: "For a fixed correct document the theorem bounds the event that its ledger crosses at some look. It does not bound that probability given that the session has reached the document" [S, T15 822–824], and its enumeration test 5 checks it [S, T15 909].

One condition must be stated. P1 concerns attempts "that M's gate offers" [S, T15 767–768], and a swept entry starts at record zero. Under S1 "applicability does not shrink" [S, T15 956], so earlier attempts are covered along any admissible path to M. For other histories the process is frozen before the first record of an attempt that M's gate does not offer; paper 1 now states this in Theorem A. This shortcut does not extend to edits that shrink the gate.

If acquisition has probability ρ, the conditional probability is at most min(1, α/ρ) [X, first review]. Result A is cited as T15's. It is not offered as new.

### 4.2 Result B: the crossing bound extends to boundary laws

**Statement** (reply; qualified by the second review). Let one parameter vector θ̄ in the closed parameter cube reproduce the true initial and conditional record laws jointly, over every relevant history and offered action. Then T15's crossing bound holds for M's ledger, although no interior parameter reproduces the law.

**Sketch.** T15's statistic uses the touched factors Θ only. For a candidate X the untouched factor R cancels, at the boundary too, by continuity:

    true record probability = R(θ̄_rest) × T_M(θ̄_Θ)
    Q_X                     = R(θ̄_rest) × predictive touched factor of X
    sup over θ_Θ of Π T_M(θ_Θ)  ≥  Π T_M(θ̄_Θ)
    λ_X  ≤  Π over fresh records of Q_X / true record probability

Q_X is a predictable kernel of total mass at most one on the true support, so the right-hand side is a non-negative supermartingale and Ville's inequality applies as in T15.

**Conditions and limits.**

- The limit must be joint. A different best value for each record will not do. One parameter shared by two contexts can fit all successes in one and all failures in the other separately and cannot fit both laws together.
- The denominator must be the supremum or a certified upper bound. A numerical lower approximation inflates the evidence.
- The result extends the crossing bound. It does not amend P1, does not make an over-general head a correct family, and does not establish that the 23 recorded heads satisfy joint closure. That no old label was observed cannot establish the backend's law.

**What it is.** Paper 1 (Proposition B1) shows that T15's own proof goes through unchanged for a parameter on the boundary. It is a reading of T15's theorem and not a new one. Its use: a head that carries a label the environment never produces has the same crossing bound as an interior-correct head, provided the joint condition above holds for it. An unused label does not by itself give that condition: a parameter shared with a context in which the label does occur can break it. And the bound concerns the crossing of the head's ledger, not every way of leaving the head (4.3).

**A withdrawn inference.** An earlier version said that this result is the formal reason the 23 stuck units cannot simplify. That inference is withdrawn (baseline note). The record's reason is direct [S, IMPL 9048–9062]: undoing the relaxation would contradict the 124 to 203 records that show the new label, and the present model already attains the largest possible likelihood on them. Paper 1, Proposition B3, gives the general form: when the head contradicts no record of the evidence, and each touched parameter has seen at most one of its two sides there, the denominator is one and no candidate with that touched part can gain. Version 1 of the paper omitted the first condition, and without it the proposition is false (independent review). In 22 of the 23 units a single admissible change would reach the meaning of the true model; unit 143 needs more than one. Neither the theorem nor the record proves that these units could never recover.

**A companion** (paper 1, Proposition B2). A candidate nested in the head never gains forward evidence, on any data; T15 says so in words [S, T15 1152–1154]. So a restriction needs a test of its own (4.4).

### 4.3 Result C: conditional protection after adoption (the main candidate)

**Setup.** The environment is fixed. τ_k is the successful publication of the k-th acquired head H_k. All changes published at one look form one candidate. Epoch k lasts while H_k is deployed.

Protection is defined route by route. A route is *protected* when its own null is true under the fixed law, which is settled at the route's registration: for additions and reverse tests, H_k's closed family holds the law (4.2); for a nested removal, the stated margin holds (4.4). No condition is placed at τ_k on registrations still to come, and nothing conditions on survival, on the number of future visits or on eventual recovery.

**Accounting.**

| Rule | Content |
|---|---|
| Allowance | α_k for epoch k, with the sum over epochs at most α_acq on every path. The schedule α_acq / (k(k + 1)) suffices |
| Weights | Each route j out of H_k has a weight w_kj fixed by the past, the weights summing to at most one. A later registration may draw on an unused reserve. A weight is never spent twice |
| Statistic | A predictable predictor's probability of the fresh records, over the supremum across the route's null, starting at one at its evidence boundary |
| Fresh evidence | Only records after the boundary are scored. Past records may set the predictor and the funding. They are not scored a second time: a rule that reuses them at a discount needs prior counts fixed at registration or a proof of its own. Old favourable evidence is not carried, and a losing segment is not restarted for free |
| Crossing | Route j crosses at 1 / (α_k × w_kj) |
| End of an epoch | Its processes stop. A re-entry is a new epoch with its own allowance. A refit of values alone renews nothing |

**Statement.** The probability that any protected route of any epoch crosses is at most α_acq.

This is a bound on routes: on the crossing of registered tests whose null is true. Whether a route's null is true is settled at its own registration, under the fixed law. The statement is not yet a guarantee that a correct deployed head is never left; that also needs the exits in the table of qualifications below.

**Sketch.** τ_k is a stopping time. Given the past at τ_k, each route's statistic is dominated by the likelihood-ratio process against the true continuation law, which starts at one. Conditional Ville bounds the crossing of route j by α_k × w_kj. A route may be registered after the epoch began, so its weight is not known at τ_k. The bound is therefore taken at the route's own registration time, given the past at that time, and then averaged back to τ_k; because the weights sum to at most one on every path, the routes of an epoch together cost at most α_k (a step the baseline note asked to be made explicit). Then sum over epochs. Paper 1 gives this proof in full (Theorem C). Corollary C′ treats entries that share one forward null with fresh funding, which covers a sum of a document's entries under that rule. It is not a second proof of the theorem. A second proof for every valid route, through one wealth process over the routes whose null is true, was supplied by the independent review and is Proposition C″ of paper 1. It covers entries with different nulls when all of them are true. A sum that contains an entry whose null is false can still be evidence against the intersection of the nulls; it does not identify a particular true entry as rejected. Neither proof gives a conditional guarantee to a historical ledger that is resumed.

**Qualifications.**

| Point | Content |
|---|---|
| Combined level | 0.01 for the initial head and 0.01 for acquired heads give at most 0.02 for the union of two specified events: the initial ledger crosses, or a protected route crosses in a later epoch. This is an upper bound and not a rate, and it supposes that the initial ledger is funded once. A combined 0.01 needs the two to share it (O10) |
| Exits that bypass a test | Paper 1, section 5.6 (rewritten), takes T15's look step by step. Under a law-correct head, R1, the segment check and a forced repair each need a record of probability zero. For the forced repair this must cover the whole history, because stage F examines every retained record [S, T15 1085]. After a class-B fault, R1 and forced repair continue [S, T15 857–860]. Two exits remain open. **R2.** The reverse test fires at 20, and it examines every eligible provisional tested change on every segment. With N the number of pairs of a change and a fresh segment started under a correct protected head, counted over the same risk period as the event, the bound becomes min(1, α_acq + 0.05 × E[N]): for one head, its spell up to the first exit; for the whole unit, every protected spell, re-entries included. Counting 0.05 once for each change would undercount: two disjoint events of 0.05 give 0.10. **W.** The withdrawal deploys the reduced model at once and can remove a real but rare label. Its 59 clean trials protect such a label weakly, and no calculation here gives the probability that a withdrawal opens or becomes permanent. A test that replaced T15's count would have as its null a statement about the restored reference document, not about the deployed head (paper 1, 6.6). Each exit must be given a route, counted separately, or excluded from the claim (O10) |
| Guarantee and authorisation | A bound on how often a route crosses under its null is not an authorisation to register the route. Whether a label may be removed at all is an owner decision |
| Harm | The first harmful deployment counts even if it is reversed later |
| Support | Records of an epoch were collected under its own head, so the condition of 4.1 is met for that segment, provided the deployed gate controls the attempts |
| Looks | Twelve looks bound the publications of a unit [S, T15 1320–1322]. They do not bound the number of hypotheses |
| The price falls on correction too | A share for the reverse test raises its threshold from 20 to, for example, 400. A wrong provisional change is then held longer |

**The price in evidence** [X]. Thresholds for an addition with T15's pool of 3,007 and α_acq = 0.01. "Records" counts decisive records at certainty against one half, T15's own illustration; it is not a sample size.

| Epoch | Whole allowance to the sweep | Half the allowance to the sweep |
|---|---|---|
| S1 as registered | 300,700; 19 records | — |
| 1 | 601,400; 20 | 1,202,800; 21 |
| 2 | 1,804,200; 21 | 3,608,400; 22 |
| 3 | 3,608,400; 22 | 7,216,800; 23 |
| 5 | 9,021,000; 24 | 18,042,000; 25 |

The real cost is the forfeited evidence: a unit with two errors pays close to the full requirement twice.

### 4.4 Result D: a test that removes one unused label

**Test.** At a trial identified in advance, suppose the null gives the excluded label a conditional chance of at least ε. Multiply wealth by zero if the label occurs and by 1/(1 − ε) otherwise. Leave it unchanged at other records. The expected multiplier under the null is at most one. Trials must be predictable (whether a record counts is fixed before its outcome is drawn) and distinguishable (the two labels give different records). A bound on a mean across contexts does not give the bound at each trial.

**Counts** [X]. The first trial count at which the test can pass, with no occurrence of the label:

| ε | Threshold 20 | 240 | 1,200 | 2,400 |
|---|---|---|---|---|
| 0.05 | 59 | 107 | 139 | 152 |
| 0.10 | 29 | — | 68 | — |

A pass still needs a scheduled look, a legal replacement, priority and a successful deployment. Totals from before the test was registered do not pay for it.

**Relation to T15's withdrawal.** The count of 59 is the same. The procedure is not. T15 deploys the reduced model at once and counts afterwards [S, T15 1118, 1154–1161]. This test waits and then deploys. T15's withdrawal also removes the *new* label; in the 23 stuck units the label to remove is the *old* one.

**Merging two cases.** State the margin as the gap δ between the two rates. At equal exposure and rates of one half, the leading drift is −½ ln(1 − δ²) nats per observation; ln 1,200 divided by it is about 1,411 at δ = 0.10 and 347 at δ = 0.20 [X]. The denominator is the larger of two constrained maxima, one for each sign of the gap; a numerical root gives a lower bound and is unsafe. A case with no trial leaves its own coordinate free, but the other coordinate stays constrained when δ exceeds one half (paper 1, 6.4). These are leading drifts under a tight denominator. They are not waiting times, and not a fixed gain at each observation. Paper 1, section 6, gives the proofs, the family of valid bets, and a certified upper bound for the denominator from a tangent of the concave log-likelihood; the tangent point is taken inside the interval and the arithmetic is rounded outward.

### 4.5 Limits of the section

- **ε-minimal is not family recovered.** On two equally relevant contexts the families (p, p) and (q, 1 − q) give the same law at one half. With a menu that only deletes labels, both are ε-minimal for ε = 0.1, yet they are different families [X, second review]. A link between the theorem's object and the evaluator's needs a common support, a declared menu and a uniqueness or equivalence-class argument.
- **No approximate restriction is approved.** Nothing here authorises deploying a model with a label removed on a margin. That would change, for T16A, the owner's position of 2026-12-24 (O10).
- **Cycles.** After permanence "a contradicting record still brings a forced relaxation back" [S, T15 1160–1161]. A rule against cycling needs its own definition and tests.
- **Non-nested replacements.** A registered and funded route for a non-nested replacement, forward or reverse, is covered by the bound of 4.3 like any other route. A transition that is not funded or not tested inherits nothing; as T15 stands, that includes the reverse test at 20 (4.3). No restriction test of 4.4 is given for a non-nested rival.
- **Fixed environment and complete records.** Nothing holds across a change of the law. With hidden state the maximised likelihood has no closed form in general.

### 4.6 What is new, and how it is checked

Result C is the candidate contribution: a bound over the registered routes out of an acquired head; the question, and the conditions to start from (surroundings that do not change, new data after every adoption, an error allowance stated in advance), come from the Research Guide [G]. An account of *every* way out of the head remains the objective; R2 and W are the gaps (4.3). Results B and D support it. The tools are standard (Ville's inequality; universal inference; error spending). No prior statement of this kind for symbolic model revision was found in two searches, which does not establish novelty [U].

Checks: the proofs are written in full, were read once by the independent review, and carry its corrections and those of the follow-up check. A reading by a named human reader, if the project owner requires one, is outstanding and comes before any implementation. Exact enumeration on small cases, as T15 does, waits for authorisation. The historical-order experiment of 3.4 cannot validate Result C.

---

## 5. T16B: targeted expansion of the repair language

### 5.1 Question [G]

In four defects of T14 the missing effect held for all values of an argument. In the eight runs on them the pooled search, which includes the language model's proposals, wrote the missing element back every time, and the statistical search never did (1.3). Does that advantage disappear once the statistical search is allowed the same edit?

### 5.2 The operation, corrected

Q is the addition of a missing **negative** effect with a wildcard argument. The representation allows "no wildcard in a positive precondition or a positive effect" [S, T12 1605].

Q enters the two rules differently.

| Rule | How Q enters | What must be fixed first |
|---|---|---|
| Historical order | A new candidate for the enumerator | The price. T13 divides by the number of well-typed candidates of a kind [S, T13 120–124]. The historical scorer leaves wildcard effects out of that count, and its revision refuses a zero denominator [S, T14 601, 611–622]. Recomputing the count over an enlarged menu would change the prior of ordinary effects too. A clean comparison freezes one pricing universe and equal prices in both arms, and keeps historical scoring apart |
| T15's rule | An added effect is the forced repair F2, taken only when no F1 repair lowers the contradictions [S, T15 936]. It is not in the tested pool of 3,007 | How often F1 pre-empts it. A tested route for Q would be a change of admission, with its own share and support law |

The revised draft's claim that thresholds rise by ln((3,007 + q)/3,007) is withdrawn.

### 5.3 Endpoints

Two, reported apart: exact restoration of the omitted effect, and recovery of the family. Without the wildcard the statistical search still reached family equivalence in four of eight recorded runs.

### 5.4 Levels

| Tier | Content |
|---|---|
| Core | The question, the operation and the two endpoints, as above |
| Extension | A census of eligible, independent omissions on a development frame, and of F1 pre-emption. 1.5 days. No final bank is inspected or refilled |
| Deferred | The experiment itself |

### 5.5 The larger T16B stays open

Task restriction, new outcomes, more than two labels, new state variables and the migration of old observations after a change of schema remain roadmap objectives. The unpublished first draft holds the design reference for them. A successful test of Q would show a limit of the statistical vocabulary. It would not show discovery of state variables. Whether the targeted expansion replaces these objectives of the implementation plan V5 (`docs/supervisor/`) or only precedes them is SQ8.

---

## 6. T16C: selective use of the language model

### 6.1 Contrasts inside one rule

Under the same evidence, verifier, forced repairs, stopping, proposal limits and accounting (second review; adopted):

| Contrast | What it isolates | Exists in T15? |
|---|---|---|
| H1 against S1h | Language-model entries, sweep weight fixed at one half | Named [S, T15 1760] |
| H1 against S1 | The net effect of adding entries and halving the sweep | Named [S, T15 1762] |
| S1h against S1 | The cost of the reserve | Named [S, T15 1761] |
| H1 against a no-sweep arm with the same language-model weight | The increment of the sweep | New arm. It still uses the statistical verifier |
| Always, selective, statistics only | The policy question P1 | New; live |

T14's arms L and LS are historical examples and not controls for H1. A claim about combining statistical verification with language-model reasoning needs the components alone for the claim actually made (RI 3), or must be narrowed (O13).

### 6.2 A trigger from public information (Core: definition only)

**Definition of public** (second review). A quantity is public only if the whole computation that leads to the call can be reproduced from the allowed history and independent public randomness.

**Audit.** At every public opportunity, including those at which nothing was decided, the clock, eligibility, every intermediate value of the statistic, the randomness consumed and the call are compared under identical public histories with different hidden completions. The pairs are built from primitive public actions and observations; derived codes are verified on them before anything relies on those codes. A trigger that differs is excluded from any public claim. Equal outputs characterise the trigger's output only. They do not show that every intermediate computation used public inputs. An audit of finitely many pairs can refute publicness and cannot in general prove it; it is paired with a check of what the trigger's code can read (paper 4, sections 2 and 5).

**The Research Guide's three candidates under that definition.**

| Candidate [G] | Public form | Difficulty |
|---|---|---|
| Predictions that stay poor after the parameters are fitted | The score of predictions of public observations | If the predicting model was fitted on privileged records, the score carries them |
| A search that ends without an adequate repair in the language | A public search over public records | The current search reads privileged records |
| An exhausted search budget | A counter fixed in advance | A counter whose progress depends on privileged data leaks it |

**Four levels** (paper 4, section 2). *Privileged*: reads hidden state. *Model-mediated*: reads no hidden field, but reads a product of a component that does: the head, fitted probabilities, ledger values, status flags, the version ordinal, or the timing of looks and repairs. *Observer-public*: a function of what an outside observer could record, the public clock and public randomness, with any predictor or search fitted on that record only. *Path-public*: observer-public inside a system whose learner is observer-public too.

**What a model-mediated trigger can show** (baseline note). A model-mediated trigger is admitted only as a separately labelled diagnostic for a privileged learner. It cannot meet the requirement of the Research Guide that the trigger rest on observable evidence: a hidden observation can change a fitted probability, and hence a call, under identical public logs. A counter fixed in advance also leaks if it advances only at privately selected times, for instance at looks that a contradiction on privileged records brings forward. The primary candidate is observer-public: a public clock (scheduled looks only), public eligibility, a statistic from public codes or from a predictor fitted on public observations, and public randomness (paper 4, section 4.2). The model-mediated variant is retained only if SQ5 establishes its relevance.

**A finding that bears on the scope of T16C.** T15's learner reads the true hidden states by design [S, T15 1355–1360]. What that learner's own search found, and whether it ran out of budget, is therefore not established as public, and is not in general recoverable from the public log. (Access to privileged records does not by itself prove that a particular derived flag varies with the hidden completion; that takes two identical public histories with different values of the flag.) It does not follow that the three diagnostics have only one public form (corrected by the independent review). A separate search that reads public records only, with a public budget, gives three distinct public outcomes: misfit, a search that ended with nothing adequate, and a search stopped by its cap. The last two are public proxies. They report on the separate search and not on the learner's. For the Core the candidate is the inexpensive rule from public codes, persistent public misfit over scheduled looks, labelled a heuristic. No new search is proposed, and one would need its own approval (paper 4, section 4.1).

**Remaining opportunities.** The gate estimates, from public information at the decision, how many opportunities remain after a call. An entry's "evidence start is the last record before registration" [S, T15 748], so records seen before the call cannot pay the threshold of a new sole entry. The gate is a conservative rule about eligibility, neither necessary nor sufficient: T15 has looks off the schedule, and it sums the entries of one document, so a new entry can complete a crossing at the look of its registration if the sum is evaluated at that look, which is to be read from the accepted implementation (paper 4, section 4.3). An earlier gate, presented as sufficient, is withdrawn. T15's "12 records" is an illustration and not a lower bound [S, T15 890–895].

### 6.3 Replay on stored answers (Extension)

A first-decision feasibility analysis on H1's logs, 3.5 days, after the door pilot in the order the Research Guide gives. Limits: it is exact only up to the first divergence in requests, reservations, ledger, feedback or public state. A missing proposal is not a failed call. A stored answer to a different prompt does not give the counterfactual response. Confirmation is not incremental value. Whether a call was decisive is not inferred from what another arm reached, which is descriptive; the question is whether the recorded decision changes when the call is omitted. A replay that changes a later decision cannot establish return or savings. What it can report, unit by unit, is exactly one of four classes, assigned by evidence: identical calls; a certified omission, where removing the omitted calls provably changes no later substantive decision, the intended skips apart; an observed first divergence, where a difference in a specified later decision, state or provenance is established; or unknown. An earlier condition, that a call is harmless when none of its entries crossed, is insufficient: T15 sums a document's entries, and a removed entry can change which document is selected (independent review; paper 4, section 6). T15's arm H1 is not the "always" policy, so the two are aligned before anything is compared.

### 6.4 Live studies (Deferred; each needs its own approval, O14)

| Study | Design note |
|---|---|
| Evidence against hint [G] | Original prompt against neutral name with the hint dropped tests a bundle. To isolate the pointer, hold the name and toggle the pointer, or cross the two. Selection among supplied explanations and generation are separate modes |
| Selective against always | Two co-primary requirements, tested together: not worse in recovery, and fewer calls, as a paired difference in totals |

Arithmetic at T14's observed rate of 1,385 requests in 3.05 hours for USD 2.99 [S]: 320 requests take about 0.7 hours and USD 0.69; 1,000 take 2.2 hours and USD 2.16 [X]. Reusing three rounds with one revision would be far more: 180 units, two calling arms and six requests each are 2,160 logical requests for one condition [X, first review].

---

## 7. T17A: learning and diagnosis from public observations

### 7.1 The door problem

**Assumed model** [A, to be verified against the authorised backend]. Independent resets with both agents at the handles. A fixed, balanced random assignment to SPP or PSP. An episode stops at the first opening and every assigned episode is counted. The door starts jammed with probability j. A pull opens a free door with probability p and never a jammed one. A shake clears a jam with probability r, or with w after a failed pull on that jam. A free door stays free.

Write a and b for the chances of opening at the first and second pull of SPP, and c and d for PSP.

    a = p(1 − j + jr)        b = a(1 − p)
    c = p(1 − j)             d = c(1 − p) + jpw

At j = 0.5, p = 0.9, r = 0.7 these reproduce the Research Guide's table exactly [X]:

| Script | First pull | Second pull | Neither | Opens |
|---|---|---|---|---|
| SPP, either regime | 0.765 | 0.0765 | 0.1585 | 84.15% |
| PSP, pulling worsens (w = 0.1) | 0.45 | 0.09 | 0.46 | 54.00% |
| PSP, unchanged (w = 0.7) | 0.45 | 0.36 | 0.19 | 81.00% |

**Identification** [X, first review]. For a, p and p − c positive:

    p = 1 − b/a      j = 1 − c/p      r = (a − c)/(p − c)      w = (d − c(1 − p))/(p − c)

The two scripts identify the four parameters when the step of opening is recorded. They do not identify a sensor error; how such an error is confounded depends on a sensor model that is not specified. Near the boundaries a constrained likelihood is used and uncertainty is kept.

### 7.2 Four analyses, from the most to the least assumption-free

**1. An exact one-sided test with unknown parameters** (second review; recommended as the single planned test, O7). Let B = c + d be the chance that PSP opens at either pull. Then

    a − B = jp(r − w) − c(1 − p).

If pulling does not worsen clearing (w ≥ r), then a ≤ B for every value of the other parameters. The comparison credits PSP with both pulls and SPP with its first only; comparing total openings would test the wrong null. With n independent resets for each script, X counts SPP openings at the first pull and Y counts PSP openings at either pull. A one-sided Fisher exact test of X against Y (Fisher 1935) controls the false rejection rate at α over the whole composite null, given independent episodes with stable probabilities and a fixed allocation (condition R7 of paper 2). Paper 2, section 3.2, gives the proof, which the independent review accepts.

Power and size [X; exact sums, reproduced]:

| n for each script | Power at the Research Guide's worsened point, α = 0.01 | Rejection at the unchanged point | Power at α = 0.005 |
|---|---|---|---|
| 100 | 0.820 | 0.0005 | 0.744 |
| 125 | 0.908 | 0.0004 | 0.859 |
| 150 | 0.955 | 0.0003 | 0.927 |
| 200 | 0.991 | 0.0002 | 0.983 |

The backend's parameters may differ from the Research Guide's example, so the power for milder worsening is added, with the other parameters as in the Research Guide [X]:

| Clearing after a pull, w | a − B | n = 125 | n = 200 | n = 320 | n = 400 |
|---|---|---|---|---|---|
| 0.1 | 0.225 | 0.908 | 0.991 | above 0.999 | above 0.999 |
| 0.2 | 0.180 | 0.724 | 0.927 | 0.994 | 0.999 |
| 0.3 | 0.135 | 0.446 | 0.699 | 0.908 | 0.962 |
| 0.4 | 0.090 | 0.189 | 0.335 | 0.550 | 0.669 |
| 0.5 | 0.045 | 0.049 | 0.079 | 0.132 | 0.170 |
| 0.6 | 0.000 | 0.007 | 0.007 | 0.008 | 0.008 |

The rows for w = 0.1 to 0.4 agree with the table in the baseline note. At w = 0.6 the contrast vanishes. From there up to w = r the test is blind, although pulling still worsens clearing.

The test is conservative. At the edge of the null, a = B, its actual size at the common rates 0.30, 0.54, 0.765 and 0.90 is 0.00684, 0.00666, 0.00672 and 0.00529 for n = 125, and 0.00755, 0.00714, 0.00728 and 0.00625 for n = 200. Over the grid 0.01 to 0.99 its largest value is 0.007229 and 0.007911, to six decimals [X, paper 5]. These are maxima over a grid, not bounds for every rate.

Limits. The test can reject "no worsening" under the stated physics. It is blind to worsening of at most c(1 − p)/(jp) = (1 − j)(1 − p)/j, equality included, which is 0.10 in clearing probability at the Research Guide's values. The threshold applies to r − w, so uncertainty in r counts as well. That threshold belongs to the backend: at j = 0.3 and p = 0.8 it is 0.47, and the power at the Research Guide's effect falls from 0.99 to 0.04 at n = 200 [X, paper 2, 3.5]. A pilot on SPP and on pulls alone can measure j, p and r without observing the effect, because under the model those scripts do not depend on the effect: of the four named cells only d carries it, and with d the probability that PSP does not open (paper 2, 8.3). Such a pilot never runs the path failed pull, shake, pull, so it cannot establish that path's legality, logging or failures (7.3). A three-script variant with no blind region exists. Its level is at most α unconditionally over its public coins, not for a fixed quota of scripts, and it has a contrast only when jp > 0. At the Research Guide's values it needs 332, 482 and 760 episodes for each of its two arms where the two-script test needs 123, 184 and 313 for each script (paper 2, section 4). Technical failures coded against rejection keep the level even when they depend on the hidden state. Their cost in power is not proportional to the failure rate: with a common failure rate, independent across episodes and of the complete outcomes, power at n = 200 and w = 0.1 falls from 0.991 to 0.844 at a rate of 0.05 and to 0.384 at 0.10 [X: R1c; confirmed by the follow-up check]. It cannot certify equivalence, validate a fit or prove a latent mechanism. A non-rejection is inconclusive. It needs independent resets with constant probabilities and a sample size fixed in advance; sampling until significance invalidates it.

No timing has been measured, so nothing is known about whether computation limits n. No size is a default. At the Research Guide's j, p and r, power 0.90 at α = 0.01 needs 123 episodes for each script if the smallest effect of interest is w = 0.1, 184 for w = 0.2, 313 for w = 0.3 and 666 for w = 0.4 [X: R1; independent review]. Power is not monotone in n, so the size selected is checked itself. So 200 suffices for w = 0.2, and 320 (640 resets) if w = 0.3 matters. These sizes hold at one point (j, p, r) with no failures; a registration needs an envelope over a justified range. The project owner selects the size before final data, against the smallest worsening that matters scientifically and with the backend's j and p (O7). An earlier recommendation of n = 200 is withdrawn.

**2. Known point hypotheses.** A likelihood ratio on the step of opening between the two tabulated models. Per PSP episode the information is 0.282 nats if worsening is true and 0.331 if not; with opening alone, 0.188 and 0.160 [X]. As a reference, a fixed rule on 62 PSP episodes that calls "worsened" at 42 openings or fewer has error rates 0.00996 and 0.00896, and 62 is the smallest such number [X]. This forces a choice between two points and assumes every other parameter known.

**3. Opening only.** Under the tied family, A ≤ B(2 − B), where A is SPP's total opening rate. At the worsened point 0.8415 exceeds 0.7884 [X, first review]. A one-sided population restriction, kept as a diagnostic.

**4. The fitted model** (secondary and exploratory unless separately sized). The contrast a − d − c + bc/a equals jp(r − w), which is 0.27 at the worsened point, with variance about 0.328/n for n resets of each script [X]. That is a local signal scale. A split likelihood ratio with a trained numerator controls size at any n; it has no power guarantee from this scale. An earlier figure of roughly 100 in each half, and its description as an exact calculation, are withdrawn as sizing claims.

### 7.3 Pilot and registered test

| | Pilot (Core) | Registered test (Extension) |
|---|---|---|
| Purpose | Feasibility: the reset, the logging, the reading of the table | One confirmatory result on public observations |
| Data | Development seeds; no obligation to reach any n | Fresh seeds, untouched by the pilot; n fixed in advance |
| Analysis | Descriptive; ambiguity retained explicitly | Analysis 1 as the single planned test; analyses 2 to 4 secondary |
| Assurance | Verification of the public log. Any number reported from the pilot is a development number and falls under RI 6: two regenerations and an independent recomputation | RI 6 in full, and the six steps of RI 9 in order |
| Effort after acceptance | 3 days [A] | Not measured. The first figure of 1.5 days was obtained by subtraction |

**Release of the registered test** (baseline note, adopted; paper 2, section 8). All four conditions must hold. None is certified by the work on paper (independent review).

1. T15 is accepted (met on 31 December 2026), the serial order and the freeze are agreed, and an implementation approval and a study approval are in place [S, T15 2639–2642]. All but the first part is missing.
2. The pilot has established an independent, legal, public reset at the handles, an unchanged initial law, legal continuations, complete logging and a failure treatment fixed in advance. A pilot on SPP and on pulls alone does not exercise the path failed pull, shake, pull, on which the whole effect lives. That branch needs its own check: for example an engineering validation that is masked, reports only legality and completeness of the log, and passes no opening count to the sizing. Independence of episodes and stability of the probabilities rest on design and provenance; a small pilot cannot prove that a hidden law is unchanged. The purpose of a synthetic fixture is decided separately, since sampling from the formula under test mainly checks the implementation.
3. The research question, the smallest effect worth detecting, the attainable power, seeds, assignment, failure policy, primary analysis and reporting rules are frozen before final data, with development, validation and final data separate, and any design selection, technical validation and nuisance sizing on a named split. For release, power is given as an envelope over a justified range of j, p, r and failure rates. Power at one point is an illustration and does not meet this condition. A favourable pilot result is never a criterion for going on.
4. A measured forecast covers the remaining Core work, the final collection, the raw evidence, two regenerations, review and the independent audit, all before the freeze. A registered sample is never trimmed to fit the calendar.

**Before either.** The public reset contract: a legal, public start at the handles that preserves the initial law; every legal call after a failure; no reset that depends on the hidden condition; access failures counted. If the backend cannot provide it, the work stops at the contract and a labelled analytical example. A synthetic fixture is a separate option that needs its own approval and is labelled as such (O7). The record's regression row for a jammed door is a particular damaged model and is not this experiment.

**Predictions in advance** [G]. Supplied predictions are frozen before collection. Fitted predictions are frozen after training and before the held-out outcomes. A model for deployment is selected on separate data, never on the evaluation set.

### 7.4 What each controller sees (Core)

The Research Guide asks that the information available to each controller be stated [G]. The table is to be completed from the code and documents of T15, including whether counters and predictions are available publicly.

| Controller or arm | Known now |
|---|---|
| BoxPush controller | Recovery follows a fixed program; the language model's advice is only logged [G] |
| The advisory baseline of Wedge | Its failure count reads the hidden state [G] |
| Learners of T13 to T15 | Read privileged learning records [S, T15 9.2] |
| Planner, executor | To be completed [U] |
| Evaluator | The true model and state, for evaluation only [S] |

Whether equal public observations for every controller are expected of T15's reported arms, or of new experiments only, is SQ9.

### 7.5 The general observation-only fit (Deferred)

The design of the first draft remains, with two corrections (first review).

- **The objective.** The update (a + U)/(a + b + N) is T8's value rule. With hidden trajectories and expected counts it is the M-step for the mode under Beta(a + 1, b + 1), given an exact E-step. The quantity that never decreases is the likelihood times θ^a(1 − θ)^b, and it must be named. Under Beta(a, b) the corresponding claim of the first draft is false: with a = b = 1, one success and a start at 0.9, the update moves to ⅔ and the log-likelihood falls [X].
- **Episodes of probability zero.** A structural zero may be the central result of a misspecified model. Such episodes are kept and distinguished from numerical underflow. They are not excluded from every fit.

---

## 8. T17B: competing explanations, identifiability and informative tests

### 8.1 Retaining more than one explanation [G]

For two point hypotheses tested separately there are four outcomes: both retained, either one alone, neither. "Neither" may indicate an intermediate effect, a defect of observation or a wrong model. A tied family nested in a free one is not its complement: the tie, and a margin null of the form r − w ≥ δ, are separate questions. The whole set is reported even when the executive needs one model.

**What one test cannot report** (baseline note). The single registered test of 7.2 has two outcomes and never assesses the worsening model, so it cannot produce the four reports. They need two separately specified assessments with a stated error criterion. Paper 2, section 5, gives them for the two tabulated models: exact binomial assessments on PSP's second-pull openings, each at level α, with the criterion that a true model is missing from the retained set with probability at most α. With 20 PSP episodes the usual report under either tabulated model is the correct single model (probability 0.73 and 0.78); "both" is the most frequent report only under an intermediate truth (0.58). "Neither" is first possible at n = 54 and 55, is impossible at 56 and 57, and is possible at every n from 58 on (the follow-up check completes this beyond the tabulated sizes); at n = 62 it has probability 0.225 under the intermediate truth and about 0.007 under either tabulated model [X: R2]. (Two earlier statements on the usual report at 20 and on the first appearance of "neither" were wrong and are corrected here; independent review.) The criterion gives no guarantee when both models are wrong, does not cover a family that includes the primary test, and needs a fixed, independent PSP sample: episodes that an adaptive chooser happened to produce do not qualify. With j, p and r unknown the second assessment is a margin hypothesis, and its design is open. The step of opening and both predicted rates are kept. Estimation and model selection are reported separately.

### 8.2 Identifiability on the door problem (Core, on paper)

- SPP cannot separate the two hypotheses. PSP alone cannot identify w. The pair can.
- Of the eight scripts of length three, only PSP is informative.
- **A second explanation that these scripts cannot separate** (first review). A model with a public flag "a pull has failed since the reset", together with the public history, can predict as the latent wedge does. Rejecting a shared rate identifies a contrast inside the declared family. It does not show discovery of a uniquely named hidden predicate. The flag alone need not summarise the belief after arbitrary actions.

### 8.3 Choosing informative tests (Core, on paper; the run is Deferred)

Under the added assumption that the wedge persists and each shake clears it independently [A], the information from a pull, k shakes and a pull is [X]:

| k | Nats per episode, worsening true | Expected actions | Nats per action | Nats per action, unchanged true |
|---|---|---|---|---|
| 1 (PSP) | 0.282 | 2.10 | 0.134 | 0.158 |
| 2 | 0.458 | 2.65 | 0.173 | 0.161 |
| 3 | 0.490 | 3.20 | 0.153 | 0.124 |
| 4 | 0.446 | 3.75 | 0.119 | 0.090 |

Two shakes give the highest rate in this family. Over scripts of up to four actions, the fixed script with two shakes loses nothing of the best rate if worsening is true and 4.15 percent if not, so against that script adaptive selection has little to add in rate; PSP itself is 22 percent below the best rate under worsening. No general limit on the value of adaptation follows: the menu, the costs, the horizon and the objective all matter. It is not worthless: in a two-episode example with equal prior odds, the best adaptive rule names the wrong model with probability 0.2546, against 0.2594 for the best fixed pair [X: R4; independent review]. With j, p and r unknown, the design is the Research Guide's pair. Equal shares are the best on the coarser grids first examined. On a grid of hundredths the best share of SPP is 0.52 per episode and 0.51 per action, the latter better than equal shares by 0.046 percent; the follow-up check locates the continuous optima numerically near 0.519 and 0.511 (paper 3, sections 3 and 4). Earlier budgets of 60, 110 and 470 actions are withdrawn; the rates give drift scales of about 27 to 29, 60 to 71 and 261 to 307 actions, and a drift scale is not an expected stopping time.

Any later run gives random choice, the fixed pair, the information-based rule and a language model the same legal menu, cost and stopping budget, and names the menu with every ratio. The retained set of 8.1 is not the endpoint for an adaptive chooser, which may never generate a PSP episode: either a separate PSP sample of fixed size assesses the predictions, or a sequentially valid procedure declared in advance does (paper 3, section 6).

### 8.4 Does the diagnosis matter for a decision?

With the plain task "open the door" and the choice between SPP and PSP, SPP is better under both hypotheses, so the diagnosis is worth nothing for that choice (the limitation to this pair is a correction of the baseline note). By calculation the same holds over every script of up to four actions: the best script, shakes first and then pulls, is the same under both hypotheses [X, paper 3, 5.1]. It is not shown for longer scripts. That case is kept as a zero-value control. With an illustrative cost λ for each shake, SPP minus PSP is 0.3015 − 0.45λ under worsening and 0.0315 − 0.45λ otherwise, so the better script depends on the regime for λ between 0.07 and 0.67 [X, first review]. This is an illustration and not the registered reward. A real later task must be fixed before any claim of decision value (SQ3).

### 8.5 Deferred

The run that compares test-selection rules; tests suggested by the language model (live); the separability map of the first draft, whose exact comparison holds for fixed parameters and legal histories only.

---

## 9. Rules common to every new experiment

| Topic | Rule |
|---|---|
| Estimand first | The unit and the population are named before the size. T15's registered procedure resamples units inside fixed starts [S, T15 1370–1385]. A new population of generated mechanisms may resample whole mechanisms |
| Independence | Independent starts where possible. Shared streams, shared base mechanisms and shared seeds are clusters and are analysed as such |
| Pairing | Arms are paired on the unit. A paired risk difference gets a paired interval |
| A minimum of discordant pairs | T15 requires ten for a binary endpoint [S, T15 1636]. It is not carried over silently: it lowers power (for 40 pairs, each discordant with probability 0.30 and all discordance one way, from 0.991 to 0.804 [X]). If adopted it is in the registration and in the sizing (O11) |
| A zero-event bound | 1 − 0.05^(1/n) is 0.99 percent at 300 independent units and 2.95 percent at 100. It needs independent units. At a true rate of 0.5 percent, 300 clean units occur with probability 0.22, so it is a consistency check. Initial-model controls do not validate protection after an acquisition |
| Multiplicity | One named family for each study. Two families at 0.05 give an upper bound of 0.10 for the two together; the joint rate is not necessarily 0.10 |
| No difference | Shown only with equivalence bounds fixed in advance. Non-significance leaves uncertainty |
| Data separation | Development, selection and final evaluation data are distinct. Final seeds are drawn after every rule is frozen |
| Failures | A registered run recovers from its last authenticated checkpoint with the same inputs. A failed or informative result is never redrawn or replaced. An unrecoverable failure is kept, with a treatment fixed in advance |
| Reproducibility | RI 6 applies to every newly reported result, whether registered, descriptive or from a pilot: committed inputs and versions, fixed seeds, recorded budgets, a result file that regenerates byte for byte twice before it is reported, and every reported number recomputed once independently from the committed files. Citing a number that the record already holds, verified, creates no new result file. For a run on final-evaluation data the six steps of RI 9 apply in order, with raw outputs committed before any evaluation reads them. A relaxation of any rule needs a decision of the project owner that names the rule (O15); none is assumed. An earlier version assumed the full checks for registered results only; that was wrong (baseline note) |

---

## 10. Computationally efficient validation and experimental strategy

The rule of this section: the cheapest evidence that can answer a question is used first, and no cost is assumed that has not been measured.

| Stage | Items of this plan |
|---|---|
| No data | The theory of section 4; the door mathematics; the trigger definition |
| A | A1 to A5; the door pilot; the trigger replay; the wildcard census; the coordinated-edit search |
| B | For the Conditional study: eligibility, cost and variance on a validation bank, before any size is fixed. For the door: any design selection, technical validation and nuisance sizing, on a named split kept apart from final evaluation (7.3) |
| C | The registered door test; the Conditional study |
| D | None before submission |

Four kinds of assurance are kept apart: an independent replication on new seeds; a deterministic regeneration from the same seeds; an independent recomputation of the analysis; and engineering tests. Only the first adds an independent sample. RI 6 is kept in full for every newly reported result, registered, descriptive or pilot (section 9). Cheaper alternatives considered in the first draft are not proposed.

### 10.1 Researcher-days

The figures of the reply as reconciled by the second review. All are planning assumptions [A]. No new work has been timed and no second reviewer is confirmed.

| Task | Before acceptance, on paper | Core, after acceptance | Extension, added |
|---|---|---|---|
| Theory (section 4) | 4 | 0 | 0 |
| T14 table and two traces (A1 to A3) | 0 | 3 | 0 |
| The 25 unrecovered cases (A4) | 0 | 3 | 1, the coordinated-edit search |
| Door | 1 | 3, contract and pilot | 1.5, the registered test |
| Test selection on paper | 1 | 0 | 0 |
| Trigger | 1, the definition | 0 | 3.5, the replay |
| Wildcard | 0 | 0, definitions only | 1.5, the census |
| Information-access table | 0 | 1 | 0 |
| Factor check (A5) | 0 | 0.5 | 0 |
| Independent review | 0 | 2 | — |
| T15 synthesis and reconciliation | 0 | 1 | — |
| **Total** | **7** | **13.5** | **7.5** |

The seven early days were authorised on 28 December [O] and are delivered as papers 1 to 5. Seven days is a budget estimate for the delivered work; it measures neither elapsed time nor the human work performed. The independent review supplied a separate recomputation of most of the numbers and a first reading of the proofs; the follow-up check confirmed the three numbers that had one implementation. Outstanding: the named human reader, if the project owner requires one (O2). Outstanding paper work takes time from the Core.

**Effort re-checked under the corrected integrity scope** [A]. The 13.5 days assumed the full reproducibility checks for registered results only. The Core produces new reported tables from stored evidence (A1 to A5) and from the pilot. Each is a result file under RI 6: a deterministic script, two regenerations, and an independent recomputation of its numbers. The estimate is 1 to 2 further days for this, so 14.5 to 15.5 in all. Nothing has been timed. The independent review finds the addition correct and the increment unquantified. RI 6 justifies revisiting the base; but the pilot's 3 days already held some verification and the review item already held 2 days, so part of the increment may be counted twice. In the other direction, reconstructing missing histories, an independent analysis and a separate reviewer could cost more. The range has no measured coverage. With 15 weekdays the margin lies between −0.5 and +0.5 days. With 14 the Core is short by 0.5 to 1.5 days unless an item yields.

**How the forecast at acceptance is made** (independent review, adopted). For each deliverable, previously verified facts that are only cited are separated from new output. Time and a responsible person are assigned to the input audit, the reconstruction, the creation of the result, the two regenerations, the independent recomputation, the resolution of discrepancies and the writing. Only work beyond the existing review and pilot time is added. Researcher-days and calendar dependencies are both counted; two people do not halve elapsed time where tasks depend on each other. If a fallback does not fit, the pilot, the extensions and the lower-priority new tables are dropped before any required verification is reduced, and missing evidence stays a documented gap.

The 1.5 days for the registered door test are the difference between the second review's full door study and its pilot. They were obtained by subtraction and are not a measurement. A measured forecast is the fourth release condition of 7.3.

The Conditional study: 7 / 10 / 14 days as a provisional scale, taken from the revised draft's estimate for a larger design.

### 10.2 Machine time for the Core and the Extensions

Small. None of it is measured; the estimates are assumptions from the anchors shown [A].

| Item | Estimate | Basis |
|---|---|---|
| Table and traces | Under 0.5 hours | Open-loop units took 0.08 to 0.34 seconds each [S, IMPL 7643] |
| The 25 cases on stored prefixes | 0.3 to 1.5 hours | No solver is needed for a structural diagnostic |
| Factor check | None | It reads existing tables |
| Door pilot and registered test | Not measured | At the Research Guide's values, 246 to 1,332 resets for the two-script test (w = 0.1 to 0.4) and 664 to 1,520 for the three-script design (w = 0.1 to 0.3), depending on the size selected; three passes for a registered test, and the pilot in addition. The cost of a reset, of logging and of failure handling has not been timed. |
| Trigger replay | 0.2 to 2 hours | Reads stored logs |

No live request is in the Core or in any Extension.

### 10.3 The Conditional study

**Counts** [X, second review].

| Design | Unit-arms a pass | Three passes |
|---|---|---|
| 300 primary pairs × 11 arms | 3,300 | 9,900 |
| 1,100 units × 11 arms | 12,100 | 36,300 |
| 1,100 units × 20 arms, all factors crossed | 22,000 | 66,000 |
| The revised draft's 1,250 units × 12 arms, withdrawn | 15,000 | 45,000 |

The 300 pairs are inside the 1,100 when only the allocation changes from repeated streams to independent starts. That swap can change generation cost, cache sharing and the eligibility rate.

**Time, for 12,100 unit-arms a pass** [X]. These are sensitivities. They are not forecasts and not approval ceilings.

| Component | A pass | Three passes |
|---|---|---|
| Structural search and family comparison, no solver | 0.27 to 1.14 worker-hours | 0.8 to 3.4 |
| One solve for each unit-arm, at 19.9 seconds for 32 | 2.09 hours | 6.27 |
| Three solves each | 6.27 | 18.8 |
| Ten solves each | 20.9 | 62.7 |

Generation, duplicate checks, evaluation episodes, auditing and assembly are additional.

**Consequence.** A structural endpoint on fixed streams needs no new policy for every look. If planning value is wanted, it is computed on a smaller panel chosen independently in advance, or the study reports no planning claim.

### 10.4 What the record can and cannot anchor

| Figure | Reading |
|---|---|
| 6,621 verified policies for 2,240 unit-arms [S, IMPL 9170] | A count of distinct policies. It is not a count of solver calls |
| Solver cost of the validation run | Not known: "How often the solver needed a second attempt was not kept, nor its number of solves and its time" [S, IMPL 8774–8776] |
| "At most 106,349 solves" for 11,063 unit-arms [S, IMPL 9014–9017] | T15's own maximum for its own design. A scenario for a new study, not its limit |
| 3.7 GiB to assemble 2,240 unit-arms [S, IMPL 9161] | One historical workload. A larger study needs an assembly path with bounded memory |
| 1.3 GiB for each worker | A target from the first draft, not a measurement. Three such workers and 4 GiB for Julia leave about 0.1 GiB of 8 |
| 4,000,000 KiB for each worker | An address-space cap, not resident memory, and not an approval for a new configuration |

Before any commitment: a count from the actual design, a measurement on new development cases, a bounded assembly path, independent checks and a forecast of elapsed time.

### 10.5 Episodes

T15's validation run has 3,897,600 episodes: 2,240 unit-arms × (640 learning + 600 before the horizon + 500 at the horizon) [S, T15 1320–1326, 1783–1785; IMPL 9170]. An earlier working figure of about 2.89 million is not exact. The verified total is used, with screening counted apart. (The final run has 17,837,780 episodes: IMPL, "T15, S9e".)

---

## 11. Calendar

### 11.1 Weekdays available [X]

| First working day | By 17 January | By 23 January | By 31 January |
|---|---|---|---|
| Monday 11 January | 5 | 10 | 15 |
| Tuesday 12 January | 4 | 9 | 14 |
| Monday 18 January | 0 | 5 | 10 |

These are scenarios. T15 was accepted on 31 December 2026, so its completion no longer limits the start; what remains is an accepted ADR and the project owner's decision to begin. What each number of weekdays holds on one stream, against the Core at 14.5 to 15.5 days:

| Weekdays before the freeze | Margin against the full Core | Consequence |
|---|---|---|
| 15 | −0.5 to +0.5 days | The full Core is borderline. With the door extension at its assumed 1.5 days, the shortfall is 1 to 2 days |
| 14 | −1.5 to −0.5 | The scope is reduced unless a measured forecast improves |
| 10 | −5.5 to −4.5 | The ten-day fallback of 11.3; the door stays on paper. Its items already sum to 10 days before any added assurance work |
| 5 | −10.5 to −9.5 | The five-day fallback: the T15 account, two trace summaries where available, gaps and verification. It has no itemised cost |

Against the re-estimate, neither a start on 11 January nor one on 12 January holds the full Core with a margin. Under the recorded freeze of 17 to 23 January, a start on 11 January gives 5 to 10 weekdays. Unfinished paper work, writing in January, approval delays and non-working days come out of whatever margin there is.

### 11.2 Three decisions the calendar depends on

| Decision | Content |
|---|---|
| The freeze (O3, SQ2) | 31 January replaces the recorded 17 to 23 January. It needs agreement |
| The order of phases (O4) | The Core runs door work beside T16 work. Calling it a discussion package does not authorise T17 during T16. Either one serial package is approved, or the phases close in sequence with a decision about any return to T16, or the door stays on paper until its phase |
| When scope is fixed (O5) | At T15's acceptance, which has now taken place. 24 January is a check of capacity only |

### 11.3 Fallbacks, fixed now

| Days available | Protected |
|---|---|
| 10 | T15 synthesis 1; table and traces 3; classification 3; factor check 0.5; an abbreviated access table 0.5; review 2. The door stays as mathematics on paper |
| 5 | The T15 account, two trace summaries and their verification, with incomplete reconstruction marked |

Neither fallback has been repriced under RI 6 for every reported table (independent review). The ten-day list sums to exactly ten days at the scope of the first estimate, so with the added checks something in it yields. What yields is a lower-priority new table, never a required verification; which one is decided with the forecast of 10.1 (O5).

A study already registered loses no arm, endpoint or sample to fit. It may stop by its registered operational rules, and the shortfall is reported.

### 11.4 February

1 to 7, the complete draft. 8 to 14, supervisory reading. 15 to 25, revision and citation checks. 26 to 28, submission. No time is borrowed from February by default. Chapters that do not depend on T16 or T17 are written first. T18, T19 and a further domain stay conditional.

---

## 12. Alignment with the Research Guide

| Part | Subject [G] | In this plan | Tier |
|---|---|---|---|
| T15 synthesis | Completion of T15 | Precondition, met on 31 December 2026; T15 synthesis | Core |
| T15 synthesis | The strongest baseline is kept; comparisons by threshold stand apart from the primary test; false changes, speed and reliability are shown | T15's outputs; A5 by factor | Core |
| T15 synthesis | Where the return improves, by group of starts; defects outside the repair language apart | T15 synthesis, both strata | Core |
| T15 synthesis | The cost of learning, with the return accumulated during training and intervals that respect repeated runs | From T15's fields where they exist. When the plan was written, no cumulative training return was named in T15's ADR. The final record holds the undiscounted return of the learning episodes as a descriptive analysis (A.21). The validation's solver cost was lost. Gaps are recorded, not filled | Core, partial |
| T16A | The T14 table and the trace | A1, A2 | Core |
| T16A | The 23 of 25 unrecovered cases, replayed with reversal allowed, then new cases | A4 answers feasibility questions on stored prefixes: which edits were available and what their evidence was. It is not an executed replay in which reversal is allowed. That replay, and new cases, are deferred | Core for A4; Deferred for the replay and new cases |
| T16A | A bound on the risk for an acquired structure | Section 4; paper 1 | Core, on paper; written, independently reviewed once and corrected |
| T16A | Starting models that are correct, that have a single error, and that have interacting errors; three kinds of defect | 3.4 | Conditional |
| T16A | One decision varied at a time; FIRST, SAME, FRESH; equal budgets | 3.4 | Conditional |
| T16A | A separate test with changing dynamics | 3.5 | Deferred |
| T16B | The edit that covers all values of an argument; new omissions | Section 5 | Core definition; rest later |
| T16C | P1: three calling policies; a trigger from observable evidence; marginal value | 6.2, 6.3, 6.4; paper 4 | Core definition; Extension replay; Deferred comparison |
| T16C | The separate contribution of the language model: H1 with S1h and with S1; its proposals followed up to deployment and to the action that results | 6.1 from T15's outputs; the next action only if it was stored [U] | Core for the contrasts; the trace of proposals belongs to the replay, an Extension |
| T16C | The information available to each controller | 7.4 | Core |
| T16C | The effect of evidence separated from the effect of a hint | 6.4 | Deferred, live |
| T17A | The door: predictions in advance, held-out evaluation, both explanations kept when both fit | Sections 7 and 8; paper 2 | Core pilot; the registered test is the first conditional extension |
| T17B | Tests proposed by a language model against random and most informative tests; later return | 8.3, 8.4; paper 3 | On paper; run Deferred |
| Later | P2: timing, retention, decision value | Deferred, in line with the Research Guide. The record's equal mean return is noted in 1.3 | Deferred |
| Later | P3: value of computation | — | Deferred |
| Later | A second domain, depending on the outcome of the central comparison | Conditional. The roadmap does not ban more than one domain [S, ROADMAP 299, 318–319] | Deferred |
| Outside | The economics of acquiring a model; integration across repositories | Outside | — |

A more detailed matrix of 59 requirements is part of the unpublished revised draft.

---

## 13. Agreements, corrections and open disagreements

This section keeps the record of what was corrected and why. Version numbers refer to the working versions of this plan and of the papers; only the present edition is published.

### 13.1 Positions shared by the plan and the reviews

Where a position is a recommendation, the decision stays with the project owner (section 14).

1. The Core should be the planning baseline. 2R should not be a commitment.
2. Scope should be fixed at T15's acceptance, and question SQ1 should be asked early.
3. The door pilot comes before any new stopping comparison and before selective invocation.
4. Result C is the main theoretical target, as a bound over routes. Result A is T15's. Result B holds with the joint-limit and touched-factor conditions. Result D is valid for one label under predictable and distinguishable trials.
5. The stuck-unit analysis separates four edits and treats the score as an obstacle distinct from the language.
6. The factor check is done first, on the injected stratum's relapse tables.
7. A stopping study, if any, uses block O, matched arms, the two-error class C2, strict references and independent starts, with one protected contrast.
8. Q is a wildcard deletion; its price and its route under T15's rule are as in 5.2.
9. A public trigger must be reproducible from public history. A replay is a feasibility analysis.
10. The exact one-sided door test is valid for its composite null. The fitted comparison is secondary.
11. No numerical result is in dispute. The independent review recomputed most figures of the papers. They agree to the precision claimed, apart from the labels and roundings listed in paper 5, section 6. Section 3 of paper 5 says which comparisons were made. The second script checks selected figures of the independent review (paper 5, sections 7 and 8). The three items that had one implementation were confirmed by the follow-up check.

### 13.2 Corrections to the working documents

**Mathematics.**

| # | Earlier statement | Correction |
|---|---|---|
| 1 | Revised draft: 18 like outcomes pass at factor 19 | 19; the comparison is strict; the prior must be read |
| 2 | Revised draft: Statement 1 possibly new | T15 states it (4.1); the support condition added |
| 3 | Revised draft: "correct" covers over-general heads | Five objects (1.4); closure needs a joint limit (4.2) |
| 4 | Reply: closure sketch on the full likelihood | Bridge through touched factors (4.2) |
| 5 | Revised draft: one threshold for an epoch | A share for every route; exits that bypass tests; combined level 0.02 (4.3) |
| 6 | Revised draft: segment restarts unlimited | At most 12 looks; still no spending rule |
| 7 | Revised draft: the 59-trial rule "is this test" | The count only; the procedure differs (4.4) |
| 8 | Revised draft: an unused label "is removed after" n trials; "a tombstone stops the cycle" | First eligible after n; cycling needs its own rule |
| 9 | Revised draft: one symbol ε on two scales | The gap δ throughout (4.4) |
| 10 | Reply: ε-separation of the truth links the two objects | Not sufficient; counterexample (4.5) |
| 11 | Revised draft: pool dilution for Q; Q over positive effects | 5.2 |
| 12 | Revised draft: without Q the proportion is zero by construction | Four of eight; two endpoints |
| 13 | Revised draft: layer-2 size "roughly 100"; "exact calculation"; three outcomes; hash before the first episode | 7.2, 7.3, 8.1 |
| 14 | Revised draft: budgets of 60, 110, 470 actions | Withdrawn (8.3) |
| 15 | First draft: the update is a posterior mode, so the objective never decreases | True for Beta(a + 1, b + 1); objective named (7.5) |
| 16 | Revised draft: power 0.83, 0.87, 0.9 without a model of disagreement | The tables of 3.4 |
| 17 | Revised draft: 299 units treated as independent | Section 9 |

**Design and record.**

| # | Earlier statement | Correction |
|---|---|---|
| 18 | Revised draft: candidates from "each active change with its dependents" | Wrong edit in the stuck units; four questions (A4) |
| 19 | Revised draft: FRESH in block E | Confounded with thresholds; matched schedule (3.5) |
| 20 | Revised draft: the "charged" accounting; checkpoint values as training return | Withdrawn; renamed |
| 21 | Revised draft: the two-error class C2 yields early | It stays |
| 22 | Revised draft: the trigger may read the learner's records; the sufficiency gate; "useful" means confirmed | 6.2, 6.3 |
| 23 | Revised draft: selection on the held-out set | Separate data |
| 24 | Revised draft: H1 against S1 not registered | Named in T15, 15.4 |
| 25 | Revised draft: resampling of starts attributed to T15 | T15 resamples units in fixed starts |
| 26 | Revised draft: the project owner decided against more than one domain | The row records a tension, not a ban |
| 27 | Revised draft: two streams; "one day spare"; freeze not flagged | Sections 10 and 11 |
| 28 | Reply: factor check on the forty generated models | They are correct starts; use the injected stratum (A5) |
| 29 | Reply: 6,621 policies as a solve count; the maximum as an approval ceiling | 10.4 |
| 30 | Reply: carry over the ten-discordance rule | Not silently (section 9) |
| 31 | First review: L and LS as controls; the door after a T16 experiment; uncosted scope; the "independence" reading | Withdrawn by the second review |

### 13.3 Points that were disputed, and how they stand

None concerns a number or a proof. The positions are those recorded in version 1; the last column gives the disposition after the baseline note and the project owner's decision of 28 December.

| # | Point | Position of the draft plan | Position of the reviews | Disposition |
|---|---|---|---|---|
| 1 | The first Extension | The registered door test: about 1.5 days, and the only confirmatory result that can fit | The trigger replay ahead of a registered door study, with the warning that the 1.5 unassigned days are not a guarantee | Decided by the project owner: the registered door test is the first conditional extension, if the four conditions of 7.3 hold. The reviews place the replay next (O6) |
| 2 | Size of a registered door test | 200 for each script, because episodes were thought cheap and the backend's worsening may be milder than the example | 125 reaches 90.75 percent at the example. A pilot has no obligation to reach any size | No default size. It is selected before final data against a scientifically meaningful alternative; neither 125 nor 200 is a minimum (7.2). The recommendation of 200 is withdrawn (O7) |
| 3 | The form of approval for work across phases | First one named phase; later accepted that a name authorises nothing | An explicit serial approval, or sequential closures | Open (O4). The door stays on paper until it is authorised |
| 4 | The breadth of the T16C claim | The same-rule contrasts support a claim about proposal sources | The same. A claim about combining verification with reasoning needs further controls, among them a comparator with the language model alone | The same-rule comparison is limited to a claim about proposal sources. A language-model proposal that is verified statistically is still a mixed method (O13) |
| 5 | The effect a stopping comparison should detect | 300 independent pairs suffice for 15 points | The same number. At a strict factor the effect worth detecting may be 5 points or fewer | Open until A5: the relevant endpoint, plausible marginal rates and the feasible disagreement decide the size (3.4; O11) |
| 6 | Independent starts | Preferred | Preferred where the population allows. They may change the target population and the cost; a finite menu needs inference over fixed starts | Independent mechanisms where they are available. Otherwise the finite population is defined and repeated streams are accounted for (O11) |
| 7 | Which document governs | This plan, once approved | First a corrected decision draft of the second review; later this plan with its corrections, and the earlier documents for provenance | This plan is the single baseline proposed; the formal decision is O16 |
| 8 | A model-mediated trigger | Admissible as a narrower, labelled object for T15's learner | Excluded from any public claim | Agreed: it is a separate, privileged diagnostic only, and the public trigger is primary (6.2; SQ5, O13) |

### 13.4 Changes from version 1 to version 2

| # | Where | Version 1 | Version 2 | Source |
|---|---|---|---|---|
| 1 | Header, 0, 14 | Baseline and paper work awaiting decision | The project owner's decisions of 28 December recorded: the Core as baseline and priority order; the door test as first conditional extension; the work on paper authorised and delivered | Owner |
| 2 | 0, 11.1 | The Core "fits only if work can start on 11 January" | 12 January gives 14 weekdays; a table of what each number of weekdays holds; the recorded-freeze case stated | Baseline note |
| 3 | 0, 7.3, 10.1 | The door test as "about 1.5 days" | Conditional on four release conditions; the 1.5 days were a subtraction and not a measurement | Baseline note |
| 4 | 0, 8.1 | Outcomes of the registered test "reported as a retained set" | One test cannot give four reports; two separately specified assessments with an error criterion | Baseline note; paper 2 |
| 5 | 3.4 | Power for 5 points at one disagreement rate | Sensitivity to the disagreement rate; the feasible range from the marginal rates | Baseline note |
| 6 | 4.2 | The boundary result as "the formal reason the 23 units cannot simplify" | Deleted. The record's direct reason; nothing proves permanent inability to recover | Baseline note |
| 7 | 4.3 | "Sum over routes" | Late registration: the bound at each route's own registration time, then averaged back; a full proof and a second one | Baseline note; paper 1 |
| 8 | 4.3 | Exits listed in general | The exits of T15's look named; R2 and W identified as open; a guarantee is not an authorisation | Paper 1; baseline note |
| 9 | 4.4 | Predictable trials | Predictable and distinguishable trials | Baseline note |
| 10 | 6.2 | A model-mediated trigger admissible if labelled | A privileged diagnostic only; four levels; the leaking counter; the observer-public candidate; the audit over the whole path | Baseline note; paper 4 |
| 11 | 6.3 | "A replay cannot show saved return" | A replay that changes a later decision cannot establish return or savings; what it can report exactly | Baseline note; paper 4 |
| 12 | 7.2 | "Four common rates", unnamed | Listed, with the sizes | Baseline note |
| 13 | 7.2, O7 | n = 200 recommended | No default; alternatives; the column for n = 320; the blind region's dependence on j and p | Baseline note; paper 2 |
| 14 | 7.3, 9, 10, O15 | Full reproducibility checks for registered results only | RI 6 for every newly reported result; RI 9 for final data; a relaxation only by an owner decision that names the rule | Baseline note |
| 15 | 8.4 | Zero decision value stated generally | Limited to SPP against PSP; extended by calculation to scripts of up to four actions | Baseline note; paper 3 |
| 16 | 9 | Two families at 0.05 "are 0.10 together" | An upper bound of 0.10 | Baseline note |
| 17 | 10.1, 11.1 | The Core at 13.5 days | 14.5 to 15.5 under the corrected integrity scope [A]; not covered by the baseline note | Revision |
| 18 | 12, row 11 | A4 presented as if it were the replay of the 23 that the Research Guide describes | A4 is a feasibility analysis on stored prefixes; the executed replay is deferred | Baseline note |
| 19 | 13.1, item 11 | "Each reviewer has reproduced the other's calculations" | Limited to the figures actually reproduced | Baseline note |
| 20 | 13.3 | Eight points open | Dispositions added | Baseline note; owner |
| 21 | 16 | A citation for the exact test to be added | Fisher (1935); the wording on Arnold and others corrected; new references listed | Baseline note |

### 13.5 The independent review of 28 December, and the changes in version 3

The independent review covered the five papers and version 2 of this plan. It recommended that the Core be kept as the order of work and that the papers be corrected before the plan was treated as the scientific baseline. Its findings were verified before they were applied: the corrections that rest on T15's text against the record, and its principal numbers with a second script that shares no code with the first (paper 5, sections 7 to 9, which name what was checked). **All were accepted. None is disputed.**

One correction is applied with a remark, which the review shares. The three diagnostics named by the Research Guide do not collapse into one public form. But public versions of two of them have so far been given only as proxies from a separate public search, which would be new implementation. So the Core keeps the one inexpensive rule, and the question of scope is open (6.2, SQ5).

**Errors the review found.** Each is corrected in the paper named and, where it also stood in this plan, here.

| # | Error | Where it stood | Correction |
|---:|---|---|---|
| 1 | Proposition B3 stated without the condition that the head contradicts no record | Paper 1 | Condition added (4.2) |
| 2 | T15's property P5 paraphrased as dropping records blind to their outcome | Paper 1 | Quoted from T15: if a draw may be unrecorded, no crossing is evaluated in that unit from then on |
| 3 | After a class-B fault "nothing leaves" | Paper 1 | R1 and forced repair continue (4.3) |
| 4 | The reverse test counted once for each change | Paper 1; plan 4.3 | Counted for each pair of a change and a segment; the bound min(1, α_acq + 0.05 × E[N]), with N counted over the same risk period as the event |
| 5 | (1 − θ)^59 presented as the probability of permanence; the null of a replacement test tied to the deployed head | Paper 1 | The chance of one prespecified clean sequence only; the null concerns the prespecified, distinguishable trials of the restored reference document and is fixed at registration |
| 6 | An impossibility claim for the removal test; "minimal under any menu"; a counterexample that did not separate | Paper 1 | A statement uniform in the rate, about a test that removes a label of rate 0 with substantial probability; minimality for the declared menu; a clean counterexample supplied by the review |
| 7 | Corollary C′ called a second proof of Result C | Paper 1; plan 4.3 | Limited to entries that share a null; Proposition C″, supplied by the review, is the second proof |
| 8 | Failure coding "costs power in proportion to the failure rate" | Paper 2 | The gap is (1 − q)(a − B) − q (7.2) |
| 9 | Estimating e instead of thinning "would lose the exact level" | Paper 2 | A valid test from three exact bounds exists |
| 10 | "With 20 PSP episodes the usual report is both"; "neither" from about 62 | Paper 2; plan 8.1 | The correct single model is usual at 20; "neither" is possible from 54 |
| 11 | The pilot presented as able to establish the reset contract | Paper 2; plan 7.2, 7.3 | It omits the path failed pull, shake, pull; a separate check; no release condition is met |
| 12 | The door problem "cannot show the value of adapting" | Paper 3 | Not zero; small in rate against PSSP; no general limit on adaptation (8.3) |
| 13 | The retained set as the endpoint for adaptive choosers | Paper 3 | A fixed evaluation sample or a sequential procedure (8.3) |
| 14 | The equal split called the best design without qualification | Paper 3 | Best on the coarser grids only; on hundredths, 0.52 per episode and 0.51 per action; no exact continuous optimum is established |
| 15 | The three diagnostics necessarily collapse into one public form | Paper 4; plan 6.2 | Not a necessity; public proxies. The converse, that no public form can exist, is not claimed either (6.2) |
| 16 | Replay: an omitted call is harmless if none of its entries crossed; three classes | Paper 4; plan 6.3 | A projection that commutes with every update from the first omitted call on; four disjoint classes assigned by evidence (6.3) |
| 17 | A confidence bound inside the public trigger; the gate called a necessary condition | Paper 4 | A threshold labelled a heuristic; a conservative rule |
| 18 | An output column labelled 0.77 for the rate 0.765; "at most 0.00791" | Paper 5; plan 7.2 | Errata; the maxima to nine decimals |

**What the review confirmed.** The late-registration argument of Result C; Corollary C′ for a common null; the validity of the door test under the stated sampling model; the tables of paper 5 that it recomputed (paper 5, section 3); the four levels of publicness and the leak examples.

**Changes in this plan, version 2 to version 3.**

| # | Where | Version 2 | Version 3 |
|---:|---|---|---|
| 1 | Status | The papers unreviewed; every new number attributed to the first script | The review recorded; the claim limited to numbers tagged [X] |
| 2 | 0, 10.1, 11.1, 11.3 | Margins of the older 13.5 days; the Core "fits" from 12 January | Margins against 14.5 to 15.5 days; the increment unmeasured; how the forecast is made; fallbacks not repriced |
| 3 | 1.4 | "Closure-correct" | Law-correct, interior-correct, boundary-only, as in paper 1 |
| 4 | 3.4 | 300 pairs "ample for 15 points" | Over the tabulated disagreement rates; 0.501 at full disagreement |
| 5 | 4.1 | Stopped at the first unsupported attempt | Stated as in paper 1's Theorem A |
| 6 | 4.2 | An unused label protected like any correct head; B3 without its condition | The joint condition; B3 with its condition |
| 7 | 4.3 | The statement alone; "a second proof"; a discount allowed; "0.02 together"; R2 at 0.05 for each change | A bound on routes; C′ limited and C″ added; reuse of past records only with fixed prior counts or a proof; at most 0.02 for two specified events; R2 by pairs; the null of W; stage F; class B |
| 8 | 4.4 | "Information scales" | Leading drifts; conditions on the certificate |
| 9 | 4.5, 4.6 | Non-nested replacements outside every statement; "every route" | A funded route is covered, an unfunded transition is not; "every way out" remains the objective |
| 10 | 6.2 | The three diagnostics have one public form; an audit of the decision path; the gate | Not a necessity; public proxies; an audit at every opportunity; a conservative gate |
| 11 | 6.3 | Three classes | Four, one of them unknown; the certificate; H1 is not "always" |
| 12 | 7.1, 7.2 | A sensor parameter; blind below the threshold; "at most" the grid maxima; "roughly three times"; "milliseconds"; sizes up to w = 0.3 | The sensor model unspecified; equality included; unrounded maxima; 332, 482, 760 against 123, 184, 313; unmeasured; 666 at w = 0.4; the cost of failures |
| 13 | 7.3 | Four conditions | None certified; the path the pilot does not run; a named split; a power envelope |
| 14 | 8.1 | "Both" usual at 20; "neither" from about 62 | Corrected; the limits of the criterion |
| 15 | 8.3 | Adaptive optimality "not shown" | The rate gap, the two-episode example, the design with unknown parameters; the endpoint for adaptive choosers |
| 16 | 9 | The discordance example without its rate; RI 6 in short | Disagreement probability 0.30 stated; committed inputs and files named |
| 17 | 10, 10.2 | Stage B for the Conditional study only; the door in "minutes", 246 to 640 | A split for the door; unmeasured; up to 1,332 and 1,520 resets |
| 18 | 13.1 | Result D under predictable trials; item 11 | Predictable and distinguishable; both recomputations recorded |
| 19 | 14 to 16 | O2, O7, O10, O13, O16, O19, O20, SQ5; the risks; the references | Brought up to the review; nothing newly decided |

### 13.6 The follow-up check, and the changes in version 4

The follow-up check compared version 3 of this plan and version 2 of the papers with the independent review. Of 66 corrections it found 42 correctly applied, 24 partly applied and none wrong as a whole. It confirmed by its own calculations the three results that had one implementation (the power under failures, the exhaustive two-episode optimum, the best shares on the grid of hundredths), accepted the corrected Proposition B3 and the proof of Proposition C″, and found one new mathematical error: the supremum for a merge test with an unobserved case (paper 1, 6.4).

Version 4 of this plan and version 3 of the papers apply the remaining substantive corrections. **No calculation was added.** Where the follow-up check supplies a figure that was not recomputed for this plan, the text says so. These final versions were not reviewed again.

**Changes in this plan, version 3 to version 4.**

| # | Where | Version 3 | Version 4 |
|---:|---|---|---|
| 1 | Status; 13.1; 13.5 | Every figure said to be recomputed by the review; calendar figures "from no script" | Which comparisons were made is left to paper 5; a second script from the same side is not an independent recomputation; the weekday counts come from the first script |
| 2 | 4.3 | Protection defined on the epoch; a sum with different nulls "certifies nothing"; N without its risk period | Protection route by route, at each route's registration; different nulls that are all true are covered, and a sum with a false entry tests the intersection; N over the same risk period as the event |
| 3 | 4.4 | "Each observation gives" a fixed number of nats | A leading drift; the constraint on the observed case when δ exceeds one half |
| 4 | 6.2 | The learner's own search "has no observer-public form" | "Not established as public"; how non-publicness of a flag is proved; the gate depends on when the sum is evaluated |
| 5 | 6.3 | "Decisive" by comparison with another arm; four classes | Decisive only by what the omission changes; the four classes disjoint and assigned by evidence |
| 6 | 7.2 | "One outcome cell only"; the level "exact over its coins"; failure powers without their model | The four named cells against the full distribution; at most α over the coins, and jp > 0; a common, independent failure rate |
| 7 | 7.3 | Power as an envelope "or labelled as holding at one point" | An envelope for release; a point value is an illustration |
| 8 | 8.1 | "Neither" from 58 on | The gap at 56 and 57; the statement completed for every larger n |
| 9 | 8.3 | Equal shares best "on the grids examined"; adaptation has "little to add" | The criterion and the grid named: 0.52 per episode, 0.51 per action; no general limit on adaptation |
| 10 | 14 | O7 as one decision before the pilot; SQ5 says the private search "cannot be diagnosed publicly" | O7 in three steps; SQ5 reworded; nothing newly decided |
| 11 | 15 | The re-estimate makes the Core "not fit" | Borderline on 15 weekdays; a separate row |

**Changes in the papers, version 2 to version 3.** Each paper lists its corrections in an appendix. In short: paper 1, the scope of B3, the summation step of C″, the scope of N for R2, the null of W, the supremum with an unobserved case, and where exactness is required; paper 2, R7 wherever the level is claimed, the proof of 3.6 stated with tails, jp > 0 for three scripts, a third pull as a diagnostic, an envelope for release; paper 3, no general limit on adaptation, the criterion and grid of every best share; paper 4, "not established as public" in place of an impossibility, a sufficient and not equivalent form, disjoint replay classes; paper 5, which comparisons the reviews cover.

**Left open.** No third calculation script was written. The continuous optima near 0.519 and 0.511, the lower bound at share 0.52 and the exact tails for "neither" from n = 71 to 99 are results of the follow-up check and are cited as such. Protocol choices that the check leaves to later work (the assignment of the named data split, the range for the power envelope) stay open under O7.

---

## 14. Open decisions

Three decisions were taken by the project owner on 28 December 2026 and are marked: O1, O6 in part, and O19. Nothing else below is assumed to be decided. Recommendations of the independent review are shown in the rows concerned; they are recommendations and not decisions. The review groups O2, O16, O17 and O20 as the ones to settle before a governing document is adopted. "At acceptance" means T15's acceptance, which took place on 31 December 2026: the decisions so marked are due.

### 14.1 Project owner

| # | Decision | Options | Recommendation | When |
|---|---|---|---|---|
| O1 | The planning baseline | Core; full Extension; other | **Decided, 28 December [O]: the Core**, as a priority order | — |
| O2 | Capacity | One stream or two; weekdays or all days; whether a named human reader must read the corrected proofs, and who | State the facts; every fit depends on them. The independent review reports a line-by-line reading and is not a formal proof verification | Now, before a governing document is adopted |
| O3 | The freeze | 31 January; the recorded 17 to 23 January | 31 January, approved as a change to the roadmap's row | Now, with SQ2 |
| O4 | Order of phases | One approved serial package; sequential closures; door on paper only | A serial package: diagnosis, then the door pilot | Due |
| O5 | When scope is fixed, and the fallbacks | At acceptance; on 24 January. The ten-day and five-day fallbacks of 11.3 | At acceptance, with 24 January as a check of capacity only. Fallbacks as in 11.3 | Now |
| O6 | Order of the Extensions | Registered door test first; trigger replay first; none | **Decided, 28 December [O]: the registered door test is the first conditional extension**, released only under the four conditions of 7.3. The order after it is open; the reviews place the replay next | At acceptance, for the rest |
| O7 | The door | Authorise the pilot; Wedge backend or a labelled synthetic fixture, and the fixture's purpose; adopt the exact test as the single planned test; α; the smallest effect that matters, and with it the size; two scripts or three; the failure treatment; whether the regime is concealed from whoever writes the predictions, which only a fixture allows | Pilot on the backend if the reset is legal and public, designed so that it does not observe the effect, with a separate masked check of the path failed pull, shake, pull; the exact test at α = 0.01, adopted as the primary test only after feasibility; size selected from the alternatives of paper 2, section 9, with no default; predictions frozen before collection in every case. Release of the registered test is a separate decision under all four conditions of 7.3 | In three steps. Before the pilot: its permission, the backend or a fixture, masking, the reset contract. After feasibility and before final data: the primary test, α, the smallest effect, the size, the failure treatment. Release: separately |
| O8 | The factor check | Authorise reading the released, verified relapse tables after closure; no rerun | Authorise | At acceptance |
| O9 | Descriptive analyses added on T15's outputs after it closes | Allow, with a label; refuse | Allow, labelled as added after registration | At acceptance |
| O10 | The theory's target | Result C as the main result; combined level 0.02 or a shared 0.01; the schedule of allowances over epochs; the split between additions and removals; the margin (0.05 as in T15's rule, or 0.10); how the reverse test R2 and the withdrawal W enter a statement about the head (three options each: paper 1, sections 5.6 and 6.6); whether an approximate restriction may ever be deployed | Result C as the target at the level of routes. The bound of at most 0.02 for the two specified events is shown as an illustration. Deferred: a common 0.01 or separate budgets, the schedule, the margins, any change to R2, any new timing of W, and any approximate deployment. No change to T15 (independent review, adopted) | Before any implementation |
| O11 | A stopping comparison before submission | None; block O at one matched factor, 19 or a strict one; all factors crossed; the endpoint; the units; the final sizes; the ten-discordance rule | None unless an independent forecast and SQ1 require it. Then one matched factor chosen after A5, eleven arms, sizes fixed after Stage B | After A5 and SQ1 |
| O12 | T16B | Q as a wildcard deletion; one pricing universe; when the census is done | As in 5.2; census as the third Extension | At acceptance |
| O13 | T16C | The strict public boundary; whether a model-mediated trigger is studied; whether a separate public search is built as a proxy for the other two diagnostics; a no-sweep arm if a combination claim is wanted | Strict for any public claim; the public trigger primary, and any diagnostic of the private search kept apart; no new search and no new arm before submission | With SQ5 |
| O14 | Live studies | Each separately | None requested | — |
| O15 | The integrity rules for descriptive and pilot results | As the rules stand, RI 6 applies to every newly reported result. The only decision available is an explicit relaxation that names the rule | No relaxation. Version 1 assumed the checks for registered runs only; that is corrected | Only if a relaxation is wanted |
| O16 | The governing direction and document | Whether the Research Guide replaces the earlier direction for T16 and T17 before submission, V5's expansion included; this plan or another document as the base; a roadmap amendment for the redefined parts | The Research Guide's direction; this plan as the single baseline. No amendment and no ADR is drafted here | Now |
| O17 | The thesis framed as model maintenance | Adopt; keep the gate-by-gate framing | Decide before the January chapters are written | Now |
| O18 | An organisational matter, not part of this edition | — | — | — |
| O19 | Work on paper before T15 is accepted | Authorise the seven days of 10.1: proofs, door mathematics, test selection on paper, trigger definition; or wait | **Decided, 28 December [O]: authorised.** Delivered as papers 1 to 5, reviewed and then checked | — |
| O20 | Further review of the plan | Another general round; targeted reviews only | Targeted only: a specific proof, evidence table or decision. The follow-up check has covered the corrected text on R2, W and replay; no further general round is proposed | Now |

### 14.2 Questions of scope for supervision, in order

| # | Question |
|---|---|
| SQ1 | The question of scope stated in section 0 |
| SQ2 | Is a research freeze on 31 January acceptable? |
| SQ3 | The door: the attempt and reset contract; a later task with a cost of acting on which the diagnosis could change a decision; and whether the regime may be known to whoever writes the predictions |
| SQ4 | Which event should be protected after an acquisition, and what margin of exception is acceptable? |
| SQ5 | Is the aim a public rule for when to call, an entirely public method, or diagnostics of the actual privileged search? With a learner that reads hidden states, diagnostics of that learner's own search are not established as public. Is persistent public misfit over scheduled looks enough, or is a separate public search wanted as a proxy for "no adequate repair" and "budget exhausted"? Is a trigger that reads a privately fitted model of interest as a labelled diagnostic? |
| SQ6 | Would an explanation by the strictness of the factor, with the two traces, be a sufficient diagnosis of why a correct repair is undone? |
| SQ7 | The full reference of one related work that the Research Guide mentions. It has not been identified, and nothing is cited in its place |
| SQ8 | Does the targeted expansion replace the new outcomes and state variables of the implementation plan V5, or precede them? |
| SQ9 | Are equal public observations for every controller expected of T15's reported arms, or of new experiments only? |
| SQ10 | Is a second domain expected before submission? Are latent variables invented by the learner in scope at all? |

SQ1 and SQ2 go together and first.

---

## 15. Risks

| Risk | Consequence | Answer in this plan |
|---|---|---|
| The work starts after 11 January, or the freeze stays at 17 to 23 January | The Core does not fit in full | The priority order, a measured forecast and the fallbacks of 11.3 |
| The work starts by 11 January and the re-estimate of 10.1 holds | The full Core is borderline: between half a day spare and half a day short on 15 weekdays | The same |
| A named human reader is required and is not available | It takes days from the Core, or a claim is narrowed | Listed as outstanding in 10.1; there is no margin to absorb it |
| A proof still has a gap. The independent review found one false proposition and three errors in the analysis of exits, and the follow-up check one new error in the denominator of the merge test; all are corrected | A claim is narrowed | A named human reader before any implementation, if the project owner requires one; Result C is stated as a bound on routes, with its open exits |
| T15's outputs lack patch histories or relapse fields | A1 or A5 stops at a documented gap | Stated in advance; no rerun |
| The backend has no legal public reset at the handles | No Wedge pilot | The contract and a labelled analytical example; a synthetic fixture only by approval |
| The path failed pull, shake, pull is not legal or not fully logged | No registered door test | The separate check of 7.3; the work stops at the contract |
| The backend's worsening is milder than the example, or its j and p are less favourable | Low power for the exact test; a larger blind region | The tables of 7.2 and of paper 2, 3.5; a pilot that measures j and p without observing the effect; the size selected with that in view; the three-script variant |
| A powered comparison is required by supervision | The Core is not enough | Time or other deliverables are renegotiated before it is designed into the deadline |
| Reading T15's outputs disturbs T15 | Interference | T15 is closed; read only |
| The thesis claims more than was earned | An unsupported claim | The level table of section 0 is the limit of what may be written |

---

## 16. References and provenance

**What is not published here.** The literature review, the larger T16B designs, the design of an observation-only learner and the list of verified references of the two drafts are not part of this edition.

**References, and how far each was verified.**

| Reference | Status |
|---|---|
| Atkinson and Fedorov (1975), *Biometrika* 62(1), 57–70 | Confirmed by search. The companion paper on several models is 62(2), 289–303 |
| Arnold, Gavrilopoulos, Schulz and Ziegel (2026), *Sequential model confidence sets*, JRSS B, doi:10.1093/jrsssb/qkag066 | Journal, year and DOI confirmed by search. Volume 88(5), pages 1662–1681: confirmed by the independent review on the publisher's issue page; not opened again for this plan |
| Fisher (1935), The logic of inductive inference, *JRSS* 98(1), 39–54, with discussion 55–82 | The primary citation for the exact conditional test, supplied by the baseline note (doi:10.1111/j.2397-2335.1935.tb04208.x, pages 48–50). The bibliographic record was found (JSTOR 2342435); the publisher's page was not opened |
| Shafer, Shen, Vereshchagin, Vovk (2011), *Statistical Science* 26(1), 84–101, doi:10.1214/10-STS347. Tian, Ramdas (2021), *Statistical Methods in Medical Research* 30(4), 976–993, doi:10.1177/0962280220983381. López-Fidalgo, Tommasi, Trandafir (2007), *JRSS B* 69(2), 231–242, doi:10.1111/j.1467-9868.2007.00586.x | New in the papers. Bibliographic records found by search; publisher pages not opened |
| Chernoff (1959), Sequential design of experiments, *Annals of Mathematical Statistics* 30(3), 755–770, doi:10.1214/aoms/1177706205 | Identified by the independent review with this volume, issue, pages and identifier; not opened again. Cited for the idea only: the per-action rule of paper 3 is derived there directly |
| Ville (1939) | Cited in paper 1. Not searched |

**Evidence boundary.** Line numbers of the record refer to commit `9b56758` of this repository. No count from the historical record was regenerated. Every new number tagged [X] is deterministic arithmetic on stated assumptions; effort and calendar figures are estimates. T15's final results appear in section 1.5. Two other places cite the final record, for the number of its episodes (10.5) and for the return during learning (section 12). No design or size in the plan uses them.

**Calculations.** Both scripts and their complete outputs are in paper 5. No file, result, gate or verdict of T15 was changed by this plan.
