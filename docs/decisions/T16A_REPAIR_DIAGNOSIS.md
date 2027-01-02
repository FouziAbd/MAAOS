# ADR-T16A — Diagnosis of repair, stopping and continued revision on stored evidence

- Status: Accepted 2027-01-01 (project owner), with the terms of acceptance of Part A, A.2, which
  take precedence over any conflicting wording in this record. This is the design approval.
  Approved in scope: gate G-16A at the profile **Minimum** (deliverables D1 to D4 and D7), with
  the permissions O8, P1, P4(a) and P5(a). The add-on D8 (analysis A6) is conditional: it is
  released only by the steps of term C. Not authorised: the profile Core and every other add-on;
  a run of a learner, a solve, a deployment or a live request; a door pilot, a control or a
  registered test; a prospective comparison; the merge; the acceptance of the phase as delivered
- **Merged (pull request #58, `aeb73ff`) and accepted as delivered at the profile Minimum, 2027-01-02
  (project owner).** G-16A is met at that profile, as registered; D8 is accepted apart from the
  verdict. The broader question stays open (2.12). The decision and what it covers are in the
  running record, "Owner decisions (2027-01-02, acceptance of T16A at the profile Minimum)"
- Phase: T16A, a planning part of T16 (`docs/thesis/DBN_LEARNING_ROADMAP.md`, "T16 and T17 before
  submission: five parts", adopted 2027-01-01)
- Gate: G-16A, defined in decision 2.10
- Baseline: `main` at the merge of T15, `7e6b1d1`; the planning edition `6b09456`, on `main` as
  `a437452`
- Run as `CLAUDE.md` sets out: one written brief and one round of code for each subtask, one
  closing read whose questions ask for a built and run case against each guarantee, one audit of
  the numbers on the final wording, and a stop for the project owner at the end

**Disclosure.** Drafted by an AI system under the project owner's direction and reviewed over
four rounds by a separate AI system. These reviews are no human peer review and no verification
of a proof. Agreement between two AI systems is no evidence. The research questions, the door
experiment and the exploratory T14 table originate with the Research Guide [G]: unpublished
research guidance given to this project by others, credited as the planning edition credits it
and not reproduced.

**Numbering.** The decisions keep the numbers 2.1 to 2.12 under which they were reviewed and
accepted, so that the reviews and the working documents cite them unchanged.

## Context

**Sources, classed** (`.claude/rules/supervisor-contract.md`, authority 4).

| Text | Where | Class |
|---|---|---|
| "statistical/model-selection code decides whether the evidence supports parameter or structure changes. Provisional changes should be versioned and validated before becoming committed model elements." | Supervisor's v5, 4.4 | E |
| Patch validator: "trace support, and regression behavior before commit"; model restrictor and expander | v5, 7 | E |
| When to change the model, when to gather evidence first; the T14 table; the trace; the unrecovered cases; a bound for an acquired structure | [G], as described in plan 0, 1.1, 3 and 4 | R; the questions originate with [G] |
| A1 to A6; Results A to D | Plan 3.2 and 4; paper 1; this record | R; the phase's own |

No gate item measures a requirement of the supervisor's text directly. The items are the phase's
own.

**Facts, with their class.**

| Fact | Class | Source |
|---|---|---|
| T14, Final A, 20 episodes, family-equivalent at the end: S 118, LS 163, H 118, of 200 each | V | Record, "Phase T14 — done", "The arms" |
| The other columns of [G]'s three-row table (first-equivalent 187 and 112; lost 69, 0, 51) | [G]; not in the repository | Plan 1.3 |
| T14 ran at factor 19 only. S and H may apply up to 12 patches; LS applies one a round, at most three | S | ADR T14, decision 5 |
| Final A holds R1 and R3 removals only. The learner does not propose `add_precondition` | S | ADR T13, decisions 8 and 10; ADR T14, "Gate G-H" |
| T15 validation: S1 125 of 150 and none lost; S0 at 19: 131 and 46 | V | Record, "T15, stage 9b" |
| T15 final: S1 recovered 579 of 740 at the horizon; lost among units at risk: 0 of 568, 191 of 673, 17 of 703, none, none | V | Record, "T15, S9e", "The claims, kept apart" |
| Of the 25 unrecovered validation units, 23 keep a relaxation after a split and 2 (units 86, 178) fail by a tie of two forced repairs | **H** | Record, "T15, stage 9b" and the notes of 2026-12-27 |
| In each of the 23, another change that keeps the relaxation removable had passed the threshold, behind by 0.03 to 3.45 in the logarithm (median 0.41); in 22 a single admissible change at the horizon would reach the true meaning, with log evidence at most 0; 124 to 203 records of the new label and none of the old; unit 36: 48.342 against 48.316; mean return of the 23 units 1.3629 under S1 and 1.3634 under S0 at 1,000 | **H** | Record, notes of 2026-12-27, "Why S1 keeps some relaxations". No committed script or result file was found for them |
| "every decision log of S1 was replayed from its file, and for all 154 units with a relaxation … every look was computed again from the committed evidence, but for the failed look of unit 257" | H | The same note. It shows that particular recomputations were possible. It does not show that every field can be recovered |
| Production verification of both T15 sets: validation, 2,240 units and arms, all 6,621 policies, 0 violations; final, 11,063 unit-arms, 22,125 policy files read | V, cited; not repeated | Record, "T15, stage 9b" and "T15, S9e" |
| Paper 1 states of itself: AI-drafted and AI-reviewed, no human verification documented, rules on paper only, and "T15 does not implement this rule" (5.1) | S | Paper 1 |

### Marks and classes

Marks on statements of this record: **[S]** read in the repository at the fixed revision, in
source or in a record; **[I]** from the inventory of stored files (names and sizes only);
**[C]** not known until an authorised check opens the contents; **[A]** an assumption; **[P]** the
planning edition; **[G]** the Research Guide as the planning edition describes it.

Classes of a reported figure, used for every field of a T16A output and every figure cited here.

| Class | Meaning |
|---|---|
| **V** verified | A figure of a committed result file that the phase's verification and audit covered |
| **R** reconstructed | Computed in T16A from authenticated stored inputs, and computed again independently |
| **S** stored | Read from an authenticated stored record and not recomputed |
| **H** historical | A figure of the running record or of an ADR with no regenerable committed source. Cited with its place. It is not a condition of acceptance |
| **U** unknown | With its reason, from the closed list of 2.4 |
| **n/a** | The field has no meaning for this row (the look of a return, for a unit that was never lost). It is not a missing value |

### T15, as accepted

Verdicts, unchanged [S: ADR T15, "Gate", outcome of 2026-12-31; A.23]: missed, item 11b; not
evaluable, items 5, 6, 11a and 12, and with item 6 the gate G-CP; met, items 1 to 3 and with them
the gate G-CN, and items 4, 7, 8, 9 and 10. No benefit of the language model's hypotheses was
demonstrated. No overall superiority of S1 over S0 at 100, 1,000 and 10,000 was demonstrated: S1
recovered less often and made fewer incorrect additions. Wherever the primary estimate of item 4
is reported, the calibration and sensitivity disclosures of the record ("T15, S9e", closing
clarification 1) go with it. This record reports that estimate nowhere.

All three T15 sets are inspected, so for any later method they are development evidence (RI 1).

| Set | What it is | Figures used below (class V) |
|---|---|---|
| Development | Stage 9a and the committed `development/` archives | none |
| Validation (stage 9b) | 320 units, 150 of stratum E, five streams a start; S0 at four factors | S1 recovers 125 of 150 and loses none; S0 at 19 recovers at some look in 131 and loses it again in 46 |
| Final (S9e) | 1,103 units, 740 of stratum E over 30 starts; frozen protocol; three passes equal byte for byte | S1 recovered 579 of 740 at the horizon. Loss among units at risk: 0 of 568 (S1), 191 of 673 (S0 at 19), 17 of 703 (at 100), none at 1,000 and 10,000 |

A unit is **at risk** when it was recovered at a look before the last [S: `tests/t15_eval.py`,
`Course.at_risk`]. That is another count than "recovered at the horizon".

### Historical statements against current status

| In the planning edition or the record | Status on 2027-01-01 |
|---|---|
| Line numbers "refer to commit `9b56758`" [P] | The files have grown. Cite by section title |
| "No T16 or T17 implementation before T15 is accepted" [P 1.2] | First condition met 2026-12-31. T16 and T17 still not authorised (A.23) |
| Plan 1.3, the table "T15 validation, by rule" | Validation evidence. The final results are plan 1.5 and the record, "T15, S9e" |
| "The final run has S0 at factor 19 only" (record, stage 9b) | Superseded by A.16, row 4: S0 at 100, 1,000 and 10,000 ran on Final A as nine secondary comparisons |
| "no admissible operation reaches semantic equivalence" (ADR T15, "Limits and debt") | Its own note of 2026-12-27 calls the sentence too strong (class H: in 22 of the 23 units one admissible operation does reach it, and the rule does not take it) |
| Start scenarios 11, 12 and 18 January [P 11.1] | Written before the acceptance date was known |
| Roadmap freeze "17 to 23 January 2027" (roadmap, section 5) | Unchanged. For planning, 23 January governs (Part A). 31 January is a proposal (O3, SQ2) |

### What the stored records hold [S]

This table is the basis of every "can be reconstructed" below. It states what the writers are
designed to store. That a given file holds it for every unit is [C] and is settled by the
structural preflight (2.4).

| Record | Holds | Does not hold |
|---|---|---|
| T14, raw block of `final_wedge.json` (`tests/t14_runs.py::run_facts`, `raw_block`, `read_raw`) | Per run: row, arm, `patches` (applied, in order), `documents` (sha256 after each patch), `steps` (proposers, pool size, preference, `tied`, `one class`, the applied member, the tie group), `rounds`, `end`, `flagged at the end`, `incomplete` | Intermediate document texts (rebuilt from patches). Scores. A digest of the training stream. Arm S is not in the live reply log |
| T14, verified path (`tests/t14_integrity.py`) | The sha256 of the five result files (`PUBLISHED`). Checks the raw block against the protocol and regenerates the stream to check that the order accepts each stored patch | That arm S's patches are the ones the learner would choose (its own "What this does not prove") |
| T15, the four manifests (`tests/t15_integrity.py::MANIFESTS`, `check_seals`) | protocol: `protocol.json`, `implementation.json`, `source.json`; raw: `texts`, `records`, `unit_arms`, `requests`, `held_out`, `open_loop`; deployments: `deployments`, `policies`; metrics: `metrics.jsonl`, `held_out_metrics.jsonl`, `results.json`. Each manifest holds the sha256 of its files and of the manifests before it. Checking a kind hashes every file of that kind | The policy files themselves, which production verification needs and which are kept outside the repository |
| T15, `unit_arms.jsonl.gz` row (`tests/t15_eval.py::unit_part`) | `looks`: for each look its end, whether and at which stage it failed, its status, its sequence number, and for a failed look what it had decided. `evidence`: for each window between two looks, the count of each record. `tally`, `faults`, `episodes` | The order of records inside a window. Whole episode sequences, except for the arms that ask a language model |
| T15, records (`tests/t15_eval.py::record_json`) | A record is `["initial", state]` or `["step", pre, call, post, symbols]`, with the true states | — |
| T15, `deployments.jsonl.gz`; `pomdp/deployment.py::Deployment`, `Receipt` | Per transaction: the receipt (sequence, roots, event digests), the deployment record (document, lineage, values, digests, status), and its bodies. **Events are kept whole; a look body is kept as its sha256 only** | The look body: journal mark, statuses, closures, audit. Ledgers, registrations and closures in clear: neither the deployment record nor the receipt holds them |
| T15, a change event (`pomdp/changes.py::_Look.test`, `_class`) | Tested change: operations; ledger digest; its entries with weight, start, source, slot and the log ratio to 9 decimals; groups needed; the keys tied at equal wealth; the evidence-equivalent class, each member with its document digest and whether it qualified. Forced change: before, after, what it explains, the tied repairs | The full list of qualifying hypotheses and their wealth |
| T15, S1's ledger (`pomdp/anytime.py::S1`, `Ledger.swept`) | Shares: sweep 1, proposals 0. Every member of the head's pool has the same weight, 1/pool, and starts at record 0. The pool is a function of the head's document | Registered proposals: S1 has none |
| T15, S0 at a look (`tests/t15_runs.py::_order`, `historical`) | One change event and one status event for each step of the search, in order. The search starts from the head's document on all evidence; at 19 it is `pomdp.learn.learn`, otherwise `pomdp.order_c.learn` | Scores. The end reason of the search (in the hashed look body) |
| T15, `metrics.jsonl` row (`tests/t15_eval.py::measure`) | `unit`, `arm`, `start`, `stream`, `complete`; for every look its end and the structural flags, a failed look carrying the deployment in force; `first_recovery`, `follow_up`, `at_risk`, `relapses`; `failed_looks` (a total), `published_looks`, `failed_decisions`, `event_looks` | Which look failed (that is in `unit_arms`). `after_event_look` says that some earlier look was off the schedule |
| The order (`pomdp/score.py`, `pomdp/order_c.py`) | Fewer contradicted records first; then W(x) > c·W(y), decided exactly. W is the marginal likelihood divided by the price of the elements the model adds to its start model. A contradicted record contributes no trial. No number depends on the order of a set. `pomdp.score.better` takes c from {1, 19}; `pomdp.order_c.order` takes any positive integer and equals it at 19 | An interface from counts: `Evidence` is built from episodes |
| Record-level evaluators in the harness tree (`tests/t13_eval.py::RecordModel`; `tests/t15_integrity.py::Model`, `trials`, `tally`, `rising`) | Each maps one record to "impossible" or to the parameters it tells of, and can be summed over multiplicities. Neither uses `pomdp.score` | A price. The trials of each site apart. Both use `pomdp.reference.ReferenceModel` and `pomdp.ground.Grounding` |

## Part A. The record of acceptance

### A.1 The decision of 2027-01-01 (project owner)

The project owner accepted the design of T16A on 2027-01-01. The text accepted is the
consolidated proposal of the fourth round of design review, together with the terms of acceptance
of the closing review (A.2), which take precedence over any conflicting wording of the proposal.
This record is that text with the terms incorporated (A.3). The acceptance is the design approval
of `CLAUDE.md` ("Four approvals"): it allows implementing what the Scope names, inside the
profile and the permissions below. It is not an acceptance of the phase as delivered and not a
merge.

| # | Decided | Options considered | Basis | How it was decided |
|---|---|---|---|---|
| 1 | The design of T16A is accepted, with terms A, B and C and the wording limit of A.2 controlling | a fifth design round; acceptance with terms | Four rounds of proposal and independent review had converged. What stayed open was either a fact about the stored files, which only an authorised structural preflight can settle, or a decision of the owner | named in the decision |
| 2 | The roadmap amendment is adopted (decision O16 of the plan): five planning parts under T16 and T17 | adopt; keep the plan as a baseline only; private planning | It keeps restriction, expansion and observation-only learning visible on the roadmap, removes no objective and grants no authority | named in the decision |
| 3 | The profile of G-16A is **Minimum** | Traces; Minimum; Core; the writing fallback outside the gate | 2.11: Minimum is estimated at 7.25 to 9.5 research days with the T15 account, against 10 to 13 research days before 23 January from a start on 4 January. Both are assumptions | named in the decision |
| 4 | **23 January 2027** governs planning, as the working research cutoff | 17 January; 23 January; 31 January, which needs the answer to SQ2 | It is the late end of the recorded freeze (roadmap, section 5). The roadmap's row is not changed, and 31 January stays a proposal | named in the decision |
| 5 | D-stat: option **(a)**, the census | (a); (b) one named contrast; (c) a relaxation of RI 3 | 2.6 | named in the decision |
| 6 | The set of D1 is the **final** stratum-E set | final; validation | 2.5, A5 | named in the decision |
| 7 | A6, with its deliverable D8, is a **conditional add-on**, released only by the steps of term C | conditional; not authorised; authorised without a condition | 2.11; term C | named in the decision |
| 8 | Permissions granted: **O8, P1, P4(a) and P5(a)**, with the full seal checks of 2.3 and the joins of term B. **P5(b) and P6** are conditional under term C. No other permission and no other add-on | each permission apart | The accepted profile cannot be carried out without the first four, and they are the ones the proposal recommended for it | by the acceptance of the proposal as recommended: its decision table fixed the profile, the add-ons, the permissions, the set and D-stat together with the record |
| 9 | The identifier `T16A`; this file as the record; the gate name `G-16A`; the paths of "Scope" | the owner's | The names that the proposal and the closing review suggested | by the acceptance of the proposal as recommended |
| 10 | The protection argument (D7) stays "proposed; drafted and reviewed by AI systems; not independently verified" | — | 2.8; the wording limit of A.2 | by the terms of acceptance |

**Not decided by this acceptance, and open as before.** O2: the stream, the working week and a
human reader of the proofs; the calendar of 2.11 assumes one stream and a week of Monday to
Friday. O3 and O5, with SQ2. O4, for the order after T16A. O7. O10, with SQ4. O11, with SQ1. O12
to O15. O17. O20. The row for the five parts in the roadmap's section 5, which the proposal put
as a separate decision. The go-ahead for the T15 account is not part of this record. The
questions SQ1 and SQ2 go to supervision through the project owner.

**Identification of the accepted text.** The proposal and the reviews are working documents kept
outside this repository. Their sha256 are recorded so that the accepted text can be identified:
the proposal, `b9afa09fcb3697a9867252561fe2edda19477ca259c4cceaf8c8fe179c23e04b`; the closing
review, `adee3a6baeaa2db74b5735b74b13bab8f643e7b9c3eecff46f2e07c465787f5e`.

### A.2 Terms of acceptance

The terms are those of the closing review of the fourth round, made by an AI system separate from
the drafting one. They are given in the review's words, except that its references to lines of
the proposal are given here as sections of this record, and its references to lines of source as
the names of the classes and functions there. Where a passage of this record says less or says
otherwise, the term holds.

**Term A. Keep the promised populations intact.** The proposal allowed an individual row to leave
a population before outcomes are read (2.4 and 2.10). An early exclusion can still be
informative. For example, dropping unit 36 destroys the requested contrast. Removing a run with
missing history can change which T14 loss is selected.

- List every expected key before filtering. Keep the original count, observed count, usable count
  and reason for every omission. A genuinely inapplicable field is n/a. A gap in one field never
  silently removes an otherwise usable row from other analyses.
- Apply G3 only to a field whose absence the writer permits. A partial table may be reported with
  coverage. It cannot satisfy a required full census, reproduction, selection or paired trace
  when the missing field could change that answer. In that case use **Not evaluable (defined
  gap)** for the affected requirement, including G1 or G3 where applicable. Preserve I1 and I4
  for absent sealed files, broken identities and genuine mismatches. Failure of the new analysis
  to handle a valid input is a delivery defect.
- D1 accounts for 740 × 5 expected final unit-arm keys and reconciles the complete populations
  with the registered tables. D2 accounts for 600 runs under Minimum or 200 S runs under Traces.
  D3 requires a defensible selection over its complete eligible population. D4 requires **both**
  35 and 36. D8 retains every D1 first loss in its denominator, including indeterminate cases.
  No-case status requires a complete determination. Zero losses in a fully checked census remain
  a valid result.
- If scope changes for capacity, preserve the original profile and its status. Only the owner can
  amend unstarted work for a documented reason independent of the findings. Report the actual
  scope completed. Never award the original profile a pass for a reduced package.

**Term B. Permit the exact joins the mandatory work needs.** For the authorised units only, allow
the protocol fields for the unit, arm, start, stream, stratum, schedule and horizon, plus the
true-document digest and its matching text when family status must be calculated. Include them
explicitly in P4(a) for D4 and, only on its release, P5(b) for D8. Allow the minimum routing keys
needed to locate authorised rows in shared files. No unrelated payload is an analysis input.
P5(a) supports D1 through its stored metrics and look metadata.

This makes operational the distinction of 2.3 between hashing all fourteen members and four
manifests per authorised T15 set and interpreting selected data. The true text is referenced by
the protocol and can be absent from the selected transaction's own references (see
`tests/t15_eval.py::RawRun`, whose protocol holds the digest `true` and whose `texts` map a
digest to a document, and `measure`, which reads the true document through that digest). Ground
truth is for evaluation and step selection. The privileged states in historical records enter
scoring as already disclosed.

**Term C. Break the A6 release cycle.** P5(b) (2.3) and the source path of D8 (Scope) are usable
only after release. The proposal's release rule (2.11) required both the checks of the selected
transactions and working offline cases before release. The selected look ends i and k also
depend on D1. The initial structural preflight cannot know them without reading outcomes.

1. **Before D1**, if A6 is conditionally authorised, commit its selection, arithmetic, failure
   rules and table shells. The ordinary structural preflight stays within the mandatory
   permissions. It makes no claim to have validated the selected D8 transactions.
2. **After timing D1**, require the permissions and a forecast that includes all remaining work,
   the A6 checks, both regenerations, independent audit and reserve. If the forecast fails, defer
   A6 before incurring the extra work.
3. **If the forecast fits**, authorise readiness work within the named D8 paths. Implement and
   test the two computations on constructed cases. Then allow P5(b) for a limited check of the
   D1-selected transaction links, necessary document references, change events and window
   boundaries. Record the check before computing any historical pairwise score. P6 covers
   reconciliation under ALL for every applied step at k and the specified POST comparison or
   comparisons.
4. **Only after those checks pass** may D8 compute historical scores, after the mandatory passes
   of 2.11. A technical gap, a failed test and a mismatch have their respective recorded
   consequences. A failed ALL reconciliation is an integrity issue. No D8 outcome determines its
   release. If the owner prefers no readiness work, defer D8 entirely. Minimum remains valid.

**The wording limit.** In 2.12, the suggestion that an arm testing on fresh evidence has "little
to prevent" is replaced by: "If the recorded pairs usually still qualify, removing the prefix
alone seldom reverses those particular comparisons. This can motivate studying alternative
selection or thresholds. The effect of changing the learner's policy remains unknown." Keep O11 a
recorded design judgment. A positive POST test does not establish the winner of a new search.
Without a defined standard for "little evidence", show L1's distributions and withhold a
categorical judgment. Keep the protection argument proposed and explicitly unverified. No
novelty, policy gain or general retention guarantee follows.

### A.3 Where this record was conformed to the terms

| Section | Passage | Term |
|---|---|---|
| 2.2 | The note that no standard for "little evidence" is defined | wording limit |
| 2.3 | The column of granted permissions; the full seal checks; the joins | B, C |
| 2.4 | Coverage before filtering; the defined evidence gap; no case | A |
| 2.5 | A2, selection (4); A3, both units and the inputs; A5, population, set and reconciliation; A6, population, inputs and rule | A, B, C |
| 2.10 | The deliverables paragraph; the populations of D1, D4 and D8; reducing a profile; three of the cases | A |
| 2.11 | The protocol part of D8; the release of A6 | C |
| 2.12 | Input 3 | wording limit |
| Scope | The paths of D8; the record of its limited check | C |

Beyond these passages the record differs from the proposal only where a choice was resolved by
the decision of A.1 (the profile, the set, D-stat, the governing date, the permissions, the
names), where a reference to another part of the proposal became a reference to this record, and
where wording of the review rounds was removed. The options that were not chosen stay in the text
as the options considered.

## Decisions

### 2.1 Questions, and what this phase is

- **RQ1.** In the stored T14 runs of Final A (20 episodes, factor 19): how often was a correct
  repair reached and later lost, in each arm; after which applied patch; and what kind of
  operation is that patch?
- **RQ2a.** In validation units 35 and 36 (one start, two streams, arm S1): through which
  recorded events did one keep a wrong repair to the horizon and the other recover, when the two
  are aligned by episode count?
- **RQ2b** (Core only). Across the 25 validation units that S1 did not recover: after which
  event did the head stay in a state that no tested change led out of, and which edits to the
  true family exist and are legal? Under Minimum this question is "not attempted".
- **RQ3.** In the stored T15 units of stratum E, for each of S1 and S0 at 19, 100, 1,000 and
  10,000: when is recovery first deployed; for how many episodes and successful looks is it
  exposed before its first loss; how often and when is it lost and regained? A description of
  each arm. No effect of the factor alone is claimed.
- **RQ3b** (only with A6). Among the first deployed losses under S0: does the recorded
  family-breaking step still beat its immediate predecessor under the historical pairwise rule
  when the records up to the first deployed recovery are left out?
- **RQ4.** Under which explicit assumptions is the crossing of a registered test bounded when its
  protected null is true, and which ways out of a correct head stay open?

Whether a learner *should* stop, continue on all data or continue on fresh data is not answered
here. Only a prospective comparison could answer it, and that is gated apart (2.12).

Each question ends in one of four states, reported beside the gate and not part of it: answered,
with the state of each explanation; no case; not answerable on this evidence, with the gap; not
attempted.

### 2.2 Competing explanations, and what would weaken each

Each explanation ends in one of the four states of RI 4: supported, contradicted, not enough
evidence, not distinguishable on this evidence. Explanations the evidence cannot separate are
reported as a class. A state is given per evidence set and per exploration policy. Under D-stat
option (a) a state rests on statements inside one arm or on the existence of cases, never on a
computed difference between arms. The last column is for the accepted package, Minimum with
A6 as a conditional add-on.

| | Explanation | Would support it | Would weaken it | Observable in the accepted package? |
|---|---|---|---|---|
| L1 | Under S0 at 19 a later change is admitted on little evidence | First losses at 19 come after few later records on the parameters the step touches | First losses at 19 come after many such records. A loss at another factor says nothing about this | Partly: D1 gives the exposure before a loss, D8 the records and trials at the loss. Not a causal effect of the threshold |
| L2 | The recorded comparison needs the prefix through first recovery to qualify | The selected step does not qualify on the later records | It qualifies on them | D8, pair by pair. Not on T14, where every patch is scored on one fixed set |
| L3 | The breaking patch is a one-label conversion, or a tying of parameters at no cost | That operation kind | Another kind | D2, from the stored patch. Its frequency is a second statement |
| L4 | The contexts in which the two models predict differently were not visited | No record lies in such a context, at every use of each shared parameter | Such records exist and the patch was accepted | No. It needs the stream of the run. Under Core, for the one run of D6 |
| L5 | The final model is not family-equivalent and still agrees (a) in law at the true values, or (b) on every record of the run | (a) or (b) holds | It makes a record impossible, or differs at the true values | No; as L4 |
| K1 | The forward statistic cannot gain on these records | The head contradicts no record, and the labels pooled over **all** uses of each relevant shared parameter are one-sided through the horizon | Both labels are seen at some use | D4, tier C, for units 35 and 36. One use with only successes and another with only failures do not together show it |
| K2 | The rule took the qualifying change of largest wealth while another qualifying change existed | A second qualifying member in the stored ties or in the stored evidence-equivalent class | No such member. That leaves rivals in other classes unresolved | D4, in part. The full list of qualifying changes is tier P |
| K3 | A tie of two forced repairs is taken in canonical order | The tie is in the stored event | No tie | Only with the side units 86 and 178, or D5a |
| K4 | The edit to the true family is missing at one of seven points: no primitive; not representable; not reachable in one legal edit or in several; not generated; not admitted by the test; not selected; not deployed | The first point at which it is missing, for the requested edit **and** for any other route | It passes that point | D5a only. Several edits are not searched in any profile |
| K5 | The records after the change do not inform the missing edit | On the support visited the competing models predict the same | Records exist on which they differ | D4, tier C, for two units. Where K1 and K5 cannot be told apart they are one class |

**No standard for "little evidence" (wording limit of Part A).** No such standard is defined.
For L1 the distributions are shown and no categorical judgment is made.

**Factor 19 against the stricter factors.** Registered: arm S0 is T13's order at factor 19, and
items 5, 7 and 8 compare with it (ADR T15, 15.4 and 14.3). Item 7 is a non-inferiority test with
a margin of 0.10, and it is met; no test of superiority was registered. The comparisons with S0
at 100, 1,000 and 10,000 were added after the validation and because of it (A.16, row 4): nine
secondary statements in a family of their own, with Bonferroni intervals and no p-value, outside
every gate. Every statement about those arms here carries that standing. T14's evidence is at
factor 19 only.

**Exploration, stated with every conclusion.** T14's evidence is fixed explorer streams outside
the loop (DEBT-T13-OUT-OF-LOOP). In T15, 180 of 640 episodes are exploration, uniform over what
the derived gate offers, the same in every arm (decision 9.3). So each conclusion is stated per
evidence set and per exploration policy, with what the exploration reached. "Not seen here" is
not "cannot happen". The selected validation failures do not estimate how often a mechanism
occurs.

### 2.3 Conclusions, exclusions, permissions

| May be concluded | May not be concluded |
|---|---|
| The T14 table is reconstructed, or is not, with the differences from [G]'s figures | Any rate of recovery from selected failures |
| For each arm of Final A at 20 episodes and factor 19: the trajectories of family equivalence and the operations at each gain and loss; descriptive, clustered, on inspected data | That a different choice would have led to recovery |
| The mechanism of each traced unit, as a mechanism of that unit | That fresh evidence improves return, or that FIRST, SAME or FRESH is better |
| A description of acquisition, exposure and loss in each arm, on a named set | That S1 is superior to S0 at the stricter factors. Equality from a difference that was not shown. "Largely" without a defined claim |
| With A6: whether a recorded pairwise comparison still qualifies when the earlier records are left out | How many losses a rule using fresh evidence would have prevented; its power or error bound; a comparison of policies |
| A statement about registered routes under explicit assumptions, with its open exits and its review status | That the statement holds for T15's code, or that an experiment has validated it |

**Not done in this phase:** a run of any learner or of any search forward from any document; an
episode from a seed that is not registered; a solve; a deployment; a live request; a synthetic
episode or an invented order of records; a change to a result, gate, threshold or verdict of T14
or T15; an implementation of the fresh-start rule, of a removal test or of any change to R2 or W;
an enumeration test of Theorem C; a replay with reversal allowed; a search for coordinated edits;
the evidence state of every T14 run (L4, L5); a door control; a prospective comparison.

**Permissions.** Each is a separate decision of the owner under O8 or O9; the last column of the
table gives the decision of 2027-01-01 (Part A). O9's wording names T15;
for T14's outputs the same label rule applies by this record. Every result made under one carries
the label "added after registration; post hoc; changes no verdict". A calculation that has a
stored counterpart must agree with it exactly. A new quantity has none; it is computed twice
independently (RI 6).

*Common to every permission on a T15 set.* The bytes of every member of the set's four manifests
(fourteen files) and of the manifests are hashed with the delivered `check_seals`, and the Git
blobs are compared with `7e6b1d1`. That is a reading of bytes and shows no outcome. Only the
files, rows and purposes that a permission names are parsed. The seal check takes the manifests
one kind at a time, but a reading of `unit_arms` or of `deployments` needs its kind checked, and
that hashes the members which are not parsed. The full seal checks were
granted with the permissions (Part A).

*Joins (term B).* For the authorised units only, the protocol fields for the unit, arm, start,
stream, stratum, schedule and horizon may be read, with the true-document digest and its matching
text where the family status must be calculated, and the minimum routing keys needed to locate
the authorised rows in shared files. They belong to P4(a) for D4 and, only on its release, to
P5(b) for D8. No unrelated payload is an analysis input. P5(a) supports D1 through the stored
metrics and the look metadata.

| | Permission | For | Granted on 2027-01-01 |
|---|---|---|---|
| O8 | Read the recovery and relapse table of `results.json` of the T15 set used for D1 | D1, reconciliation | yes |
| P1 | T14 Final A: the raw block of `docs/thesis/results/t14/final_wedge.json` and `protocol.json`, for the 600 runs; the start documents through the committed harness; the true documents for the family comparison. No reply file. No stream is made again | D2, D3 | yes |
| P2 | Make the registered training stream of the one run selected for D3 again with the committed harness (`tests.t14_runs.episodes_of`), as T14's verified path does | D6; N2 | no (Core) |
| P3 | One call of the delivered sweep at one stored document of that run. It needs P2 as well | N2 | no |
| P4 | T15 validation, parsed for: **(a)** arm S1, units 35 and 36: their rows of `unit_arms` and `deployments`, their start, and the rows of `texts` and `records` they reference; **(b)** the same for the other unrecovered units, or for units 143, 86 and 178; **(c)** the stratum-E rows of five arms in `metrics.jsonl`, `protocol.json` and the `looks` of `unit_arms` | (a) D4; (b) D5a, the side units; (c) the secondary A5 set | (a) yes; (b) and (c) no |
| P5 | T15 final, parsed for: **(a)** the stratum-E rows of S1 and of the four S0 arms in `metrics.jsonl`, `protocol.json`, and the `looks` field of their `unit_arms` rows; **(b)** for the S0 unit-arms with a first loss: their transactions in `deployments` up to the look of the loss, their evidence windows, and the rows of `texts` and `records` they reference | (a) D1; (b) D8 | (a) yes; (b) conditional: only from step 3 of term C on |
| P6 | The derived calculation of A6: the pairwise comparison of two documents on two multisets of stored records. The documents may be intermediate documents of a transaction, rebuilt from its events, that were not deployed. It includes the second calculation at the first crossing, where the two differ | D8 | conditional, with P5(b), under term C |
| P7 | Checks on stored documents with delivered functions and no evidence (admissibility, the one-step pool, the family comparison); and, for the withdrawal condition alone, the count of stored records that the reduced document makes impossible | D5a | no (Core) |
| P8 | The recomputation of one recorded tested comparison of S1 from the stored counts (tier P) | D5b | no |

### 2.4 Order of work, and definitions common to all analyses

**Order of work.** Only the steps of the chosen profile are done.

1. *Protocol.* Each pass has its part of the protocol committed before its first use (RI 8):
   inputs with digests, unit lists, selection rules, coding rules, denominators, the closed list
   of operation kinds, required fields, checks, missingness rules, the output schema, the offline
   cases, resource limits, and the **table shells with the sentence templates** in which results
   will be reported ("In the stored units of set X, n of N …"). A table made later from these
   outputs is marked "unplanned".
2. *Input identity* (I1), on bytes, before any row is interpreted.
3. *Offline cases.* The readers and the arithmetic are tested on small constructed inputs with
   known answers, and on invalid inputs that must be refused (RI 1). They are constructed count
   tables and hand-written documents. They are not synthetic episodes, they are kept apart from
   the evidence, and they run in the default suite.
4. *Structural preflight.* It reads keys, types, row counts and the completeness of joins, and
   whether each required field of 2.10 is present. It reads no family flag, compares no document
   and computes no score. It shows which fields exist. It does not show that a numerical method
   is valid: that is step 3 and the checks of each pass. Its report is committed before any
   outcome pass it governs, and it fixes which fields are defined gaps. A number it reports falls
   under RI 6 like any other.
5. *Outcome passes,* in the order of 2.11. The first is timed.
6. *Two regenerations, the independent recomputation and the audit of the numbers;* then the
   closing read, the full gates, the summary and the stop.

**Coverage before filtering (term A).** Every expected key of a population is listed from the
protocol first, before any filtering. The rows found are matched against them. For every
population the original count, the observed count, the usable count and the reason for every
omission are kept. A field that is genuinely inapplicable is n/a. A gap in one field never
silently removes an otherwise usable row from other analyses. The recomputation makes the same
counts on its own.

**Defined evidence gap.** A closed list. (G1) A field the writer does not store by design, as the
table "What the stored records hold" of the Context lists. (G2) A field the structural preflight
finds absent for the whole population. (G3) A field absent for single units in a way the writer's
design allows, named in the preflight report. Anything else that is missing is not a gap: a
script that does not cover a case, or a lack of time, leads to "not delivered". Under term A: G3
applies only to a field whose absence the writer permits. A partial table may be reported with
its coverage. It cannot satisfy a required full census, reproduction, selection or paired trace
when the missing field could change that answer; the affected requirement is then "Not evaluable
(defined gap)", under G1 or G3 where they apply. A failure of the new analysis to handle a valid
input is a delivery defect.

**Files against fields.** A file that a sealed manifest names, or a T14 file with a published
digest, that is absent or differs is a failure of I1: the phase stops for the owner. An absent
field falls under the gap rules. A field marked n/a is neither.

**No case.** A population that is empty after a complete scan is "no case". It is a finding and
is reported first. An item with no case does not count as delivered: it is "not evaluable: no
case". This follows the owner's correction to the draft of ADR T14, that an item with no case
cannot pass; its use here is this record's own. No-case status requires a complete
determination, and zero losses in a fully checked census remain a valid result (term A). An empty
cell inside a deliverable (a factor with no first loss) is reported with its denominator and does
not change the state of the other cells.

**Three kinds of disagreement.** An input that is not there gives class U, under the rules above.
A computed value that differs from an authenticated stored value or from a verified count is an
integrity stop (I4). A computed value that differs from a historical figure (class H) is reported
with both values, changes no verdict, and is put to the owner.

**Independent recomputation.** Every reported number is computed a second time by code that
shares no T16A function. It may share what defines the meaning of a document: the loader, the
grounding, the reference evaluator, the application of a patch, the count of well-typed atoms and
effects that defines a price (`pomdp.candidates`), and the family comparison
`tests/t13_eval.py::compare_families`, which is used as the definition of "family-equivalent".
For a reported score the scorer is not shared. This is independence of coding and of arithmetic.
An error in the shared meaning would be in both computations. That limit is stated with every
such result.

### 2.5 The analyses

#### A1. The T14 table and the trajectories (D2)

| | |
|---|---|
| Question | RQ1 |
| Population | 600 runs: ten gated injections × 20 training streams × arms S, LS and H; Final A (Wedge), 20 episodes, factor 19. The 20 streams are shared by all injections and arms, so runs are clustered |
| Inputs (P1) | The raw block as `tests.t14_runs.read_raw` reads it. The reply files are not an input |
| Provenance | Blob ids equal those at `7e6b1d1`. The published sha256 values of `tests/t14_integrity.py` hold |
| Calculation | The document after every applied patch is rebuilt from the stored patches; its sha256 must equal the stored digest. The family flag is computed for the start, after every patch and at the end |
| Panel A, the reproduction of [G] | Per arm: status after the **first applied** patch crossed with status at the end. Runs with no applied patch are shown apart, and the table is also given with the convention "first model = start". Check: first-equivalent − endpoint losses + endpoint gains = end-equivalent, and end-equivalent = 118, 163, 118 |
| Panel B, trajectories | Per run, as separate flags: the step of first acquisition; the number of changes from equivalent to not and from not to equivalent; whether it returned after a loss; the status at the end; the number of applied patches; the patches applied after first acquisition ("further edits"); the reason of the end; the proposer of each patch |
| Coding | For every gain and every loss of Panel B: the operation kinds of that patch, from the closed list of operation classes of `pomdp/patch.py` copied into the protocol. A patch with several operations keeps its whole group. Derived kinds (a one-label conversion; a tying of parameters) are defined in the protocol by their operations |
| Denominators | 200 an arm. Endpoint losses over the runs equivalent after the first applied patch. Trajectory losses over the runs equivalent at any step. "Runs with further edits" is a selected denominator: a later applied patch shows that editing went on, not how often a change was considered. Limits of patches and rounds are reported per arm, since S, H and LS do not have equal budgets |
| Three objects kept apart | The first valid alternative of the language model (T14's own `first_patch_of`; not used here); the first applied patch; the final document |
| Missingness | Patches or digests absent for the population (G2): D2 is not evaluable, the end-of-run column is cited and [G]'s other figures are reported as not reproduced |
| Permitted conclusion | "In the 600 stored runs …", per arm. Whether the stored runs give [G]'s table; a difference from [G] is a result and is not adjusted. No sentence that compares S with LS or H beyond the two tables |
| Gate | D2 |

#### A2. Trace of a correct repair that was lost (D3; under Core also D6 and N2)

| | |
|---|---|
| Question | RQ1, one case |
| Population | Panel A's endpoint losses of arm S |
| Selection, fixed before A1's output is read | The **breaking patch** of a run is the applied patch that starts its final stretch of non-equivalence; earlier crossings are flagged. (1) Runs whose injection is an R1 removal on an outcome node of `Goto` and whose breaking patch sets one label as certain on an outcome of `CooperateOpen`; among several, the first by injection and stream. This predicate is a reading [A] of [G]'s description made for this record; "precondition" there cannot be a precondition of the IR. (2) If none matches: the most frequent operation kind of the breaking patch in the population; between equally frequent kinds, the order of the closed list; then the first run by injection and stream. It is said that no stored run matches [G]'s description. (3) If the population is empty: no case. (4) If histories are missing, for the population or for single runs whose absence could change the selection: a defined gap; the selection is not made over a reduced population (term A). An illustration, not a sample |
| Tier T0, structural (D3; P1) | The chain of documents with every digest checked; the applied patches; the breaking patch; the stored facts of its step (`tied`, `one class`, the tie group, the pool size); the reason of the end |
| Tier N1, scores (D6; Core; P2) | The registered stream of this run is made again by the committed harness. For **every** applied step of the run: the exact scores of the two documents, the contradicted records, the weight as exact fractions, the cost term, and the order's comparison at factor 19. Authentication: the order accepts every stored patch, as T14's verified path checks. No digest of the stream is stored, so the digest computed here is recorded as new, and both regenerations must give it. Beside the breaking step, as an illustration only: under an isolated uniform prior the comparison is n + 1 > 19 (ADR T13, decision 3) |
| Tier N2, rank (add-on with Core; P2 and P3) | One call of the delivered sweep at the document before the breaking patch. Accepted only when the choice, the pool size and the tie group equal the stored ones |
| Missingness | A quantity that is neither stored nor in the authorised tier is U |
| Permitted conclusion | The mechanism of this run. At T0: which patch, and what the record says of its ties. At N1: that the order accepted it and with which numbers. Only at N2: that it outranked the others |
| Gate | D3; D6 |

#### The tiers of T15 evidence

| Tier | What can be reported | Check or limit |
|---|---|---|
| **E**, events | The start head. Every look, successful or failed: its end, whether it lies on the schedule, its status. Every recorded change with its operations, and for a tested change its entries (weight, start, source, log ratio to 9 decimals), the keys tied at equal wealth, and the evidence-equivalent class with its qualifying members; for a forced change what it explains and the tied repairs. Statuses, withdrawals, deployments and lineage. For a failed look, what it had decided: an attempted decision, not a publication | Every link is reconciled: the document that the events give equals the stored digest, at unchanged and failed looks as well. A recomputed ratio is compared after the same formatting. The chosen entry alone cannot rank rivals that were not recorded |
| **C**, counts | The count of each label on a named case, by window; any number for which those counts suffice | Window boundaries are looks. All uses of a tied parameter are pooled and also shown apart. A total of a window cannot place an event inside it |
| **P**, recomputation at one recorded event (D5b only) | For one tested change of S1: the members of the pool that qualify on the stored counts, their wealth and the margin to the chosen one | S1's ledger holds the sweep alone: every member has weight 1/pool and starts at record 0 [S]. So the comparison needs the head's document before the event, the counts of all windows up to the look, the pool, the level, and the closures, which should follow from the stored rollback events [C]. It does not need the earlier looks to be replayed. It is accepted only when the recomputed entries, ties and class equal the stored event field by field. What is authenticated is that one comparison; the closures it used are a reconstruction. A comparable value that differs is an integrity stop, not a gap |

#### A3. Trace of a wrong repair that was kept (D4)

| | |
|---|---|
| Question | RQ2a |
| Population, selection | Validation, arm S1: units 35 and 36, of one start and different streams. Named by the record before this record, and selected on their outcome: unit 35 recovers, unit 36 does not. One unrecovered unit and its contrast. Both units are required (term A). Not a sample of the 25 and not a randomised comparison |
| Inputs | P4(a), with the joins of term B |
| Alignment | By episode count, on the union of the two units' look ends. A unit that has no look at a row, or whose look failed there, carries its last published head forward, and the row says so. Looks are not matched by their ordinal: an event look can put the same ordinal at different amounts of evidence [S: `pomdp/session.py::_due`] |
| Calculation | Tier E for both units through the horizon. Three first differences are stated apart: in the structure of the head (by its structure digest, as `pomdp/changes.py` takes it); in the deployed family status; in the recorded change (by its operations). Tier C for the case that the forced repair relaxed: the count of each label at each use, in two blocks shown apart: the windows up to and including the look of the forced repair, which hold the evidence that triggered it; and the windows after it, to the horizon for unit 36 and to its recovery for unit 35 |
| Missingness | Margins to rivals outside the stored ties and class are tier P and are U here; the historical 48.342 against 48.316 is cited beside them as class H |
| Permitted conclusion | What happened in these two units, in the order of their evidence. No single mechanism is claimed, and nothing about what another choice would have led to (2.7) |
| Gate | D4 |
| Add-on | Units 143, 86 and 178 at tier E, with P4(b) |

#### A4. The 25 unrecovered cases (D5a under Core; D5b as an add-on)

| | |
|---|---|
| Question | RQ2b |
| Population, selection | The 25 of 150 validation units of stratum E that S1 had not recovered at the horizon (V: 150 less 125). Selected by outcome: a diagnostic of failures |
| Inputs | P4(b), P7; for D5b, P8 |
| D5a | For each unit: (1) from tier E, the event after which the relaxation was kept, or the tie of forced repairs, and so its class; the split "23 and 2" is reproduced or corrected. (2) From tier C, the labels on the relaxed case through the horizon, pooled over all uses and shown by use (K1, K5). (3) Structural, without evidence: whether the document without the relaxation is admissible; whether a single legal edit drops the old label and keeps the split; whether a single admissible change reaches the true family, and how many do (the historical "22" is reproduced or corrected); K4's columns for the requested edit and for other one-step routes. (4) Whether T15's rule permitted the withdrawal at the horizon. That is another question than (3): it depends on the statuses and closures of the event log, on the fault state, and on whether the reduced document contradicts a stored record [S: `pomdp/changes.py::_Look.withdraw`, `look`] |
| D5b (not selected) | Tier P at the tested change, identified by its event number, whose adoption made the removal of the relaxation inadmissible. That event can lie in the same look as the relaxation, and in some units the withdrawal may not have been available at any point; both are classes of their own. Its protocol, the rule that identifies the event and its own computational check are fixed by an amendment, after the structural preflight and before any case is opened. A check on units 35 and 36 is part of the analysis and is reported, failures included. Its outcome can justify stopping on a technical obstacle only; a mismatch is an integrity issue. It does not apply to the two units that fail by a forced tie |
| Permitted conclusion | For these 25 units: what the events record, what the counts show, which edits exist and are legal. The figures 0.03 to 3.45, 0.0 and the median stay class H unless D5b reproduces or corrects them; a difference from them is a finding. No rate for S1 in general |
| Gate | D5a in Core; D5b reported apart |

#### A5. Acquisition, exposure and loss in each arm (D1)

| | |
|---|---|
| Question | RQ3 |
| Population | Every unit-arm of stratum E under S1 and S0 at 19, 100, 1,000 and 10,000 in the final set: 740 units over 30 starts, five arms. All 740 × 5 = 3,700 expected keys are accounted for (term A). The forty generated correct starts are not used |
| Set | The **final** set. It covers more streams, and the strict arms were added after the validation and because of it. The pattern by factor is already known, so the analysis is post hoc on either set. The validation set (150 units) is an add-on that was not selected. The two are not pooled. This changes plan 3.2, which named validation; decided for the final set by the project owner on 2027-01-01 (Part A) |
| Inputs | P5(a), O8. Join key: unit and arm. Start, stream and stratum from the protocol |
| Definitions | For a unit-arm with look ends e_1 < … < e_m, where e_m is the horizon. A failed look leaves the deployment in force. i is the end of the first look whose deployment is recovered. k is the end of the first later look whose deployment is not |
| Acquisition | i, or "never". T15's registered at-risk flag, unchanged |
| Exposure before the first loss | In episodes: k − i, or horizon − i when there is no loss; zero when recovery comes only at the horizon. In looks: the successful looks strictly between i and k (up to the horizon when there is no loss), each of which left a recovered model deployed; the failed looks in that stretch apart, with those that had decided a structural change marked; each look on or off the schedule. The look of the loss is the event and is not counted as exposure. For S0 each successful look runs the search again on all evidence, so it is an opportunity to revise. For S1 the routes open at a look are not in these inputs: U, not zero |
| The rest | Total recovered episodes: the sum of the stretches in which a recovered deployment was in force. Further losses and returns. The status at the horizon: recovered and never lost; recovered after a return; lost and not returned; never recovered |
| Output | One row per unit-arm. Per arm: the distributions of i and of the exposure in episodes and in looks, with the bins 0, 1 and 2 or more looks; two counts side by side, the first losses and the successful looks that a unit entered with a recovered model deployed and no loss yet (the exposure looks and the looks of the first losses); the table by arm and start. Every count is given over all units and over the registered at-risk units, also for an arm with no event |
| Reconciliation | At risk and lost, per arm: 568 and 0; 673 and 191; 703 and 17; no loss at 1,000 and 10,000. Recovered at the horizon under S1: 579 of 740. The complete populations are reconciled with the registered tables (term A) |
| Missingness | Whether a look on the schedule was also triggered by an event is not told apart: U |
| Permitted conclusion | Statements inside an arm, "in the stored units of the final set". It tells late acquisition from continued editing and from failure to return, and it says how much exposure preceded a loss. It cannot identify the effect of stopping or of the threshold alone: a stricter factor changes what is acquired, when, how long it is exposed, and all data after the first different decision. The bins are descriptive; none establishes that opportunity was sufficient |
| Gate | D1 |

The plan's two episode measures ("episodes at risk before the first loss; total episodes
recovered", plan 3.2) are in the rows "Exposure before the first loss" and "The rest". What D1
means for a later study is in 2.12.

#### A6. The first loss, with and without the earlier records (add-on D8)

| | |
|---|---|
| Question | RQ3b |
| Population | The final set, each factor apart: the S0 unit-arms of stratum E with a first deployed recovery at look i and a first later deployed loss at look k, from D1. Every such unit-arm is in the denominator, the indeterminate cases included (term A). A factor with none is a cell with no case, reported with its units at risk and the reason |
| Inputs | P5(b), with the joins of term B, and P6; both only as term C releases them. The evidence windows are those of the learning episodes. Evaluation and held-out rows are not used |
| The transaction | The documents of the transaction at k are rebuilt in order from its change events, starting from the document in force at its entry. The family flag of each is computed with the true document. The true document selects the case and enters no score |
| The selected step | The **last** change from equivalent to not equivalent. A transaction with more than one such change is flagged, and its first is scored as well and shown apart |
| Held fixed | The two documents of the step, each with its declared priors. The document at the entry of look k, as the start model from which **every** step of the transaction is priced [S: `tests/t15_runs.py::_order`; `pomdp/order_c.py::learn`; `pomdp/learn.py::learn`]; the price reference is not moved to the immediate predecessor. The arm's factor |
| Rule | The historical order at the arm's factor [S: `pomdp/order_c.py::order`; at 19 it equals `pomdp/score.py::better`, which refuses the other factors]. Fewer contradicted records first. At equal counts, W(after) > factor × W(before), strictly and exactly: equality fails. The sign of the order is used, and only a strictly positive one qualifies. Which condition decided is recorded |
| Evidence sets | ALL: the records of every window up to k. POST: the records of the windows after look i up to k. PREFIX: the rest. ALL is the disjoint union of PREFIX and POST, by count; that is checked. POST can span several deployments, all from look i on |
| Computation | From multiplicities, with no episode and no order of records. Per record: impossible, or the parameters it tells of. A contradicted record counts with its multiplicity and gives no trial. Trials are pooled per parameter over all its uses, with their orientation. The marginal likelihood is a product of exact rising factorials. The price is the product over the elements the document adds to the start model. The primary computation and the recomputation stand on two different record-level evaluators of the harness tree (Context, "What the stored records hold"). Each needs its own price, since neither evaluator has one; whether the delivered scorer's price can serve as one of the two, taken on an empty evidence set, is settled by an offline case [C]. The true states in the records are a privileged input of T15's evidence and are named (RI 2) |
| Offline cases (step 3 of 2.4) | A repeated impossible record counts with its full multiplicity and gives no trial. Two sites of one parameter with opposite orientation pool correctly. A tie at exactly 100 fails at factor 100. A step inside a transaction of several steps keeps the look-entry price. The windows split ALL into PREFIX and POST with nothing counted twice. A factor that is not a positive integer, and a record of another interface, are refused |
| Reconciliation | Under ALL **every** applied step of the transaction at k beat its predecessor, since the search applied it. A step that does not is a discrepancy (I4 for D8). It is not relabelled as unavailable. One bit a step does not verify the weights: the two computations must also agree on the contradicted counts, the pooled trials, the price, the exact comparison and the totals of both sets |
| Amount and coverage | Beside each comparison: the number of records in ALL and in POST, and for each parameter that either document of the step holds, its trials at each use in both sets. A parameter that the step removes has a before side and no after side |
| Output | Per factor: the selected step qualifies on POST; it does not, by contradictions or by weight; indeterminate, with the reason; and the coverage over all first losses. Under D-stat (a), ALL is a reconciliation and the POST classes are reported inside each arm |
| Permitted conclusion | For the selected pair: leaving out the prefix through first recovery did, or did not, change qualification. "Qualifies on POST": the prefix was not needed, and L2 is contradicted for that pair. "Does not": the prefix was needed. That is in line with L2 and does not isolate the reuse of data, because amount, support and the contradicted counts all change with the prefix. It does **not** follow that a rule using fresh evidence would have taken or refused the step: another candidate can rank first, and a different first step changes what is available later. The later records were part of what selected the step, so they are no independent holdout. No estimate of preventable losses. Nothing on the performance, power or error bound of FRESH or of Theorem C. No comparison of policies |
| Gate | D8, reported apart |

### 2.6 D-stat: option (a), by the project owner's decision

1. *Census.* A count with its denominator over the fixed stored population carries no interval and
   is worded "in the stored units". Tables are given per arm, and per arm and start, side by
   side. No difference between arms is computed, and no sentence compares arms. Statements inside
   one arm and statements that a case exists are not comparisons.
2. *The count RI 3 asks for.* For each data set: the hypotheses that T14 or T15 tested on it, and
   the comparisons added here (none under option (a)).
3. *Registered intervals* of T15 are cited as they are, with their original meaning. The "share
   relapsed" interval is an exact interval over units [S: `recovery_table`; ADR T15, 14.1].

**Option (a), adopted (project owner, 2027-01-01):** points 1 to 3. RQ3 is a description.

**Option (b), considered and not adopted:** (a) and one named contrast. It is specified before
the interval is chosen:

- *Outcome:* per unit, 1 if it recovered at some look and later deployed a model that is not
  recovered, 0 otherwise, also for a unit that never recovered. It measures acquisition and loss
  together. It does not isolate retention among comparable acquisitions.
- *Contrast:* S0 at 19 less S0 at 100, paired by unit. It concerns those two arms only, and its
  motivation is post hoc.
- *Estimand:* within each of the 30 fixed starts the mean paired difference over its streams;
  then the equal-weight mean over starts.
- *Uncertainty:* over new streams at those starts. Pairs are kept. Units are resampled within each
  start, as T15's registered procedure does [S: `tests/t15_stats.py::drawn`], after the protocol's
  seeds have been read to check which draws are shared; shared draws are kept together. The seed,
  the number of resamples and the treatment of a start whose differences are all zero are written
  in the protocol. A version with the start as the unit is a sensitivity analysis. No calibration
  guarantee of T15 is inherited.
- It does not support the word "largely". No test and no p-value.

**Option (c), considered and not adopted:** a relaxation of RI 3 for descriptive work. It needs
an owner decision that names the rule.

For T14 under any option, streams shared across arms and injections are kept together.

### 2.7 Where a counterfactual reading stops

In T14 the evidence is a fixed stream that no decision of the learner changes, so "the model after
the first applied patch" is an exact object on that evidence. In T15 the deployed model gates and
plans the episodes that follow. So, for a T15 unit, the first look at which another choice would
have been deployed is marked, and the reading stops there: up to that look the analysis states
what was available and what its evidence was on the stored prefix. After it the stored tail shows
nothing about the other path, and the entry is U.

### 2.8 The candidate for protection after adoption (D7)

**Candidate: Result C** (paper 1, sections 5.2 to 5.7 and 6.6). **Proposed**; drafted and reviewed
by AI systems; not independently verified. It is stated at two levels.

*The abstract statement.* The setting is P2, P3 and P5 of T15 and Assumption E, a fixed
environment. An **epoch** begins at a successful publication that changes the head structure;
several edits published together are one transition. A refit alone, a failed deployment, and a
document that exists only inside a look and is never published do not begin one; a return to an
earlier structure begins a new one. The start τ_k of an epoch is a stopping time. Epoch k has an
allowance α_k that is known at τ_k, and the allowances sum to at most α_acq on every path. Inside
an epoch each **route** is registered at a stopping time σ ≥ τ_k with a weight; routes are
numbered in the order of registration; the weights of an epoch sum to at most one, and a route
with no allowance or weight is inactive. The route's weight, its documents and every tuning
quantity are known at σ, before any record the route scores. Its statistic equals 1 at σ and is
computed from the records after σ and from quantities known at σ. Its protected null is a
condition whose truth, under the fixed law, is determined by what is known at σ; the learner need
not be able to tell whether it holds, and a condition on the states visited later, or on what
survives later, is not admissible. A route is **valid** when a nonnegative process that equals
one up to σ, is a supermartingale under the null from σ on and is frozen at the end of the epoch
dominates its statistic. A route crosses when its statistic reaches 1/(α_k w). Then: (i) the
probability that some route whose protected null is true crosses, in any epoch, is at most α_acq;
(ii) for each epoch k, given the past at τ_k, the probability that such a route of that epoch
crosses is at most α_k. The proof needs the conditional law of each record given its past and the
supermartingale property of each route. It needs no independence between routes, epochs or
records, and calibration of each route taken alone would not be enough [S: paper 1, 5.2, 5.3].

*The forward construction.* A forward route tests a candidate against the head on the records
after its registration. Its protected null is "the head H_k is law-correct". Its validity needs
the head's full conditional law and complete records with the true states, and it rests on the
deployed gate being the head's during the epoch. That is a requirement of this construction and
not of the abstract statement.

| | |
|---|---|
| Covers | Routes with a true protected null: additions tested against a law-correct head; routes registered late, also from a language model; a sum of entries with one common null (C′); entries with different nulls that are all true (C″); a funded removal or merge route with its own null, if Result D is claimed. A sum with an entry whose null is false can cross through that entry: the crossing is then evidence against the intersection and does not reject the true entry |
| Probability zero under a law-correct head with complete, trustworthy records | R1 (rollback on a contradicting record), the segment check, and the forced repair. Two conditions: no later record is impossible under the head, which is law-correctness; and no retained earlier record is, which holds because attempts are drawn from the deployed gate and applicability does not shrink. A head published while it contradicts a retained record stays pending or unresolved: a correct future does not clear an old contradiction |
| The combined 0.02 | An upper bound for the union of two crossing events: Theorem A's for the start head and Theorem C's for true-null routes after a publication. An illustration. Not a rate, and not a bound on leaving a correct head. It supposes that the start ledger is funded once |
| **Open exit: R2** | Event: a funded route with a true null crosses, or the reverse test fires on one of N pairs. Bound: min(1, α_acq + 0.05 × E[N]). A pair is an eligible, non-nested, provisional tested change on a fresh segment under a law-correct protected head, counted when the segment starts. The risk period for one head is its spell up to its first exit; for a unit, every such spell. The expected count is not replaced by the count that was seen |
| **Open exit: W** | The withdrawal deploys the reduced model at once. Its 59 clean trials are a registered count and not a test with a controlled error; no calculation gives the probability that a withdrawal opens or becomes permanent |
| Not covered | An unfunded transition; a historical ledger that is resumed; a chain of changes inside one look, which needs a rule mapping it to routes; a head that is only nearly correct; a changing environment; learning from public observations; power. A failed deployment keeps its registrations and spent weights, so it is not a free restart. The result bounds routes. It does not by itself ensure that a correct deployed head is kept, and it says nothing about a gain from testing on fresh evidence |

**The rule and its implementation are different things.** The rule is on paper. T15's S1 does not
implement it: S1 resumes a structure's ledger and scores swept entries from record zero, and its
own guarantee is Theorem A, for one fixed structure and unconditionally. That S1 lost none of its
568 units at risk is an observation about S1 and is no evidence about Result C. The thirteen
points at which paper 1 assumes T15's behaviour (its section 9) have not been checked against the
accepted code. In this phase the argument is stated with its assumptions and limits and is not
implemented, enumerated or tested.

**O10, open.** Options: the target (routes, or the head); the combined level (at most 0.02 for two
specified events, or a shared 0.01); the schedule of allowances (α_acq/(k(k+1)), or an equal split
under a cap of 12); the split between additions and removals; the margin (0.05 or 0.10); R2 (give
it a route; keep it at 20 and state the bound; limit the claim to heads whose tested changes are
permanent or nested); W (keep T15's rule and report it as a count; replace the permanence
criterion by a funded route; test first and deploy after); whether an approximate restriction may
ever be deployed. Recommendation, conditional on SQ4: Result C at the level of routes; R2 kept at
20 with its bound stated; W kept as T15 has it and reported as a count; the 0.02 shown as an
illustration; everything else deferred. This changes nothing in T15. Any other option changes
T15's rule and needs its own decision and ADR.

**O2, open: the human reading.** One proposition of paper 1 was found false and corrected, and the
last corrections were not read again. Whether a named human reader checks the proofs, and who, is
not decided. The smallest reading that supports stating Theorem C as a proposition with a proof:
Lemma 2 (and Lemma 1 where the R2 bound is stated); the construction and the validity of forward
routes (5.2); all five steps of the proof in 5.3. C′ or C″ is added only where the claim uses it,
and D1 to D3 only if Result D is claimed. Without a reading the thesis says "proposed; drafted
and reviewed by AI systems; not independently verified", and nothing else rests on it. Stating a
theorem is not verifying it, implementing it or showing that it is new. No novelty is claimed
without a check of the literature, which belongs in the private repository. No further general
round of proof review by an AI system is proposed.

### 2.9 Integrity

| Rule | Applied here |
|---|---|
| RI 1 | Every input is inspected data. Nothing is reported as a fresh test. Every number names its set. The readers and the arithmetic are accepted on constructed cases, refusals included (2.4, step 3) |
| RI 2 | The true document is read for the family comparison, and in A6 to select the step; it enters no score. The true states in T15's records are a privileged input of that evidence (ADR T15, decision 12) and enter A6's comparison. Both inputs are named. No learning claim rests on these results |
| RI 3 | No new hypothesis is tested. Comparisons are treated as D-stat decides. For each data set the hypotheses tested on it before and the comparisons added here are counted and reported |
| RI 4 | The four states for every explanation of 2.2; classes for what cannot be separated; conclusions per evidence set and exploration policy |
| RI 5 | These analyses concern semantic recovery. Return is cited only, and no claim passes from one to the other |
| RI 6 | For **each new result file**: committed inputs with digests; a deterministic script with no clock, path or set order in its output; the budget recorded before and as used; two independent regenerations, byte for byte, before it is reported (`/regenerate-check`); versions recorded; every reported number recomputed once as 2.4 sets out (`numbers-auditor`) |
| RI 7 | A gap stays a gap and is reported first. No file of T14 or T15 is edited. A failed pass is kept |
| RI 8 | Rules, selections, denominators, table shells and the preflight report are committed before the output they govern |
| RI 9 | No final-evaluation run is made. Its order is kept where it applies: protocol first, outputs committed before the audit reads them |

**Cited, or newly calculated.**

| Cited as verified (V): no new file | Cited as historical (H) | New calculation: a result file under RI 6 |
|---|---|---|
| T14's end-of-run counts. The counts of recovery and loss of both T15 sets. 25 unrecovered of 150. The production verification of both T15 sets | The split "23 and 2"; 0.03 to 3.45 and the median 0.41; 24 or 29; 0.0; 75 of 80 and none of 25; 124 to 203; 48.342 against 48.316; the returns 1.3629 (S1) and 1.3634 (S0 at 1,000); "in 22 of 23" | Every table and trace of A1 to A6 |

A verified count that a new file also derives is a regression check: a mismatch is an integrity
stop. A historical figure that a new file corrects is a finding.

**Versioning.** Each result file carries a schema version, the digests of its inputs and the
commit of its script. A reported file is not edited afterwards; a correction is a new version
beside it with a dated note.

**Stop conditions, fixed now.** An input digest differs, or a file that a manifest names is
absent. A verified count or an authenticated stored value is not reproduced. A delivered module
or a stored file would have to change. A process would need more than its memory cap: the owner
is told, with the numbers, before anything is changed. A regeneration differs: everything is
kept. A history is missing: the entry is U, and no learner is run.

**DEBT-T15-RUN-LOGS, carried forward.** Its cleanup is named for "the harness of the next phase
that makes a long run". T16A makes no long run and no solve, so the debt is not closed here. The
lessons of 2026-12-31 are applied now:

- *Records named.* For every pass: the result files; a run log (command, commit, input digests,
  start, end, exit code); a resource log (wall time, processor time, peak memory); the comparison
  of each regeneration; the audit's output. Each is named in the protocol with its file and the
  code that writes it.
- *Preflight of the records.* Before the first pass whose records count, a short pass with the
  same command and options on a small fixture must leave every named file. A check opens each one
  and refuses to start when one is missing, empty or unreadable. Fixture mode is not used on
  registered data.
- *Completion.* A pass ends by writing a last record that lists its files with sizes and digests.
  The regeneration comparison, the audit and any report start only through a script that has read
  that record.
- A report names a record as kept only after the record was opened.

### 2.10 Profiles, deliverables, and the gate G-16A

The gate is G-16A. It was fixed on acceptance, on 2027-01-01, with the profile **Minimum**, the
add-on D8 (A6) as conditional under term C, and the permissions of 2.3.

**Deliverables.** For a deliverable with data, the population is the complete list of its expected
keys. The protocol fixes it by rule, and the structural preflight enumerates it before any
outcome pass. No row leaves it: a row with a missing field stays, with its reason (term A). A
deliverable is **delivered** when every required field below is of class R or S, or is n/a, for
every row of that population; its checks hold; and its coverage table is shown. A partial table
may be reported with its coverage. It does not satisfy a required full census, reproduction,
selection or paired trace when the missing field could change that answer.

| | From | Population | Required content |
|---|---|---|---|
| **D1** | A5 | All 740 × 5 expected unit-arm keys of stratum E in the final set (term A) | The joins; acquisition; the exposure before the first loss in episodes and in looks, with failed looks placed; total recovered episodes; losses, returns and the status at the horizon; counts over all units and over the at-risk units; the table by arm and start; reconciliation with the verified counts |
| **D2** | A1 | 600 runs (Traces: the 200 runs of arm S) | Every applied step rebuilt and its digest checked; the family flag at every step; Panel A with its identity and the end counts; Panel B with all its flags; the operation kinds of every gain and every loss; further edits; the reason of the end |
| **D3** | A2, T0 | The run chosen by the rule of A2 from Panel A's endpoint losses of arm S | The rule applied to its whole population; the checked chain; the breaking patch; the stored tie facts. It says which of these holds: the described case was found; no exact match and the fallback was used; no case; a defined gap |
| **D4** | A3 | Units 35 and 36, both (term A) | Both traces at tier E through the horizon, failed looks included, aligned by episode count; the three first differences; tier C for the relaxed case in its two blocks |
| **D5a** | A4 | The 25 units | For each: its class from events; the label counts of tier C; the structural answers with K4's columns; the withdrawal condition at the horizon |
| **D6** | A2, N1 | The run of D3 | The stream made again; the scores and the order's comparison at **every** applied step; the stream digest equal in both regenerations |
| **D7** | 2.8 | No data | It is delivered when the statement of 2.8 stands in the record and in the summary with its assumptions, its open exits, what it does not transfer to, and its actual review status. Its test is the written statement, whether or not a human has read the proofs; the status says which |
| **D8** | A6 | Every first deployed loss under S0 that D1 finds in the final set, per factor, the indeterminate cases included (term A) | The denominator; the selected step with the crossing convention; the reconciliation of every applied step under ALL; the comparison on POST with the condition that decided; amount and coverage; an empty factor with its denominator and reason |
| **D5b** | A4, tier P | Fixed by its amendment | Fixed by its amendment |

**Profiles.** The owner chose **Minimum** at acceptance. The other two columns record the options
considered.

| | Traces | Minimum | Core |
|---|---|---|---|
| D1 | — | mandatory | mandatory |
| D2 | arm S only, mandatory (D3 selects from it) | mandatory | mandatory |
| D3 | mandatory | mandatory | mandatory |
| D4 | mandatory | mandatory | mandatory |
| D5a | — | — | mandatory |
| D6 | — | — | mandatory |
| D7 | mandatory | mandatory | mandatory |
| Permissions needed | P1, P4(a) | O8, P1, P4(a), P5(a) | those of Minimum, P2, P4(b), P7 |

A T14 trace cannot be chosen without a scan of arm S, since no stored run is named anywhere in
the record. So the smallest gated profile includes that scan. Below it lies only the writing
fallback, which is outside the gate: the T15 account from verified numbers, with summaries of
what the record already says, each marked as historical. It makes no new result file.

**Add-ons.** Each is chosen at acceptance, has its own permission and its own delivery state, and
does not enter the verdict. Chosen at acceptance: D8 (A6), as conditional. No other add-on.

| Add-on | With | Permission |
|---|---|---|
| D8 (A6) | Minimum or Core. Not with Traces, which has no D1 | P5(b), P6 |
| The validation set as a secondary A5 set | Minimum or Core | P4(c), O8 for that set |
| The side units 143, 86 and 178 at tier E | any profile | P4(b) |
| N2 | Core | P2, P3 |
| D5b | Core | P8; its own amendment |

An add-on whose protocol has been committed is reported with its state; it is not dropped
silently. If time is short, add-ons that have not started yield in this order: N2; the side
units; the secondary set; D5b; A6 last.

**Reducing a profile.** The profile is chosen with the calendar, before it binds. Afterwards the
owner can reduce it only by removing deliverables whose outcome passes have not started, with the
reason recorded. A deliverable whose outcome pass has started stays in the verdict with its
state. A reduction respects the dependencies: D3 needs D2 for arm S, and D8 needs D1. So an
output that has been seen cannot be used to choose a smaller gate that passes. A mandatory
deliverable does not yield to an add-on. Under term A the original profile and its status are
preserved in the record, the reason is documented and independent of the findings, the summary
reports the scope actually completed, and the original profile is never reported as met for a
reduced package.

**Integrity items. Each applies to every file that is reported.**

| # | Item | Measure |
|---|---|---|
| I1 | Identity of the inputs | Every input blob equals the one at `7e6b1d1`. For a T15 set the chain of its four manifests holds over all fourteen members (`check_seals`), and every reading finds the sealed sha256. For the T14 files the published sha256 values hold. A member that is absent or differs fails this item. The production verification of each T15 set is cited from the record and is **not repeated**: this item shows that the bytes are the verified ones and shows nothing more |
| I2 | Protocol first | Each pass has its part of the protocol committed before it starts. The preflight report is committed before every outcome pass it governs |
| I3 | Records kept | The preflight and completion checks of 2.9: 0 violations |
| I4 | Authenticated reconstruction | Wherever a stored object is rebuilt or a verified count derived again, it equals the stored value for every unit covered: 0 mismatches |
| I5 | Reproducibility | Two regenerations equal byte for byte. The independent recomputation finds 0 mismatches, in the values and in the coverage counts |
| I6 | Standing gates | The full gates pass on the final tree |

While the work runs: a failed check withholds the claims it covers. If the cause is in the new
code, a corrected version runs and the failed pass stays in the record. If the cause is in a
stored file or in delivered code, the phase stops for the owner; it may be a defect of an earlier
phase, which is a separate decision.

**States of a deliverable.** Exactly one of: `Delivered`; `Not evaluable (defined gap)`, when a
required field is a gap of kind G2; `Not evaluable (no case)`; `Not delivered`, for anything
else.

**Verdict at closure, applied in this order.**

1. An integrity item that applies has failed and is unresolved, or a required check was omitted,
   or something was reported in breach of a check: **not met**. This includes a failure of I6
   when nothing was reported.
2. Otherwise, some mandatory deliverable has the state `Not delivered`: **not met**.
3. Otherwise, some mandatory deliverable has a state `Not evaluable`: **not evaluable**.
4. Otherwise every mandatory deliverable is `Delivered`: **met**.

"Met" says that the required evidence is present and checked. It does not depend on what the
evidence shows: a result that contradicts [G] or an explanation of 2.2 is a delivered result. A
missed gate stays missed.

**Add-ons and the verdict.** An add-on that was not attempted is neutral. When an integrity check
of an add-on fails, its results are withheld and the failed passes are kept. If the cause is
confined to the add-on's own code, the verdict is not affected and the failure is reported. If
the cause lies in a shared reader, a shared input, a stored file or delivered code, rule 1
applies until it is resolved.

**The rule on cases (all hypothetical).**

| Case | Outcome |
|---|---|
| D1 gives the horizon status only | Required fields are missing and no gap is defined: `Not delivered`; **not met** |
| D2 is complete and shows no endpoint loss in arm S | D2 `Delivered`. D3 `Not evaluable (no case)`. **Not evaluable**, and the summary leads with the zero, which contradicts the premise taken from [G] |
| A look body's hash cannot be rebuilt | By design (G1). No authentication by that hash is attempted; tier E authenticates by events and document digests. No effect |
| A rebuilt document's digest differs from the stored one | I4. The deliverable stops. New code: corrected and repeated. Otherwise the owner. Unresolved at closure: **not met** |
| A file that a manifest names is absent | I1 fails. The phase stops for the owner. Nothing from that set is reported |
| The preflight finds a required field absent for three units, in a way the writer's design allows | G3 applies to the field. The three rows stay in the population with their reason (term A). Where the missing field could change a required census, reproduction, selection or paired trace, that requirement is `Not evaluable (defined gap)`; a partial table may be reported with its coverage |
| Unit 36's trace cannot be rebuilt from the stored events and unit 35's can | D4 requires both (term A). `Not evaluable (defined gap)` if a defined gap is the cause, otherwise `Not delivered`. The trace of unit 35 may be reported with that state |
| The preflight finds no patch histories in the T14 block | D2 and D3 are `Not evaluable (defined gap)`. The phase stops for the owner before any outcome is read (2.11) |
| Core, and D5a holds events only | Counts and structural answers are required and no gap is defined: `Not delivered`; **not met** |
| The full gates fail on the final tree and nothing was published | Rule 1: **not met** until resolved |
| After D1 is read, the forecast no longer fits | The owner may remove deliverables that have not started. D1 stays in the verdict. The summary says first that the profile was reduced, and why. The original profile is recorded as reduced and is not reported as met (term A) |
| A6: the transaction at the loss has four steps and two crossings | The last crossing is scored and the first is shown apart; the unit is flagged. If an applied step does not qualify under ALL: I4 for D8, its results are withheld, and the shared reader is assessed |
| A6: factor 1,000 has no first loss | That cell has no case and is reported with its units at risk. The other cells and the gate are not affected |
| A complete result that is negative: the stored runs do not give 187, 69 and 51; or every first loss also qualifies on POST | `Delivered`. **Met** |

**What stays answerable when something is not.**

| Not evaluable | Still answerable |
|---|---|
| D2 | RQ1 only as the verified end-of-run column. RQ2a, RQ3 and RQ4 are untouched |
| D3, no case | RQ1 for the population, by D2 |
| D4 | RQ2a only through the record's historical account |
| D8 | RQ3; L2 is "not enough evidence" |

### 2.11 Calendar and budgets

One primary work stream. WSL with 16 GB on a 32 GB host is the resource envelope. Nothing is
solved, so T15's solver limits do not apply. What applies: at most two processes, each under an
address-space cap of 4,000,000 KiB; scratch kept outside `/tmp`; large files read as streams. The
record preflight notes total memory, storage for two scratch copies and the margin left. Inputs
are committed: T14 about 12 MB, T15 validation about 25 MB, final about 113 MB [I]. The archives
outside the repository are not needed and are not touched.

**Work, in researcher-days. All are assumptions [A]; nothing was timed.** Figures marked "plan"
are the planning edition's; the others are this record's own estimates and have no measured
basis. No common check is counted twice.

| Work | Basis | Traces | Minimum | Core |
|---|---|---|---|---|
| Protocol, offline cases of the readers, structural preflight, record checks | this record | 0.5 to 1 | 0.5 to 1 | 0.5 to 1 |
| D1 | plan 0.5; the exposure measures are added | — | 0.5 to 1 | 0.5 to 1 |
| D2 | part of the plan's 3 for A1 to A3 | 1 to 1.5 (arm S) | 1.5 to 2 | 1.5 to 2 |
| D3 | same | 0.25 to 0.5 | 0.25 to 0.5 | 0.25 to 0.5 |
| D4 | same | 0.5 to 1 | 0.5 to 1 | 0.5 to 1 |
| D5a | part of the plan's 3 for A4 | — | — | 1.5 to 2 |
| D6 | this record | — | — | 0.5 |
| D7 | no new drafting | 0 | 0 | 0 |
| Two regenerations and the independent recomputation | plan: 1 to 2 for all Core tables | 0.5 | 1 | 1.5 to 2 |
| Closing read and audit of the numbers | plan: 2 | 1 | 1.5 | 2 |
| Full gates, CI, pull request | this record | 0.5 | 0.5 | 0.5 |
| **Sum** | | **4.25 to 6** | **6.25 to 8.5** | **9.25 to 12.5** |

A6 adds 1.5 to 2, with its offline cases, its regenerations and its recomputation. The T15
account before T16A is 1 day [P].

| Package, with the T15 account | Research days [A] |
|---|---|
| Traces | 5.25 to 7 |
| Minimum | 7.25 to 9.5 |
| Minimum with A6 | 8.75 to 11.5 |
| Core | 10.25 to 13.5 |
| Core with A6 | 11.75 to 15.5 |

Other add-ons: the secondary A5 set, 0.25 to 0.5; the side units, 0.5; N2, 0.25; D5b, not priced
until its amendment. Not priced anywhere: a human reading of the proofs, which is the reader's
time; the T16C table; any door work; thesis writing in January.

**Calendar.** Assumptions: a week of Monday to Friday; no holiday or absence; a start only after
this record is accepted, so each weekday of delay is one weekday less. A week of Sunday to
Thursday moves single days; which applies is part of O2. Research days are the weekdays less two
to five for recovery, handover and writing.

| First working day | Governing date | Weekdays | Research days | Fits | Does not fit |
|---|---|---|---|---|---|
| Monday 4 January | 17 January | 10 | 5 to 8 | Traces, unless the days are at their lowest and the cost at its highest. Minimum only with the cost at its lowest and the days at their highest | Minimum with A6 |
| Monday 4 January | 23 January | 15 | 10 to 13 | Minimum. A6 with it, unless the days are at 10 and the cost is above them; the overrun is then up to 1.5 days, and the release rule defers A6 | Core, except at the edge |
| Monday 4 January | 31 January | 20 | 15 to 18 | Minimum with A6, with 3.5 to 9.25 days left. Or Core, with 1.5 to 7.75 days left for every other Core part of the plan | Core with A6 at the unfavourable end; the plan's whole Core at the unfavourable end |
| Monday 11 January | 17 January | 5 | 0 to 3 | The writing fallback, if a research day is left at all | Every gated profile |
| Monday 11 January | 23 January | 10 | 5 to 8 | As the first row | As the first row |
| Monday 11 January | 31 January | 15 | 10 to 13 | As the second row | As the second row |

The recorded research freeze is 17 to 23 January. The project owner decided on 2027-01-01 that
23 January governs planning, as the working research cutoff (Part A). The rows for 17 and 31
January record the options considered, and 31 January stays a proposal (O3, SQ2). February
is for writing: 1 to 7 the complete draft, 8 to 14 supervisory reading, 15 to 25 revision and
citation checks, 26 to 28 submission. Nothing is borrowed from it.

**Order of the outcome passes** under Minimum: D1, which is timed; D2; D3; D4; then D8 if it is
released. Under Traces: D4, which is timed; D2 for arm S; D3. The protocol part of D8, with
its selection, its arithmetic, its failure rules and its table shells, is committed before D1's
first outcome pass, because D1 shows the population that D8 selects from (term C, step 1).

**The release of A6 (term C),** fixed before any of its results exists. Four steps, in this order.

1. *Before D1.* The protocol part of D8 is committed: its selection, its arithmetic, its failure
   rules and its table shells. The ordinary structural preflight stays within the mandatory
   permissions and makes no claim to have validated the transactions that D8 will select.
2. *After D1 is timed.* A forecast is made that includes all remaining mandatory work, the checks
   of A6, both regenerations, the independent recomputation and the audit, and the reserve,
   against the governing date. If it does not fit, A6 is deferred before any further work on it
   is incurred, and the record says so. The release is the project owner's decision, at the
   second stop of this section.
3. *If the forecast fits and the owner releases it: readiness.* Work within the named D8 paths
   starts. The two computations are implemented and tested on constructed cases. Then P5(b) is
   used for a limited check of the transactions that D1 selected: their links, the necessary
   document references, the change events and the window boundaries. That check is recorded
   before any historical pairwise score is computed. P6 covers the reconciliation under ALL of
   every applied step at k and the specified POST comparison or comparisons.
4. *Only after those checks pass* does D8 compute historical scores, and after the mandatory
   outcome passes. A technical gap, a failed test and a mismatch each have their recorded
   consequence; a failed reconciliation under ALL is an integrity issue. No outcome of D8
   determines its release. If A6 is deferred, Minimum remains valid.

D1's timing informs the common costs of one result file; the scoring work of A6 is forecast
apart.

**Conditions for expansion.** Core: SQ2 answered yes, **and** a measured forecast that fits with
the reserve, **and** P2, P4(b) and P7. D5b: Core, P8, and its amendment. A prospective
comparison: 2.12.

**Where the work stops for a decision.**

1. After the structural preflight, if a mandatory deliverable would be not evaluable for its
   whole population. No outcome has been read at that point.
2. After the first outcome pass is finished and timed: the forecast of the rest, and the release
   or deferral of A6. If the mandatory remainder does not fit the governing date with the
   reserve, the owner decides on a reduction before any further outcome pass starts.
3. At an integrity stop whose cause is a stored file or delivered code.
4. When a process would need more than its cap.
5. On Sunday 24 January, a check of capacity and of chapters drafted, for work still open (O5).
6. At the research freeze: no new analysis starts. What is open is reported as it stands.
7. At the end: a dated summary in the running record, the gate judged as registered, and a stop.

### 2.12 A prospective comparison is gated apart, and what this phase gives to that decision

A claim about changing the policy after an adoption needs a fresh prospective study. It is not
part of this record. It needs O11, the answer to SQ1, an independent forecast, its own ADR and
its own registration on data that no rule has seen. Nothing in this phase prepares code for it.
If supervision requires it, the owner is given a costed choice of what it displaces. A powered
door test answers a different question and is, by O6, the first conditional extension.

The plan fixed a table by which A5 decides which later question comes first (plan 3.2). This
record does not carry that table over, which is a change to the plan. There are two reasons. Its
first row, "strict rules still lose recoveries", is already true of the accepted record at factor
100: 17 of 703 units at risk were lost, each at a successful later look. And its words
"adequate", "few" and "too low" have no fixed meaning; a threshold written now would be written
with the counts in view.

In its place, O11 is a judgement of the owner, recorded with its reasons, on four stated inputs:

1. *What supervision requires* (SQ1). Unless supervision requires a new powered study of whether
   a learner should stop, continue on all data or continue on fresh data after an accepted
   change, no stopping comparison is planned.
2. *The event rate.* D1 gives, per arm, the exposure before a loss, the first losses, and the
   successful looks at which a loss could have occurred. A design would be sized from them. They
   are inputs to a forecast and not evidence for a conclusion.
3. *The mechanism.* D2 gives the operation that undoes a repair in T14. D8 gives whether recorded
   losses need the earlier records. If the recorded pairs usually still qualify, removing the
   prefix alone seldom reverses those particular comparisons. This can motivate studying
   alternative selection or thresholds. The effect of changing the learner's policy remains
   unknown. If most need the prefix, SAME against FRESH is the contrast the evidence motivates.
   Either reading motivates a design; neither predicts its result. A positive POST comparison
   does not establish the winner of a new search.
4. *The cost against the research freeze,* by an independent forecast.

No subgroup or threshold is searched for a favourable contrast [P 3.2].

## Scope

For the accepted package: Minimum, with D8 (A6) as a conditional add-on. Another profile or
add-on names its paths by an amendment before its work starts.

| Path | New or changed | Envelope line | Content |
|---|---|---|---|
| `tests/t16a_inputs.py` | new | 2 | Input identity; the readers of the named files; the structural preflight; the run log, the resource log and the completion record |
| `tests/t16a_t14.py` | new | 2 | D2 and D3 |
| `tests/t16a_t15.py` | new | 2 | D1 and D4 |
| `tests/t16a_rescore.py` | new | 2 | D8. Written only from step 3 of term C on |
| `tests/t16a_audit.py` | new | 2 | The independent recomputation. It imports no other `t16a` module |
| `tests/test_t16a_inputs.py`, `tests/test_t16a_t14.py`, `tests/test_t16a_t15.py`, `tests/test_t16a_rescore.py`, `tests/test_t16a_audit.py` | new | 2 | The offline cases, refusals included, and the pins of the new result files. In the default suite; offline. `tests/test_t16a_rescore.py` only from step 3 of term C on |
| `docs/thesis/results/t16a/protocol.json` | new | 3 | The protocol. Each pass's part is committed before that pass |
| `docs/thesis/results/t16a/schema.json` | new | 3 | The report of the structural preflight |
| `docs/thesis/results/t16a/d1_final.json`, `d2_t14.json`, `d3_trace.json`, `d4_traces.json` | new | 3 | The result files of the mandatory deliverables |
| `docs/thesis/results/t16a/d8_rescore.json` | new | 3 | Only when the checks of term C, step 3, have passed |
| `docs/thesis/results/t16a/logs/` | new | 3 | For every pass: the run log, the resource log, the comparison of each regeneration, the completion record, the audit's output; for D8, the record of the limited check of term C, step 3 |

Nothing under lines 1 and 4 to 7. Not changed: any `pomdp/` module, any file of an earlier phase,
any stored result or answer, `runtime/`, `shared/`, `app/`, `kit/`, `maaos/`, `domains/`,
`julia/`. No new dependency. Delivered modules and earlier harnesses are imported unchanged. If
an analysis shows that a delivered module must change, the phase stops for a separate decision.
The phase's own records need no line: this record, the running record, the roadmap, the
suite-count pin.

## Data, arms and budgets

No data are drawn and no arm is run. Sets read, each under its permission: T14 Final A; T15
validation; T15 final. All are inspected evidence. The known cases and regression rows enter no
number. The true document and the true states of the records are named privileged inputs. No
oracle arm. Budgets: 2.11. A failed or interrupted pass is kept and repeated from its committed
inputs; nothing is redrawn, because nothing is drawn.

## Limits and debt

- One domain, privileged states, a fixed interface, inspected data, clustered runs. The inference
  is about the stored units.
- The traces are illustrations chosen by rule or by outcome. Under Minimum one unrecovered unit
  is traced, with its contrast.
- T14's evidence is at factor 19 and 20 episodes, with different limits of patches between arms.
- A6 describes whether recorded comparisons still qualify without the earlier records. It is not
  a comparison of rules, and it does not isolate the reuse of data from the amount of data.
- The recomputation is independent in its coding and arithmetic. It shares the meaning of a
  document with the primary computation, and the family comparison is used as a definition.
- Result C is a bound on routes for a rule that is not implemented, reviewed by AI systems only
  unless O2 decides otherwise.
- DEBT-T15-RUN-LOGS: carried; cleanup with the first part that makes a long run.
- DEBT-T15-NO-RESTRICTION: carried; not closed by a test on paper. Cleanup: a later part of T16
  under its own ADR, after O10.

## Gate

G-16A, fixed on 2027-01-01 with the profile Minimum. Its definition is decision 2.10 and is not
repeated here: the deliverables D1, D2, D3, D4 and D7 with their required content; the integrity
items I1 to I6; the four states of a deliverable; the ordered verdict rule; the rule on cases. D8
is reported apart and does not enter the verdict.

Every item is the phase's own: none measures a requirement of the supervisor's text directly
(Context). The gate's claim is none of structural recovery, equality of meaning or planning
performance. It is that the required evidence is present and checked, and no verdict depends on
what the evidence shows. So no forecast of a result is stated. The forecasts of effort are in
2.11 and are assumptions. The checks that needed no run were made before acceptance by reading
source; they are the table "What the stored records hold" of the Context. What they leave open is
settled by the structural preflight, before any outcome is read.

## Decisions of the project owner, made and open

Made on 2027-01-01: Part A, A.1. Decided earlier and unchanged: O1 (the Core order), O6 in part
(the registered door test first among the conditional extensions), O19 (the paper work,
delivered). Open before the argument of 2.8 is reported as more than "proposed": O10, O2 and SQ4.
Open and outside this record: O11 with SQ1 (2.12); O3 and O5 with SQ2; O4 for the order after
T16A; O7; O12 to O15; O17; O20.

Made on 2027-01-02: the acceptance of the phase as delivered and the merge (see Status). It settles
none of the decisions listed here as open.

## Amendments

### M1. The selection of D3, where decision 2.5 (A2) left a reading open (project owner, 2027-01-01)

Decided before the protocol was committed and before any stored result of T14 or T15 was opened. The basis is the
closing read of the protocol: on constructed populations, readings that all comply with A2 selected different runs.

| Point of A2, "Selection" | Decided | Option not taken |
|---|---|---|
| Step (2), frequency | Runs are counted: a kind counts once for each run whose breaking patch holds it | Counting operations, repetitions included |
| Step (2), kinds that compete | `add_parameter` and `remove_parameter` do not compete, since they accompany a change and do not say what it is. The other kinds of the closed list compete, in its order; the derived kinds do not. This narrows "the closed list" for the fallback only: a patch is still reported with its whole group | All kinds of the closed list |
| Step (1), "sets one label as certain" | Any operation that writes such a distribution on an outcome of `CooperateOpen`: `split_case`, `set_distribution` or `add_case` | `set_distribution` alone |
| "First by injection and stream" | The injections in the order of T14's harness; the streams in numeric order | The injections by the alphabetical order of their ids |

Confirmed by the project owner on 2027-01-01, before the protocol was committed, with two clarifications:

- The exclusion of `add_parameter` and `remove_parameter` holds for the frequency selection of step (2) and nowhere
  else. Every original operation of every patch is kept and shown in the output of D2 and in the trace of D3.
- A breaking patch of arm S that holds no other operation is an inconsistency. It is investigated and reported with its
  run and its whole group. It is never dropped silently, and no selection is made over the remaining runs.

Nothing else of A2 changes, and neither the Scope nor a gate item does.

### M2. The decisions of the second stop (project owner, 2027-01-01)

Taken after D1 with its regenerations and its recomputation, on the forecast of the running record, and before any pass of
D2, D3, D4 or D8.

| Point | Decided | Option not taken |
|---|---|---|
| D8 (term C, steps 2 and 3) | Released for **readiness**: the two computations on constructed cases, then the limited check of the selected transactions under P5(b), recorded before any historical score. Historical scores under P6 only after that check has passed and the passes of D2, D3 and D4 are made. D8 stays outside the verdict | Deferral |
| Reserve of the forecast | As large as the mandatory remainder | Half of it |
| State of D4 when one of the two units has no forced repair of category F1 | The population is not empty, so D4 is `Delivered` if every other required field is. The summary says first that tier C has no case for that unit and that K1 and K5 cannot be judged there | `Not evaluable (no case)` |

The profile stays Minimum. Neither the Scope nor a gate item changes.

## Verification of this record

Nothing was executed and no result file was opened in preparing this record. Each statement
marked [S] can be checked at `7e6b1d1`, or at `6b09456` for the planning edition, in the function
or section it names; each [I] with `git ls-tree -r -l 7e6b1d1 docs/thesis/results/`; each class-V
figure in the section of `docs/thesis/THESIS_IMPLEMENTATION.md` that the facts table names.

Four points stay [C]. Two need the authorised structural preflight: whether the T14 block holds
the run fields for all 600 runs, and whether the T15 files hold the listed fields for every unit,
with a window boundary at every look. Two need only an offline case and no stored data: whether
the delivered scorer's price can be taken on an empty evidence set, and, for D5b alone, whether
closures follow from the stored rollback events. The figures of effort are assumptions, and those
marked "this record" have no measured basis. Not examined in the design rounds: O17, and papers 3
to 5 of the planning edition in full.
