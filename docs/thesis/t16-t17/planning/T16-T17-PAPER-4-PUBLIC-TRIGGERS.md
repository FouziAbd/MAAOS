# Paper 4. A trigger for calling the language model from public information: definitions, audit and limits

**Paper 4 of the T16–T17 research plan (`T16-T17-RESEARCH-PLAN.md`) · Work of 28 December 2026 · Public edition of 1 January 2027**

**Status.** This is a research planning document. Its publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an experimental registration or an authorisation of implementation. It contains definitions and analysis only. No trigger was implemented, no log was replayed, no language model was called. The paper was written before the final run of T15 and uses no final result of T15; the accepted results are in section 1.5 of the plan.

**Part served.** T16C (selective use of the language model).

**Verification.** An independent review examined the first version of this paper, and a follow-up check read the corrected text; the corrections of both are applied. The final text was not read again. In the name "independent review", the word "independent" means only that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human, external or complete check. The names of the unpublished working documents (baseline note, independent review, follow-up check) are explained at the head of the plan.

**AI disclosure.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented.

**The question** [G]. When does a call to a language model repay its cost? Calling selectively is to be compared with never calling and with calling whenever a revision is possible. The comparison, and the three candidate diagnostics listed in section 4, come from the Research Guide, unpublished research guidance given to this project. So do the requirements used here: the decision to call rests on observable evidence and not on the true model or a hidden state; too little evidence leads to more data and not to a call; the rule is fixed before the evaluation on held-out data; and its own cost is counted.

**What this paper settles.** An earlier version of the plan introduced a "model-mediated" trigger and left open whether it could stand for the public one. It cannot (baseline note): a model-mediated trigger is a separately labelled diagnostic for a privileged learner and does not meet the requirement that the trigger rest on observable evidence. This paper gives the definitions that make the distinction exact.

**Evidence tags.** [G] the Research Guide. [S] the project record of this repository; "T15" is `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md` at commit `9b56758`. [A] assumption. [U] unverified. [C] supplied by the independent review and checked for this paper.

---

## 0. Findings

1. **"Public" has to be a property of the path to the call, not of the trigger's inputs alone.** A trigger can read no hidden field and still depend on hidden state: through a model that was fitted on hidden states, or through a counter that advances at times chosen by a component that reads them (section 3).
2. **Four levels separate the cases** (section 2): privileged, model-mediated, observer-public, path-public. The requirement on the trigger is met at the third level. A requirement that the whole method use public information needs the fourth.
3. **T15's learner reads the true hidden states by design** [S: T15 1355–1360]. With that learner in the loop, every trigger that reads the model, the search or the learner's events is model-mediated.
4. **With that learner, what the learner's own search found is not established as public, and is not in general recoverable from the public log.** One inexpensive observer-public rule exists: public misfit that persists over a number of scheduled looks. The other two diagnostics can be given public *proxies* by running a separate search on public records; those describe that separate search and not the learner's (section 4). The three diagnostics do not collapse into one, because the definition of level 2 allows a public predictor or search.
5. **An audit by replay can show that a trigger is not public. It cannot in general show that it is** (Proposition 1). It compares the whole decision path at every public opportunity, including the points at which nothing was decided, and it is paired with a check of what the trigger's code can read.
6. **A replay on stored logs is exact only up to the first decision that differs.** Calls may be counted as saved only with a certificate that removing them changes no later decision. Where that certificate is missing the result is "uncertified", not "diverged" (section 6).

---

## 1. Objects

**The stores.** T15 keeps three [S: T15 1293–1307]:

- the *observation view*: per step the call executed, the calls offered and the canonical public observation; the execution status, discrepancies and the end of the episode as codes; the position and kind of the episode; the ordinal of the model version in force;
- the *privileged learning records*: the initial hidden state, the full state before and after each step, the trustworthy-complete flag;
- the *replay and evaluation metadata*: seeds, identifiers, digests, returns, times.

**The observer's record.** For this paper, the *observer's record* up to a point is what someone watching the interface between agent and environment could write down: each call executed, each public observation, and the status, discrepancy and termination codes. It is a part of the observation view.

**System-set fields.** Some fields of the observation view are written by the system about itself: the ordinal of the model version, the kind of an episode, and the list of calls offered (which the deployed model's gate computes). Their values and the times at which they change are decided by the learner.

**The public clock.** The count of steps and episodes, and every schedule that is a fixed function of it. The scheduled looks after 10, 20, 40, 80, 160, 320 and 640 episodes are on the public clock. The additional looks that follow "a contradicted head, a rollback or a restoration" [S: T15 1320–1322] are not: a contradiction is decided on privileged records.

**Public randomness.** A stream fixed by a registered seed and the public clock, independent of everything hidden.

**A trigger.** A rule that, at each *decision point*, decides whether the language model is called. It has four parts: the *clock* (when decision points occur), *eligibility* (whether a call is allowed at this point), a *statistic* (what is computed, with any predictor or search it uses) and *randomness* (if the decision is randomised).

---

## 2. Four levels

| Level | Name | The call decision is a function of | Example |
|---:|---|---|---|
| 0 | Privileged | hidden state or privileged records, read directly | "call when the true state shows a wedged door" |
| 1 | Model-mediated | no hidden field directly, but some product of a component that reads them: the head document, fitted parameters, predicted probabilities, ledger wealths, contradiction or status flags, the version ordinal, the number or timing of looks, repairs or rollbacks | "call when the deployed model gave the observed outcome a probability below q" |
| 2 | Observer-public | the observer's record, the public clock and public randomness only; any predictor or search it uses is fitted on the observer's record only | "call at a scheduled look when the rate of public discrepancy codes since the previous scheduled look is above f" |
| 3 | Path-public | as level 2, inside a system in which every component (learner, planner, trigger) is level 2 | a level 2 trigger with a learner that reads public observations only (T17) |

**Definition (observer-public trigger).** Fix every other component of the system. An execution is determined by the environment's hidden randomness, the public randomness U and any private randomness of privileged components. Let Ô_t be the observer's record up to decision point t and C_t the call decision there. The trigger is *observer-public* when there are functions g_t with

    C_t = g_t(Ô_t, t, U)      in every execution.

It is sufficient that each of its four parts is public, and that stricter form is the design required here (a trigger with a constant output and a private statistic that it never uses meets the definition without it): decision points are fixed functions of the public clock; eligibility is a function of (Ô_t, t, U); the statistic is computed from Ô_t, and every model or search it uses was built from the observer's record; the randomness is U.

**Proposition 1 (replay invariance).** A trigger is observer-public if and only if, for every two executions with the same public randomness and every decision point t: equal observer's records up to t imply equal call decisions at t.

*Proof.* If C_t = g_t(Ô_t, t, U), equal arguments give equal values. Conversely, define g_t(ô, t, u) as the common value of C_t over all executions with Ô_t = ô and U = u; the hypothesis says that value is unique. ∎

**Corollary.** One pair of executions with equal observer's records and different calls shows that a trigger is not observer-public. No finite number of agreeing pairs shows that it is, unless the pairs exhaust a finite state space.

**What the proposition does not give (independent review).** It characterises the *output* of the trigger on a common public index set; the converse builds g_t on the histories that can occur and leaves it arbitrary elsewhere. Equal outputs do not show that every intermediate computation used public inputs: a constant decision could hide a private statistic. And a decision point that was skipped for a private reason has no counterpart in the other execution. The stricter design used from here on:

- every public opportunity is indexed, and "no decision" and "ineligible" are recorded explicitly;
- what must be invariant is the whole vector: the timing, eligibility, the statistic, the state of any predictor or search, the randomness consumed, and the call;
- the sources of information are audited, not only the outputs (section 5).

**Which level answers which requirement** [G]

| Requirement | Level needed | Why |
|---|---:|---|
| The trigger rests on observable evidence; neither the true model nor a hidden state decides when to call | 2 | The decision *when to call* must be reproducible from what was observable |
| In a public version of the method, every step, from the proposal to the decision to stop, uses observable data alone | 3 | A condition on the whole method |
| — | 1 | Meets neither. It may be studied as a diagnostic of a privileged learner, labelled as such, and never called public |

Whether the aim is a public call rule (level 2), an entirely public method (level 3), or diagnostics of the actual privileged search (level 1) is question SQ5 of the plan.

**A caution about level 2.** With a privileged learner, the observer's record is itself shaped by hidden information: the learner chose the models, the models chose the actions. A level 2 trigger uses that information only as an outside observer could. The claim it supports is "the decision when to call used observable evidence only". It does not support "the method used no hidden state"; that is level 3.

---

## 3. How a trigger leaks: four examples

**Leak 1: a fitted probability.** Take the door model of paper 2 with j = 0.5, p = 0.9, w = 0.1. One episode's public log reads: pull, no opening; shake; pull, no opening. Three hidden completions fit this log. Two of them:

- *A:* the door was free throughout and both pulls failed (probability 0.5 × 0.1 × 0.1 = 0.005);
- *B:* the door was jammed and the shake did not clear it (probability 0.5 × 0.9 = 0.45).

The third, a jam that the shake cleared followed by a failed pull, has probability 0.005; the log has probability 0.46 in all.

A learner that reads the hidden states counts two failed pulls on a free door under A and none under B. With a Beta(1, 1) prior and earlier counts of 9 openings and 1 failure, its estimate of p becomes 10/14 = 0.714 under A and stays 10/12 = 0.833 under B. A trigger "call when the predicted probability that a pull opens a free door falls below 0.75" fires under A and not under B. The public logs are identical. This is level 1.

**Leak 2: a counter that advances at privately chosen times.** "Call at the third look of the unit." Scheduled looks are on the public clock, but a contradicted head earns an extra look [S: T15 1320–1322], and contradiction is decided on privileged records. The third look comes earlier in a unit whose hidden states exposed a contradiction. The number three is fixed in advance; the moment it is reached is not public. The same holds for "after the second change of model version" and "after k forced repairs". Level 1. The public form: "call at the scheduled look after episode 40".

**Leak 3: eligibility.** "A call is allowed only while the head is consistent and the unit is not fault-closed." Both statuses are set by computations on privileged records [S: T15 1186–1198; 838–876]. Level 1.

**Leak 4: a budget whose exhaustion depends on the search.** "Call when the search budget is exhausted", where the search stops early if a candidate qualifies and the candidates are scored on privileged records. Whether the budget runs out depends on hidden data. Level 1. A budget that always runs out at the same clock time is public, and is then only a schedule.

Leak 4 shows the general point. Each of the Research Guide's three diagnostics, read as a statement *about the state of the learner's statistical search*, is informative because it depends on that state. If that search reads hidden states, a diagnostic of it is not established as public. A privileged input does not by itself prove that every derived quantity varies with the hidden completion: to prove that a particular flag is not public, one exhibits two identical public histories with different values of the flag, as leaks 1 to 3 do. A diagnostic of a *different* search, one that reads public records only, is public (4.1).

---

## 4. The Research Guide's three candidates

### 4.1 At each level

| Candidate [G] | Level 1 form (model-mediated) | Level 2 form with T15's learner | Level 3 form |
|---|---|---|---|
| Predictions that stay poor after the parameters are fitted | The deployed model's probability of the observed public outcomes stays low over k looks | The rate of public discrepancy and failure codes stays above a fixed bound over k scheduled looks (4.2) | The prequential loss of a model fitted on public observations stays high |
| A search that ends without an adequate repair in the language | Stage T qualified nothing at this look although misfit persists | For the learner's own search: not established as public, because it reads privileged records. A public proxy: a separate search over public records, fixed in advance, ends without an adequate candidate | A search over public observations ends without an adequate repair |
| An exhausted search budget | The cap on changes or candidates was reached | For the learner's own search: not established as public. A public proxy: the separate public search is stopped by its public cap before it has tried every candidate | The public search used its registered budget |

**Reading.** What T15's private search found, and whether it ran out of budget, cannot in general be recovered from the public log. That does not leave a single observer-public diagnostic. Level 2 allows "any predictor or search … fitted on the observer's record only" (section 2), and with one the three diagnostics come apart again.

**Example [C].** Fix in advance a small public prediction problem, a public validation window, an ordered list of three Bernoulli forecasts (0.2, 0.5, 0.8), and the rule that a forecast is adequate when it lies within 0.05 of the public frequency. At a scheduled look the public reference forecast in use is 0.2. A diagnostic budget set by the public schedule allows two candidates or three.

| Public frequency; budget | Misfit of 0.2 | Search ended with nothing adequate | Search stopped by its cap |
|---|---|---|---|
| 0.50; two candidates | yes | no: 0.5 is adequate | no |
| 0.65; three candidates | yes | yes: none is adequate | no |
| 0.80; two candidates | yes | undetermined by the completed search | yes: 0.8 was not tried |

Repeating the windows makes the misfit persistent. The three outcomes use no hidden state and can stand beside a privileged production learner. The last two are **public proxies**: they report on the separate, specified search and not on what T15's search found, and an exhausted cap does not show that no expressible repair exists. "Undetermined" means that the budgeted search certified neither adequacy nor exhaustion; a reader of this example can see that the untried forecast 0.8 would have been adequate.

**Consequence.** The cheap rule of 4.2, from public codes, is the candidate for the Core, and no new search is proposed. A separate public search is new implementation and would need its own approval. The three diagnostics need not share one observer-public form (independent review). The open question of scope is in section 8.

### 4.2 The observer-public candidate, specified

All quantities below are fixed before any evaluation data are drawn.

| Part | Specification |
|---|---|
| Clock | Decision points are the scheduled looks only (after 10, 20, 40, 80, 160, 320, 640 episodes) |
| Eligibility | (a) The remaining-opportunities gate of 4.3 passes. (b) The call budget of the unit, counted on the public clock, is not used up. (c) At least m episodes lie in the window |
| Statistic | In the window since the previous scheduled look, count the episodes whose public codes show a discrepancy or a failed termination. *Misfit* at this look: the count reaches a threshold that is a fixed function of the number of episodes in the window. *Persistent*: misfit at k consecutive scheduled looks. The threshold is a deterministic rule and is labelled a heuristic |
| Decision | Call if eligible and persistent. Otherwise collect more episodes; this meets the requirement that too little evidence leads to more data |
| Randomness | None. If a randomised variant is wanted, the stream comes from a registered seed and the clock |
| Numbers to fix | The threshold function, k, m, the call budget. Chosen on validation data, then frozen (research-integrity rules, sections 1 and 8) |
| Cost | The trigger's own computation is counting codes. It is recorded in the budget of the arm, as the question requires |

**Why no confidence bound.** An exact binomial lower confidence bound for the rate needs a sampling law, and here there is none to rely on: the learner changes the model between windows, policies change, exploration is planned, episodes can depend on one another, and the windows are examined repeatedly. Persistence over k looks does not give a confidence statement for the family of looks either. A calibrated version would have to define its conditional target and use a sequential procedure; that is not proposed (independent review).

The statistic reads codes that T15's paired test already requires to be equal step by step under equal public histories [S: T15 1309–1316]. The codes pass as public only after the boundary check of section 5. Which codes exist and what exactly they record must be confirmed from the accepted implementation [U].

### 4.3 The remaining-opportunities gate

A call is unlikely to pay for itself if little can come of it before the horizon. Take a proposal that is new to the ledger and is the only entry of its document. Under T15's look order [S: T15 1072–1098] it is registered at the look of the call; its evidence starts at "the last record before registration" [S: T15 748], so by itself it can cross at the next look at the earliest; a change adopted then can be confirmed one look later at the earliest. For such an entry, on the scheduled looks:

| Call at the look after episode | Earliest adoption of a new sole entry | Earliest confirmation |
|---:|---|---|
| 160 or earlier | the next scheduled look | the one after |
| 320 | 640 | none |
| 640 | none | none |

**Gate.** Call only if at least two scheduled looks remain; or at least one, if an adoption that is still provisional at the horizon is to count. Which of the two is a choice to fix in advance. The gate counts scheduled looks only, so it stays on the public clock.

**What the gate is not (independent review).** It is a conservative rule about eligibility, neither necessary nor sufficient, and it says nothing about the value of a call. Three things limit the table. T15 also grants looks off the schedule, such as 480 after 320, when its own trigger holds [S: T15 1320–1322]. T15 sums the entries of one document [S: T15 759–760]: a new entry for a document that is already in the ledger starts at 1 and adds its weight w to that document's sum, so a sum in [1/α − w, 1/α) can cross at the look of registration itself if it is evaluated at that look. The order of evaluation within stage T has to be read from the accepted implementation [U]. And a call budget used up by earlier calls changes later eligibility. Whether enough records arrive between two looks to reach a threshold is not known in advance; T15's "12 records" for a language-model entry is an illustration and not a lower bound [S: T15 890–895].

### 4.4 The three policies under one definition of eligibility

"Always" calls at every eligible decision point. "Selective" calls at the eligible decision points where the statistic says so. "Statistics only" never calls. With clock and eligibility as in 4.2 for both calling policies, the selective policy's calls are a subset of the always policy's calls *as long as the two runs have had the same history*. After the first point at which they differ, the runs are different experiments. That is why the comparison of the policies needs paired live runs (deferred), and why a replay is limited as section 6 states.

T15's arm H1 is not this "always" policy. It asks a round "on the current head after stage F, at a look that follows a deviating episode or a greedy episode that ended without the goal", with "at most three rounds in a unit" [S: T15 750–752], and it can do so at looks that are not scheduled.

---

## 5. The audit

**Purpose.** To test the claim that a trigger is at level 2, over its entire decision path.

**Pairs.** Two executions through the real harness with the same public randomness and the same observer's record up to some point, and different hidden completions. T15 builds such pairs for its own boundary test of the observation view [S: T15 1309–1316]. The pairs are built first from primitive public actions, observations and a declared clock. Derived codes and the list of calls offered are verified on those pairs before anything relies on them: matching on a code in order to test whether that code leaks would be circular (independent review).

**What is compared, at every public opportunity up to the point of agreement,** including those at which nothing was decided, which are recorded as "no decision" or "ineligible": the time; eligibility; every intermediate value of the statistic, including the internal state of any predictor or search; the randomness consumed; the call decision. T15's rule is adopted: a quantity that differs within a pair is not public.

**Verdict.**

- A difference anywhere: the trigger is not level 2. It is excluded from every public claim, or reclassified as level 1.
- No difference in the pairs examined: no leak was found. By the corollary of Proposition 1 this is not a proof, except where the pairs exhaust a finite state space.

**The static check that goes with it.** The trigger's code can read the observer's record, the clock and the public random stream, and nothing else: no handle on the privileged store, the head document, the ledger, the session's status or the version ordinal. T15 enforces a boundary of this kind for its learners by what a package may import [S: T15 1304–1307].

**For a level 1 trigger** the audit is run all the same, and the share of pairs in which the call differs is reported. It measures how much hidden information reaches the call.

**Limits.** Pairs with long equal observer's records are rare once a privileged learner has diverged, so the audit mostly examines early decision points. The pairs are constructed, not sampled from the runs of interest; the share of differing pairs is a diagnostic and not an estimate for a population.

---

## 6. Replay on stored logs: what can be certified

A replay asks what a selective trigger would have done on a stored run. The plan lists it as an extension after the door pilot.

**Before anything is compared.** T15's arm H1 is not the "always" policy of 4.4: its rounds follow T15's own trigger, come after forced repair, are limited to three in a unit, and can fall on looks that are not scheduled [S: T15 750–752, 1085–1089]. The two clocks, eligibility, the head, the round budget, the trigger's inputs and the logging have to be aligned first. A call that the public policy would *add* has no stored answer. A history that cannot be aligned is marked incomparable.

**Lemma (what a replay can certify).** Let a stored run be given and a second trigger be evaluated on it. Let t* be the first decision point at which the second trigger decides differently.

(a) *Prefix.* The two runs coincide up to the state immediately before t*, provided both started in the same relevant state, apply the same transition rules apart from the trigger, and every exogenous input and response is reproduced. "The same seeds" does not ensure the same answer from an external service. Without that, the second trigger's decisions on the logged public history can still be computed; they then describe the trigger and not a counterfactual run.

(b) *Certified omission.* Suppose that from t* on the second trigger only omits calls. Let π be the projection that deletes from the system's state all bookkeeping of the omitted calls: their entries, weights, slots, counters, cost fields, prompts and answers. Suppose that π commutes with every update of the stored run from the first omitted call on, that call included, and with the state and budget of the replacement trigger (updating and then projecting gives what the run without the calls would compute from the projected state), and that every request and response that is not omitted, every selected edit, deployment, action and observation is preserved under the same external inputs. Then the run without the omitted calls is the projection of the stored run. Its remaining decisions and outcomes are the same; the calls and their cost fields differ, as intended. Only then may the omitted requests be counted as saved on this recorded path.

(c) *Otherwise the result is uncertified.* Failing these sufficient conditions is not a proof that the runs would have diverged.

*Proof.* (a) Two systems in the same state with the same inputs make the same step. (b) By induction over the updates: if the projected state at step n is the state of the reduced run at n, the commutation gives the same at n + 1, and the preserved quantities are functions of the projected state and the external inputs. ∎

**What the commutation requires, at least.** At every later look: the set of qualifying documents, their ranking and the tie rule; closures of entries; the provenance of every adoption; the prompts and answers of later calls; counters and slots; costs; random streams; and every piece of state that a later decision reads. Two examples show why a simpler condition, that no entry registered by the omitted call ever crossed, is insufficient [C]. T15 sums the entries of one document [S: T15 759–760]: two entries worth 60 and 45 cross a threshold of 100 together although neither does alone. And a document that crosses either way can lose the selection: removing 10 from a document worth 115 lets a rival worth 110 be chosen. Further, a stored prompt hash shows what the prompt was on the stored path. It shows neither what the prompt would have been without the earlier call nor that the answer would have been the same.

**The sweep.** In arm H1 the sweep keeps its share of one half whether or not a call is made, and unused reserve is void [S: T15 733–778], so the weight of a sweep entry does not depend on a call. The wealth of a *document* can, through the sum.

**What a replay can report, unit by unit.**

| Class | Meaning | What may be stated |
|---|---|---|
| Identical | After alignment, the selective trigger calls exactly where the stored run called | The same requests on the log. The same outcome only with reproduced inputs |
| Certified omission | It only omits calls, and the certificate of (b) holds for every relevant step | The number of requests saved on this recorded path, with the same remaining decisions and outcomes. A net cost only with a full account of resources |
| Observed first divergence | A difference in a specified later decision, state or provenance is established. That a proposal of an omitted call was later adopted does not establish it: a duplicate that added 5 to a document already at 110, against a threshold of 100 and with every rival below 100, leaves the winner unchanged | That the paths part, at which look and in what. A changed provenance field is reported separately. Nothing about return, recovery or net saving after that point |
| Unknown or incomparable | None of the above is established: the certificate is missing, a call would be added whose answer is not stored, or the histories cannot be aligned | The supported prefix and the requested difference; nothing beyond them |

Each unit falls in exactly one class: a demonstrated divergence is classified as such before "unknown" is used. The four counts are a feasibility result. They are not an estimate of the selective policy's return or cost. Causal interpretation stops at the first difference that is not supported. That another arm confirmed the same edit, or did not reach it, does not by itself show what a call added.

**Further limits, kept from the plan.** A missing proposal is not a failed call. A stored answer to a different prompt does not give the counterfactual answer. A replay of logs already inspected is development evidence (research-integrity rules, section 1), and any reported table from it is a new result file under section 6 of those rules. Live comparisons stay deferred.

---

## 7. What may be claimed

| Study | Trigger level | May support | May not support |
|---|---:|---|---|
| Replay on H1's stored logs with the candidate of 4.2, after the alignment of section 6 | 2 | Feasibility: the four counts of section 6 | Return, net cost, a policy recommendation |
| The same with a level 1 trigger | 1 | A diagnostic of the privileged learner: which internal signals precede useful calls | Any statement that a trigger used public information |
| Paired live runs: statistics only, always, selective (deferred; needs its own approval) | 2 | The comparison of calling policies (P1) for a learner that reads hidden states, with a publicly decided call | That the method as a whole is public |
| The same with an observation-only learner (not available) | 3 | That the method as a whole is public | — |

---

## 8. Open items

1. **Scope (SQ5):** is the aim a public call rule (level 2), an entirely public method (level 3), or diagnostics of the actual privileged search (level 1)? The model-mediated variant is retained only if the answer establishes its relevance.
2. **Scope:** with a privileged learner, diagnostics of the learner's own search are not established as public. Is the cheap rule from public codes enough, or is a separate public search wanted as a proxy for the other two diagnostics? No such search is proposed here.
3. **Owner:** provisional or confirmed adoption in the gate of 4.3; whether a replay is wanted at all, given what it can and cannot report.
4. **To verify on the accepted implementation [U]:** the public codes available and their exact meaning; whether calls offered and the version ordinal should count as system-set (section 1); whether the commutation required in part (b) of the lemma holds; how the paired executions of T15's boundary test are built and whether they can be reused.
5. **A classification made in this paper.** Treating the version ordinal, the episode kind and the calls offered as system-set fields, outside the observer's record, is a reading of this paper. T15 lists them in the observation view as legitimately public for its learners. The stricter reading is chosen because their timing is decided by a learner that reads hidden states.
6. **Review status.** The independent review keeps the four levels and the leak examples, limits Proposition 1 to the output, and required the lemma of section 6 to be rewritten. The follow-up check accepts the proxy example and the projection argument. This text was not read again, and neither document is a reading by a named human.

---

## Appendix. Corrections made during preparation

The paper had three working versions; only this edition, prepared from the third, is published.

**From version 1 to version 2, after the independent review.**

| # | Where | Version 1 | Version 2 |
|---:|---|---|---|
| 1 | 0, 4.1, 8 | The three diagnostics have one observer-public form | **Wrong as a necessity.** One cheap public rule; public proxies through a separate public search; the learner's own search is not recoverable. An example [C] |
| 2 | 2, 5 | Proposition 1 as the test of publicness | It characterises the output only. The audit covers every public opportunity and the sources of every intermediate value |
| 3 | 4.2 | An exact confidence bound on the rate of public codes | A fixed threshold labelled a heuristic; why a confidence statement is not available |
| 4 | 4.3 | The gate as a necessary condition, with earliest adoption at the next look | A conservative rule for a new sole entry. Entries of one document are summed, and T15 has looks off the schedule |
| 5 | 4.4, 6 | H1 taken as the "always" policy | It is not; the two must be aligned first |
| 6 | 6 | An omitted call is inert if no entry of it crossed; otherwise "diverged" | **Insufficient, and too strong.** A projection that commutes with every later update; four classes, one of them "unknown" [C] |

**From version 2 to version 3, after the follow-up check.** No impossibility is claimed for diagnostics of the learner's own search, which are "not established as public" (finding 4, sections 3, 4.1 and 8). The four-part form is sufficient and not equivalent to the definition (section 2). The four replay classes are disjoint and assigned by evidence, and the certificate covers the first omitted call (section 6).
