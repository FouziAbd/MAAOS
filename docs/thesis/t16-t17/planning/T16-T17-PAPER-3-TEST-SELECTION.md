# Paper 3. Choosing informative tests on the door problem

**Paper 3 of the T16–T17 research plan (`T16-T17-RESEARCH-PLAN.md`) · Work of 28 December 2026 · Public edition of 1 January 2027**

**Status.** This is a research planning document. Its publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an experimental registration or an authorisation of implementation. It contains finite enumeration, numerical optimisation (section 4) and analytic bounds evaluated numerically, all on the abstract door model of paper 2, section 1. No run, no data, no language-model call. The paper was written before the final run of T15 and uses no final result of T15; the accepted results are in section 1.5 of the plan.

**Part served.** T17B (competing explanations, identifiability and informative tests).

**Verification.** An independent review examined the first version of this paper, and a follow-up check read the corrected text; the corrections of both are applied. The final text was not read again. In the name "independent review", the word "independent" means only that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human, external or complete check. The names of the unpublished working documents (baseline note, independent review, follow-up check) are explained at the head of the plan.

**AI disclosure.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented.

**The question** [G]. A language model could propose the next test. How would its proposals compare, for an equal number of actions, with tests chosen at random and with those of a planner that selects the most informative test? And what does the diagnosis cost, set against what it earns in the tasks that follow? The question comes from the Research Guide, unpublished research guidance given to this project.

This paper works out, before any run, what "most informative" means on the door problem, what the three kinds of chooser can be expected to do, and where the problem is too simple to separate them. All numbers are [X], from the scripts in paper 5: exact finite sums in sections 1 to 3 and 5; numerical optimisation in section 4, where the lower bounds are analytic bounds evaluated numerically. The independent review recomputed the tables of the first version by its own calculations, and they agree. [C] marks a result supplied by the independent review and checked for this paper; [X: R…] a number from the second script. [A] marks an assumption.

**Terms.** A *script* is a fixed sequence of pulls (P) and shakes (S) carried out after a reset; the episode stops at the first opening. Its *cost* is the expected number of actions carried out. The *worsening* model has w = 0.1, the *unchanged* model w = 0.7; both have j = 0.5, p = 0.9, r = 0.7 (paper 2, 1.1). KL(P ‖ Q) is the Kullback–Leibler divergence in nats: the expected logarithm of the likelihood ratio when P is true.

---

## 0. Findings

1. **At the Research Guide's two points, a script is informative exactly when it contains a pull, later a shake, later a pull** (1.1; in general the pattern is necessary, and it is sufficient under the conditions stated there). Among the eight scripts of length three, only PSP is.
2. **Between the two tabulated models, pull–shake–shake–pull is the best script per action** when worsening is true, and 4.15 percent below the best when it is not (1.2, 1.3).
3. **Informative choice beats random choice by a large factor that depends on the menu**: 8.9 for PSP against uniform choice among the eight scripts of length three, and 7.2 and 5.9 for PSSP against uniform choice among all 30 scripts of length up to four (section 2).
4. **Against the fixed script PSSP, adaptive choice adds little in rate here, and not nothing.** In rate, PSSP loses 0 and 4.15 percent of the best under the two models; no general limit on the value of adaptation follows (section 3). For a finite decision it can still help: with two episodes and equal prior odds, the best adaptive rule names the wrong model with probability 0.2546, against 0.2594 for the best fixed pair (section 3) [C].
5. **With j, p and r unknown the picture changes.** No single script carries any information against the tied family w = r. The design is the Research Guide's own pair, SPP and PSP. Equal shares are the best on the coarser grids first examined (twentieths for the pair, tenths for four scripts). On a grid of hundredths they are not: the best share of SPP is 0.52 per episode and 0.51 per action, the latter better than equal shares by 0.046 percent. The value per episode is about one fifth of what the point comparison suggests (section 4).
6. **Whether the diagnosis is worth anything depends on the task.** With the plain reward for opening, the same script is best under both models in every menu examined, so knowing which of the two tabulated models holds has no value for that choice. With a cost on shakes it has a value, which is computed (section 5).

---

## 1. Two known models

### 1.1 Which scripts can tell them apart

**Lemma.** Under the model of paper 2, with the step of opening as the only public signal, the outcome law of a script can depend on w only if the script contains a pull, a later shake and a still later pull. It does depend on w when the script has that pattern and j > 0, p > 0, and r < 1 if a shake precedes the first pull.

*Proof.* The parameter w acts only when a shake is applied to a wedged door. A door is wedged only after a pull on a jam, so a pull must come first. Whether the shake cleared the wedge changes nothing public until a later pull finds the door free or not, so a pull must come after. Conversely, let the script have h shakes before its first pull and k ≥ 1 shakes between that pull and the next pull that follows a shake. The jam that survives to the first pull has mass j(1 − r)^h, which is positive under the conditions stated, and it adds to the opening at that later pull a term proportional to p[1 − (1 − w)^k] [C]. ∎

At j = 0, at p = 0, or at r = 1 with a shake before the first pull, the pattern is present and the law does not depend on w.

Of the 30 scripts of length one to four, six have the pattern: PSP, PSSP, PSPP, PPSP, PSPS and SPSP.

### 1.2 Information per episode and per action

| Script | KL if worsening is true | Actions | Nats per action | KL if unchanged is true | Actions | Nats per action |
|---|---:|---:|---:|---:|---:|---:|
| PSSP | 0.458 | 2.65 | **0.173** | 0.426 | 2.65 | 0.161 |
| PSPP | 0.347 | 2.56 | 0.136 | 0.384 | 2.29 | 0.168 |
| PSP | 0.282 | 2.10 | 0.134 | 0.331 | 2.10 | 0.158 |
| PPSP | 0.317 | 2.56 | 0.124 | 0.429 | 2.56 | **0.168** |
| PSPS | 0.282 | 2.56 | 0.110 | 0.331 | 2.29 | 0.145 |
| SPSP | 0.061 | 2.47 | 0.025 | 0.057 | 2.47 | 0.023 |

"Actions" is the expected number under the model named in that half of the row. SPSP is weak because the opening shake clears most jams before any pull can wedge them.

### 1.3 More shakes between the pulls

For the family pull, k shakes, pull, under the added assumption that each shake clears a wedge independently [A]:

| k | KL, worsening true | Actions | Nats per action | KL, unchanged true | Nats per action | Scale ln(100)/rate, in actions |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.282 | 2.10 | 0.134 | 0.331 | 0.158 | 34 / 29 |
| 2 | 0.458 | 2.65 | **0.173** | 0.426 | **0.161** | 27 / 29 |
| 3 | 0.490 | 3.20 | 0.153 | 0.396 | 0.124 | 30 / 37 |
| 4 | 0.446 | 3.75 | 0.119 | 0.337 | 0.090 | 39 / 51 |
| 5 | 0.383 | 4.30 | 0.089 | 0.281 | 0.065 | 52 / 70 |

Two shakes are best per action under both models. A second shake raises the contrast between the chances of clearing (0.19 against 0.91, instead of 0.10 against 0.70); further shakes cost actions and push the unchanged model's chance towards 1, where little is left to learn.

The last column divides ln 100 by the rate. It is a scale for comparing scripts. It is not an expected stopping time and not a sample size: the exact fixed rule of paper 2, section 5.3, needs 62 PSP episodes (about 130 actions) for two error rates of 0.01.

---

## 2. Random against informative choice

A chooser that draws uniformly among the eight scripts of length three picks the one informative script one time in eight. Its information per action is 0.0150 nats if worsening is true and 0.0176 if not.

| Chooser | Nats per action, worsening true | Unchanged true | Ratio to random |
|---|---:|---:|---|
| Uniform over the eight scripts of length three | 0.0150 | 0.0176 | 1 |
| Always PSP | 0.134 | 0.158 | 8.9 and 8.9 |
| Always PSSP | 0.173 | 0.161 | 11.5 and 9.1 |

PSP against uniform choice among the eight scripts of length three is a like-for-like comparison: the same evidence costs the random chooser 8.9 times as many actions. PSSP is not on that menu, so its row compares across menus (independent review). On the menu of all 30 scripts of length up to four, uniform choice gives 0.0241 nats per action if worsening is true and 0.0272 if not, and PSSP is 7.2 and 5.9 times better [X: R3; the independent review gives the same rates]. Every rate here is a ratio of expected totals: expected information over expected actions.

The factor depends on the menu: a random chooser over a menu that contains only informative scripts would lose little. In any later run the menu must be fixed first, be the same for every chooser, and be named with every ratio.

---

## 3. Adaptive choice

Chernoff's procedure for two hypotheses and a menu of experiments of equal cost (Chernoff 1959) chooses, at each stage, the experiment with the largest divergence under the hypothesis that the data currently favour. The version used here counts cost in actions, and it is not taken from that paper; it rests on the following direct argument [C]. Let completed, independent episodes be chosen from the past by one policy, the same under both laws. By the chain rule the cumulative divergence in one direction is the expected sum of the divergences of the chosen scripts, and the cost is the expected sum of their action counts. The ratio of the two cannot exceed the largest rate of a single script in that direction. This covers choices that depend on the past and totals that are integrable; an unfinished last episode, or a different stopping objective, needs its own calculation. On the menu of scripts up to length four:

- if worsening is currently favoured, the choice is PSSP (0.173);
- if unchanged is currently favoured, the choice is PPSP (0.16764), narrowly ahead of PSPP (0.16747), with PSSP at 0.16068.

Always running PSSP therefore loses nothing under worsening and 4.15 percent of the rate under unchanged. In rate, an adaptive planner and the fixed script are practically the same procedure here. A rule that follows the favoured model would not keep repeating PSSP when unchanged is favoured.

**A finite example in which adapting helps [C; X: R4].** Equal prior odds on the two models, two independent episodes, scripts of length up to four, and the aim of naming the right model. For a fixed pair of scripts s, t the error is ½ Σ min{W_s(x)W_t(y), U_s(x)U_t(y)} over the pairs of outcomes. Among the 900 ordered pairs the smallest error is 0.259430, with PSSP twice. An adaptive rule starts with PSSP, repeats it after an opening at either pull, and runs PPSP after no opening. Its error is 0.152100 + 0.059580 + 0.042877 = 0.254557. An exhaustive search shows that no rule of this kind, with any first script and any second script after each outcome, does better. The gain is 0.0049 in error probability. It is an exact comparison on a different, stated objective. It shows that adaptation can have value on this problem, and its size agrees with the practical advice to use the fixed script as the comparator.

**Consequence for the comparison of choosers.** On the two-model door problem, a planner that always selects the most informative test reduces to a fixed script that can be computed in advance. A comparison of that planner with random exploration tests whether informative choice matters (expected: yes, by the factor of section 2). In this setting it tests planning only weakly: against the fixed script PSSP the room for adaptation is 4.15 percent in rate, and half a point of error in the example above. A language model that proposes PSP does not match the planner: under worsening PSP reaches 0.134 nats per action against 0.173 for PSSP, 22 percent below the best rate. How much adaptation can add depends on the menu, the costs, the horizon and the objective as well as on the hypotheses, and no general limit follows from these two comparisons. The next section treats unknown parameters, one setting in which the best design depends on the truth. Any report states the rate gap, the menu and the endpoint, and makes no general claim about planning.

---

## 4. Unknown parameters

### 4.1 The criterion

When j, p and r are unknown, the rival of the worsening model is taken to be the *tied* family: all models with w = r. Paper 2's hypothesis of no worsening, w ≥ r, is wider; the tied family is its edge. A design ξ assigns shares ξ(s) to scripts. Its value against the truth is the smallest divergence, per episode, between the truth and any member of the family:

    V(ξ) = min over (j′, p′, r′) of  Σ_s ξ(s) · KL( P_s^truth ‖ P_s^{j′, p′, r′, w′ = r′} ).

V(ξ) = 0 means that some tied model predicts every script of the design exactly as the truth does, so no amount of data from that design can reject the family. A larger V means faster rejection. This is the KL-optimality criterion for discriminating between models (López-Fidalgo, Tommasi and Trandafir 2007), which extends T-optimality (Atkinson and Fedorov 1975). It is a *local* criterion: it depends on the assumed truth, here the Research Guide's worsening model.

### 4.2 Results

| Design | V per episode | V per action | Nearest model without worsening (j, p, r = w) |
|---|---:|---:|---|
| SPP only | 0 | 0 | (0.300, 0.900, 0.500): an exact copy |
| PSP only | 0 | 0 | (0.500, 0.900, 0.100): an exact copy |
| SPP 0.2, PSP 0.8 | 0.0325 | 0.0153 | (0.447, 0.900, 0.131) |
| SPP 0.4, PSP 0.6 | 0.0499 | 0.0232 | (0.396, 0.899, 0.174) |
| **SPP 0.5, PSP 0.5** | **0.0527** | **0.0243** | (0.372, 0.899, 0.203) |
| SPP 0.6, PSP 0.4 | 0.0514 | 0.0236 | (0.350, 0.899, 0.237) |
| SPP 0.8, PSP 0.2 | 0.0355 | 0.0161 | (0.310, 0.899, 0.334) |
| Equal shares of SPP, PSP, PSSP and PPS | 0.0382 | 0.0169 | — |
| Best on the menu {SPP, PSP, PSSP, PPS}, shares in tenths | 0.0527 | 0.0243 | the equal split of SPP and PSP |
| SPP 0.51, PSP 0.49 | 0.05280 | 0.024347 | (0.370, 0.899, 0.206); the best share per action on a grid of hundredths |
| SPP 0.52, PSP 0.48 | 0.05282 | 0.024339 | the best share per episode on a grid of hundredths |

**Reading.**

- Each script alone is worthless against the family, as paper 2, section 2.2, states. There is a direct proof [C]: for a script with h shakes before its first pull, and w ≤ r with w < 1, the tied model with p′ = p, r′ = w′ = w and j′ = j[(1 − r)/(1 − w)]^h has the same jam mass at that pull and the same dynamics afterwards, so it copies the script exactly. Different scripts need different rivals, which is why the information is in the *combination*.
- On the coarser grids first examined (shares of the pair in twentieths; shares of the four scripts in tenths) the Research Guide's pair in equal shares is the best design, and adding PSSP or PPS does not help at the Research Guide's values. The independent review confirms this with a lower bound for the equal pair and upper bounds for the other grid points. On a grid of hundredths for the pair, equal shares do not win. Per episode the value is largest at share 0.52 (0.052820). Per action it is largest at 0.51: 0.024347 against 0.024335 at 0.50, a gain of 0.046 percent [X: R5; confirmed by the follow-up check]. The follow-up check shows by concavity of the value in the share that these two are the winners among all hundredths, and it locates the continuous optima numerically near 0.519 per episode and 0.511 per action; those two locations were not recomputed for this paper. For an allocation the difference is immaterial. For the wording it matters: the criterion and the grid are named with every statement of a best share.
- The value is 0.0527 nats per episode, against 0.282 for PSP between the two tabulated points. Not knowing j, p and r costs a factor of about five. The scale ln(100)/V is 87 episodes. It is not comparable with the 246 resets of the exact test of paper 2 (independent review): a local scale of information and a fixed-level design with a power requirement do not measure the same thing, and their ratio is not an efficiency loss.

**How the minimum was computed, and what is known about it.** The first computation used a grid of 15,625 tied models and a coordinate search from the four best grid points, which finds a local minimum. It was then recomputed by a second method, in the coordinates (a, c, p) with a simplex search from 48 starting points; at share 0.50 the two methods and the fit of the independent review agree to twelve decimals (0.052746589713); at share 0.51, which the first search did not evaluate, the second method and the fit of the independent review agree (0.052803921803) [X: R5]. The independent review adds a lower bound: at those two shares the smallest divergence over the whole tied family lies within 3 × 10⁻⁹ of the fitted value, and the same bound holds for the wider family w ≥ r. The argument was followed for this paper, and its constants and the two endpoint values of its quadratic condition were recomputed; no interval arithmetic was used on either side. The follow-up check extends the lower bound to share 0.52. The other rows of the table remain numerical optima. The two zeros are confirmed by the exact copies shown.

### 4.3 Adaptive choice with unknown parameters

Here the best share between the two scripts depends on the unknown truth, so a planner that updates its estimate of (j, p, r, w) and re-optimises the share has something to do. Whether that beats the fixed equal split by a margin worth measuring is not known. At the Research Guide's values the value curve is flat near one half (0.0499, 0.0527, 0.0514 at shares 0.4, 0.5, 0.6), which suggests a small margin there. Other parameter values were not examined.

---

## 5. Does the diagnosis matter for a decision?

Information is worth acting on only if the best action differs between the explanations. Take as the later task one episode with reward 1 if the door opens and a cost λ for each shake carried out.

### 5.1 The plain reward (λ = 0)

| Menu | Best script if worsening | Best if unchanged | Value of knowing which |
|---|---|---|---:|
| SPP or PSP | SPP (0.8415 against 0.54) | SPP (0.8415 against 0.81) | 0 |
| Every script of length ≤ 3 | SSP (0.8595) | SSP (0.8595) | 0 |
| Every script of length ≤ 4 | SSPP (0.94545) | SSPP (0.94545) | 0 |

With the plain reward the best script does all its shaking before its first pull, so no shake ever meets a wedged door. Both models then predict the same. **Knowing perfectly which of the two tabulated models holds has no value for this choice.** The baseline note limits the corresponding statement in the plan to the choice between SPP and PSP; the table extends it, by calculation, to every script of length up to four. It is not shown for longer scripts or for policies that react to what they observe.

This case is kept as a zero-value control: a chooser that spends actions on diagnosis here is paying for nothing.

### 5.2 With a cost on shakes

| λ | Best if worsening (value) | Best if unchanged (value) | Best with prior ½ | Value of knowing, per later episode |
|---:|---|---|---|---:|
| 0.05 | SPP (0.792) | SPP (0.792) | SPP | 0 |
| 0.10 | SPP (0.742) | PSP (0.755) | SPP | 0.007 |
| 0.20 | SPP (0.642) | PSP (0.700) | SPP | 0.029 |
| 0.30 | SPP (0.542) | PSP (0.645) | SPP | 0.052 |
| 0.40 | PPP (0.500) | PSP (0.590) | PPP | 0.045 |
| 0.50 | PPP (0.500) | PSP (0.535) | PPP | 0.018 |

(Menu: every script of length up to three. With length up to four the value is 0.014 at λ = 0.05 and reaches 0.066 at λ = 0.30.)

For the two-script menu the difference SPP minus PSP is 0.3015 − 0.45λ under worsening and 0.0315 − 0.45λ under unchanged, so the better script depends on the model for λ between 0.07 and 0.67; the value of knowing, at prior ½, peaks at 0.0675 per later episode at λ = 0.37.

**Reading.** The value of perfect information is an upper bound on the gross benefit of learning which model holds; the net benefit also depends on what the diagnosis costs and on how the answer is used later. Here that upper bound is at most a few hundredths of the reward per later episode. Diagnosis is not free either: a diagnostic PSP episode forgoes 0.3015 − 0.45λ of expected reward when worsening is true. Whether diagnosis pays therefore depends on how many later episodes use the answer and on the reward. This is the comparison of diagnostic cost with later return that the Research Guide asks for, and it shows that the outcome hinges on a reward that has not been fixed. The cost λ is an illustration. A registered later task must be fixed before any claim of decision value (question SQ3 of the plan).

---

## 6. Design consequences for a later comparison of choosers

The run itself is deferred. If it is ever registered:

| Element | Rule |
|---|---|
| Menu | One legal menu of scripts, fixed first, the same for every chooser |
| Budget | The same number of actions for every chooser, counted the same way, including the actions of failed episodes |
| Choosers | Uniform random over the menu; the fixed pair; the information rule of section 4; a language model that names a script from the public history; optionally the decision-value rule of section 5 |
| What the language model sees | The public log only. Its prompt is frozen and hashed before the run (research-integrity rules, section 9) |
| Endpoint for diagnosis | Not the assessments of paper 2, section 5, applied to what a chooser produced. A chooser can spend its whole budget without one PSP episode, and the number it does produce can depend on earlier openings; conditioning on that number does not restore a binomial test with fixed n (independent review). Either a separate PSP sample of fixed size assesses the predictions, or the scripts actually chosen are assessed by a sequentially valid likelihood procedure declared in advance, with a rule for an unfinished last episode. Evaluating a chooser and evaluating predictions on common held-out inputs are two goals and are kept apart |
| Endpoint for value | Return on a later task that is fixed before the run |
| Predictions made in advance | The rates of sections 1, 2 and 4 are predictions. A deviation counts against the model of paper 2, section 1, only by a tolerance or a test fixed in advance; a random deviation from a rate in a finite run is not by itself evidence against the backend |
| What it cannot show | Anything about another domain, menu, cost or objective. Section 3 gives two comparisons, not a general limit on the value of adaptation |

---

## 7. Limits and open items

1. **One model, one point.** Every number is for the Research Guide's parameter values. Paper 2, section 3.5, shows how strongly the picture can change with j and p.
2. **Scripts, not policies.** A policy that chooses its next action from what it has seen within the episode was not analysed. On this model the only public event inside an episode is the opening, which ends it, so a within-episode policy is a script; that argument fails if the backend shows more.
3. **The minimum of section 4.2** is bounded from below at shares 0.50 and 0.51 by the argument of the independent review, and at 0.52 by the follow-up check, with constants evaluated numerically and no interval arithmetic. The other rows are numerical optima.
4. **Scales are not sample sizes.** Every "ln(100)/rate" is a way to compare, not a forecast.
5. **Independent shakes** in 1.3 are an assumption about the backend [A].
6. **Review status.** The independent review recomputed the tables and found the errors listed in the appendix. The follow-up check confirmed the exhaustive two-episode optimum and both winners on the grid of hundredths. This text was not read again, and neither document is a reading by a named human.

---

## 8. References

| Reference | Verification |
|---|---|
| Chernoff (1959). Sequential design of experiments. *Annals of Mathematical Statistics* 30(3), 755–770 | doi:10.1214/aoms/1177706205. Identified by the independent review with the same volume, issue, pages and identifier; the publisher's page was not opened again. Cited here for the idea of choosing the experiment by the favoured hypothesis; the per-action rule is derived in section 3 |
| López-Fidalgo, Tommasi, Trandafir (2007). An optimal experimental design criterion for discriminating between non-normal models. *JRSS B* 69(2), 231–242. doi:10.1111/j.1467-9868.2007.00586.x | Bibliographic record found |
| Atkinson, Fedorov (1975). The design of experiments for discriminating between two rival models. *Biometrika* 62(1), 57–70 | Confirmed by search (plan, section 16) |
| Lindley (1956). On a measure of the information provided by an experiment. *Annals of Mathematical Statistics* 27(4), 986–1005 | Verified for the revised draft of the plan |

---

## Appendix. Corrections made during preparation

The paper had three working versions; only this edition, prepared from the third, is published.

**From version 1 to version 2, after the independent review.**

| # | Where | Version 1 | Version 2 |
|---:|---|---|---|
| 1 | 0, 3 | The door problem "cannot show the value of adapting" | **Too strong.** The rate gap is 0 and 4.15 percent; a two-episode example where adaptation lowers the error is given [C] |
| 2 | 1.1 | The lemma without conditions | Conditions under which the pattern is sufficient |
| 3 | 2 | PSSP compared with random choice over length three | That comparison changes the menu; the like-for-like figures are given |
| 4 | 3 | The per-action rule attributed to Chernoff | Derived directly; Chernoff's paper is cited for the idea only |
| 5 | 4.1 | "No worsening" as the family w = r | Called the tied family; paper 2's hypothesis w ≥ r is wider. A direct proof that one script can always be copied [C] |
| 6 | 4.2 | The equal split as the best design; the minimum uncertified | Best on the grids, not the exact optimum. The minimum recomputed by a second method and bounded from below by an argument of the independent review |
| 7 | 4.2 | 87 episodes set against 246 resets | The comparison is withdrawn |
| 8 | 6 | The retained set as the endpoint for every chooser | **Wrong for adaptive choosers.** A fixed evaluation sample or a sequentially valid procedure is needed |

**From version 2 to version 3, after the follow-up check.** No general limit on the value of adaptation is claimed (findings 1 and 4, sections 3 and 6). Equal shares are the best on the coarser grids only, and the criterion and grid are named with every best share (finding 5, section 4.2). The kinds of calculation are distinguished.
