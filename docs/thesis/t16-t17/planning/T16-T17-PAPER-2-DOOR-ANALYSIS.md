# Paper 2. The door problem: model, identification, tests and conditions

**Paper 2 of the T16–T17 research plan (`T16-T17-RESEARCH-PLAN.md`) · Work of 28 December 2026 · Public edition of 1 January 2027**

**Status.** This is a research planning document. Its publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an experimental registration or an authorisation of implementation. It analyses a stated abstract model. No backend was run, no episode was generated, no random number was drawn. The paper was written before the final run of T15 and uses no final result of T15; the accepted results are in section 1.5 of the plan.

**Parts served.** T17A (learning and diagnosis from public observations) and T17B (competing explanations).

**Verification.** An independent review examined the first version of this paper, and a follow-up check read the corrected text; the corrections of both are applied. The final text was not read again. In the name "independent review", the word "independent" means only that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human, external or complete check. The names of the unpublished working documents (baseline note, independent review, follow-up check) are explained at the head of the plan.

**AI disclosure.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented.

**What a reader should know first**

- Every number is an exact finite sum on the model of section 1, computed by the scripts in paper 5 and run twice with identical output [X]. The independent review recomputed the tables of the first version by its own calculations, and they agree. Numbers marked [X: R…] were added later and computed by a second script; where the independent review states the same number, that is said.
- The model of section 1 puts the description in the Research Guide into symbols [A]. Whether the backend behaves so has not been checked.
- The registered door test is the first *conditional* extension. It is not scheduled. Section 8 gives the four conditions that must hold before it can be released. None of the four is met by this paper.
- No sample size is recommended as a default. Section 9 gives the alternatives from which the project owner selects, before any final data, against an effect that matters.
- Corrections to earlier versions are marked where they matter and listed in the appendix.

**Evidence tags.** [G] the Research Guide, unpublished research guidance given to this project and not the work of this paper's authors; the door experiment, its two hypotheses and its example values originate there. [S] the project record of this repository; "T15" is `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md` at commit `9b56758`. [X] exact calculation, paper 5. [A] assumption. [U] unverified. [C] supplied by the independent review and checked for this paper.

---

## 0. Findings

1. **The two scripts identify the four parameters** when the step of opening is recorded (2.1). Each script alone identifies nothing about the effect: for either script there is a model with *no* worsening that reproduces its outcome law exactly (2.2) [X].
2. **One exact test needs no parameter value.** A one-sided Fisher exact test of "first-pull openings under shake–pull–pull" against "openings at either pull under pull–shake–pull" keeps its level over the whole hypothesis of no worsening (3.2, with proof).
3. **The test has a blind region that depends on parameters the experimenter does not control.** It can detect worsening only if r − w exceeds (1 − j)(1 − p)/j. At the Research Guide's values that is 0.10. At j = 0.3 and p = 0.8 it is 0.47, and the power at the Research Guide's effect falls from 0.99 to 0.04 for 200 resets per script (3.5) [X].
4. **A pilot can measure the blind region without seeing the effect**, because under the model the scripts it runs do not depend on the effect: of the four named cells only d carries it, and with d the probability that PSP does not open (8.3). Sizing can therefore be based on the backend's own j and p and on a declared smallest effect. Such a pilot never runs the path on which the effect lives, so it cannot establish that path's legality, logging or failure behaviour; that needs a separate check (8.3).
5. **A three-script variant has no blind region when jp > 0** and keeps its level, at most α, over its public coins. At the Research Guide's values it needs 332 episodes per arm for power 0.90 at w = 0.1, against 123 per script for the two-script test; where the blind region is large it is the more powerful of the two (section 4) [X]. It is an option, not a recommendation.
6. **One test cannot give a four-way retained set.** Two separately specified exact assessments can, for the two tabulated point models, with a stated error criterion (section 5) [X].
7. **A rejection supports a public statement directly and a mechanism only under assumptions** (3.7). The scripts cannot separate the latent wedge from a model with a public flag (section 7).

---

## 1. The model and the reset

### 1.1 The model [A]

Each episode starts from a reset with both agents at the handles. The door is *jammed* with probability j, otherwise *free*. Two actions:

- **Pull (P).** A free door opens with probability p; the episode stops at the opening. A free door that does not open stays free. A jammed door never opens; a pull on a jam leaves it *wedged*.
- **Shake (S).** A jam that has not been pulled clears with probability r. A wedged jam clears with probability w. A free door stays free.

So the hidden state is one of free, jammed, wedged, and the public outcome of an episode is the step at which the door opened, or that it did not.

The Research Guide's two hypotheses: *pulling worsens a jam* (w = 0.10 < r = 0.70) and *pulling leaves a jam unchanged* (w = r = 0.70), with j = 0.5 and p = 0.9 [G].

### 1.2 Outcome probabilities

Two scripts: SPP (shake, pull, pull) and PSP (pull, shake, pull). Write a, b for the probabilities that SPP opens at its first and second pull, and c, d for PSP.

    a = p(1 − j + jr)        b = a(1 − p)
    c = p(1 − j)             d = c(1 − p) + jpw
    B = c + d                (PSP opens at either pull)

| Script | First pull | Second pull | Never | Opens |
|---|---:|---:|---:|---:|
| SPP, either hypothesis | 0.765 | 0.0765 | 0.1585 | 84.15% |
| PSP, worsening (w = 0.1) | 0.45 | 0.09 | 0.46 | 54.00% |
| PSP, unchanged (w = 0.7) | 0.45 | 0.36 | 0.19 | 81.00% |

These are the Research Guide's figures exactly (as fractions: 1683/2000, 27/50, 81/100) [X].

**Only one cell carries the effect.** Of a, b, c and d, the parameter w appears in d alone; with it PSP's probability of no opening, 1 − c − d, changes too. The cells a, b and c do not depend on w. So for fixed j, p and r, the scripts SPP, P and PP carry no information about w under this model.

### 1.3 The public reset contract

Every analysis below needs the following. They are conditions on the experiment, to be established by design, by provenance and by the checks of section 8 before anything is registered.

| # | Condition | Why it is needed |
|---|---|---|
| R1 | Each episode starts from a reset that is legal for the agents and uses public information only | Otherwise the experiment is not one on public observations |
| R2 | The hidden state after a reset is drawn afresh, with the same law for every episode, whatever the script and whatever happened before | Binomial counts; comparability of the scripts |
| R3 | Scripts are assigned by public randomness fixed in advance (a balanced random order from a registered seed) | Assignment independent of the hidden state |
| R4 | Every action of the script is legal at the step it is taken, also after a failed pull | The script can be completed |
| R5 | Every assigned episode is counted. The step of opening is logged | No selection on outcome |
| R6 | The treatment of an episode that fails for a technical reason is fixed in advance and keeps the level (3.6). A fixed policy is not enough: one that drops failed episodes can raise the rejection rate | No selection on outcome |
| R7 | Episodes are independent of one another, within a script and across the two: no shared transition randomness, independent seeds or a justified sampling law. The probabilities are stable over the collection (no drift of the backend or of a sensor). Both scripts are measured in the same way. The allocation is fixed and does not depend on any draw | The binomial model of the test. Fresh resets alone do not give this (independent review) |

R2 and R7 are verified by design and provenance; a small pilot cannot prove that a hidden law is unchanged. If the backend cannot provide R1 to R4 and R7, the work stops at this contract and a labelled analytical example.

---

## 2. Identification

### 2.1 The pair of scripts

For a > 0, p > 0 and p − c > 0 (that is, j > 0):

    p = 1 − b/a      j = 1 − c/p      r = (a − c)/(p − c)      w = (d − c(1 − p))/(p − c)

So the four parameters are functions of the four outcome probabilities. The identities were checked in exact rational arithmetic at 6,561 parameter points, with no violation [X]; the algebra is two lines each.

Two contrasts follow:

    a − d − cp = jp(r − w)                    (the effect itself)
    a − B = jp(r − w) − c(1 − p)              (the effect, less a term that does not depend on w)

### 2.2 One script alone

- **SPP alone** identifies p and the product j(1 − r). It does not involve w.
- **PSP alone** identifies c, and d = c(1 − p) + jpw; three unknowns j, p, w in two equations, and no r.

More sharply: for each script alone there is a model *without* worsening that gives exactly the truth's outcome law. For the Research Guide's worsening model (0.5, 0.9, 0.7, w = 0.1): under SPP alone the tied model j = 0.3, p = 0.9, r = w = 0.5 is an exact copy; under PSP alone the tied model j = 0.5, p = 0.9, r = w = 0.1 is [X: paper 5, E4]. The distinction needs both scripts, and the unknown parameters are the reason.

### 2.3 What is not identified

- A sensor error (a door that opened but is reported closed, or the reverse) is not identified by these scripts. How it is confounded depends on a model of the sensor and of when an episode is taken to end, and neither is specified here; without them the question of identification is undetermined. To say that it is confounded with p holds only for some such models (independent review).
- Any mechanism outside the model of 1.1. Section 7 lists the ones that matter.
- Where a or p − c = jp is near 0, the formulas of 2.1 are unstable. At p = 1 they stay regular as long as a and p − c are bounded away from 0. An estimate on the boundary of the parameter space is a separate matter: a constrained likelihood is used there and the uncertainty is kept.

---

## 3. The exact one-sided test

### 3.1 The test

With n episodes for each script, let X be the number of SPP episodes that open at the *first* pull and Y the number of PSP episodes that open at *either* pull. For each m let x_m be the smallest x with

    Σ_{i ≥ x} C(n, i) C(n, m − i) / C(2n, m) ≤ α

(no rejection for that m if there is none). **Reject "no worsening" when X ≥ x_{X+Y}.** This is the one-sided Fisher exact test (Fisher 1935) of the 2 × 2 table of the two counts.

The comparison credits PSP with both of its pulls and SPP with its first only. Comparing the total opening rates of the two scripts would test a different hypothesis.

### 3.2 Validity

**Lemma 1.** Under the model of 1.1, a − B = jp(r − w) − (1 − j)p(1 − p). Hence w ≥ r implies a ≤ B, for every value of j, p and r.

*Proof.* a = p(1 − j) + jpr and B = p(1 − j) + p(1 − j)(1 − p) + jpw. Subtract. ∎

**Proposition 2.** Let X and Y be independent, binomial with n trials and success probabilities a and B. For every pair with a ≤ B the test of 3.1 rejects with probability at most α.

*Proof.* Take 0 < a, B < 1 first. Given X + Y = m,

    P(X = i | X + Y = m) = C(n, i) C(n, m − i) ω^i / Σ_k C(n, k) C(n, m − k) ω^k,      ω = [a/(1 − a)] / [B/(1 − B)].

This is an exponential family in X with natural parameter η = ln ω. For any function g, the derivative of E_η[g(X)] in η is Cov_η(X, g(X)). With g(i) = 1{i ≥ x}, both X and g(X) are nondecreasing functions of X, so the covariance is nonnegative (for two independent copies X, X′, the product (X − X′)(g(X) − g(X′)) is never negative). Hence P_ω(X ≥ x | m) is nondecreasing in ω. If a ≤ B then ω ≤ 1 and

    P(X ≥ x_m | X + Y = m) ≤ P_{ω=1}(X ≥ x_m | X + Y = m) ≤ α      for every m.

Averaging over m gives the claim. The rejection probability is a polynomial in (a, B), so the bound extends to the boundary values 0 and 1. ∎

**Corollary.** Under conditions R1 to R7 and the model of 1.1, the probability that the test rejects is at most α whenever w ≥ r, whatever j, p and r are. No parameter is estimated and none is assumed. Without the model, what the test controls is a statement about the order of the two success probabilities a and B.

The independent review accepts Lemma 1 and Proposition 2. The proposition is Fisher's conditional argument; the conservative sizes below come from the discreteness of the counts.

### 3.3 Actual size [X]

The test is conservative because the counts are discrete. On the edge of the hypothesis, a = B, at α = 0.01:

| n per script | a = B = 0.30 | 0.54 | 0.765 | 0.90 | Largest over the grid 0.01, …, 0.99 (rounded) |
|---:|---:|---:|---:|---:|---:|
| 125 | 0.00684 | 0.00666 | 0.00672 | 0.00529 | 0.00723 |
| 200 | 0.00755 | 0.00714 | 0.00728 | 0.00625 | 0.00791 |
| 320 | 0.00793 | 0.00777 | 0.00777 | 0.00708 | 0.00828 |

The last column is a maximum over a grid, attained at 0.37 and 0.63 for n = 125 and at 0.40 and 0.60 for the other two; it is not a proof for all rates in between. Unrounded the three values are 0.007229, 0.007911 and 0.008284 [X: R1b]. Inside the hypothesis, at the Research Guide's unchanged point (a = 0.765, B = 0.81), the rejection probability is 0.0004 at n = 125 and 0.0002 at n = 200.

### 3.4 Power [X]

With j = 0.5, p = 0.9, r = 0.7 and α = 0.01:

| Clearing after a pull, w | r − w | a − B | n = 125 | n = 200 | n = 320 | n = 400 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 (the Research Guide's) | 0.6 | 0.225 | 0.908 | 0.991 | > 0.999 | > 0.999 |
| 0.2 | 0.5 | 0.180 | 0.724 | 0.927 | 0.994 | 0.999 |
| 0.3 | 0.4 | 0.135 | 0.446 | 0.699 | 0.908 | 0.962 |
| 0.4 | 0.3 | 0.090 | 0.189 | 0.335 | 0.550 | 0.669 |
| 0.5 | 0.2 | 0.045 | 0.049 | 0.079 | 0.132 | 0.170 |
| 0.6 | 0.1 | 0.000 | 0.007 | 0.007 | 0.008 | 0.008 |
| 0.7 (no worsening) | 0 | −0.045 | 0.0004 | 0.0002 | 0.0001 | < 0.0001 |

The rows for w = 0.1 to 0.4 agree with the table in the baseline note at all four sample sizes. The table at α = 0.01 and 0.005 for n = 100 to 200 in the second review reproduces to six decimals by two different summation orders [X: paper 5, B1].

Smallest n per script with power at least 0.90 at α = 0.01, found by a search from n = 1; the power stays above 0.90 for the ten following values of n [X: R1; the search of the independent review agrees]:

| w | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---:|---:|---:|---:|
| n per script | 123 | 184 | 313 | 666 |
| Power at n − 1 and at n | 0.8984, 0.9021 | 0.8989, 0.9012 | 0.8998, 0.9012 | 0.8996, 0.9001 |
| Resets in all | 246 | 368 | 626 | 1,332 |

A first n with power 0.90 belongs to one alternative. Because the rejection region is discrete, power is not monotone in n; the size actually selected must be checked itself.

### 3.5 The blind region and its dependence on j and p

The test has power only where a > B, that is where

    r − w > (1 − j)(1 − p) / j.

Below that, worsening is real and the test cannot see it; at equality its power equals its size (the row w = 0.6 above). The threshold depends on j and p, which belong to the backend and not to the experimenter.

Power at n = 200 per script, r = 0.7, α = 0.01 [X]:

| j | p | Blind when r − w is at most | Power at w = 0.1 | Power at w = 0.3 |
|---:|---:|---:|---:|---:|
| 0.3 | 0.80 | 0.467 | 0.042 | 0.003 |
| 0.3 | 0.90 | 0.233 | 0.466 | 0.092 |
| 0.3 | 0.95 | 0.117 | 0.844 | 0.374 |
| 0.5 | 0.80 | 0.200 | 0.807 | 0.223 |
| 0.5 | 0.90 | 0.100 | 0.991 | 0.699 |
| 0.5 | 0.95 | 0.050 | 0.999 | 0.907 |
| 0.7 | 0.80 | 0.086 | > 0.999 | 0.865 |
| 0.7 | 0.90 | 0.043 | > 0.999 | 0.987 |
| 0.7 | 0.95 | 0.021 | > 0.999 | 0.998 |

The blind region includes equality. The threshold moves with r as well, through r − w, and the power moves with the failure rate (3.6); uncertainty in j, p, r and in failures all belong in the sizing.

**Consequence.** The power figures of 3.4 hold for the Research Guide's j and p. If the backend's jam is rarer or its pull less reliable, the same test with the same n can be nearly powerless against the same effect. A registration must state the values of j and p it assumes and where they come from. Section 8.3 shows how to obtain them without looking at the effect.

### 3.6 A failure treatment that keeps the level

Suppose an episode can fail for a technical reason, by a mechanism that may depend on anything, as long as episodes remain independent and identically distributed within a script. Count a failed SPP episode as *not opened at the first pull* and a failed PSP episode as *opened*. Then X is binomial with a probability a′ ≤ a, and Y with B′ ≥ B. If a ≤ B then a′ ≤ B′, and by Proposition 2 the level is kept. It is one admissible choice for R6; excluding failed episodes is valid only if failure is independent of the outcome, which would have to be argued.

**A stronger justification [C].** The rejection region is increasing in X and decreasing in Y: if (x, y) is rejected, so are (x + 1, y) and (x, y − 1). Proof. Let t(m, x) be the reference tail that the test compares with α: the probability, under equal rates and given the pooled total m, that X is at least x. Order the 2n episode slots uniformly at random and let H_m count the SPP slots among the first m. Then H_m ≤ H_{m+1} ≤ H_m + 1, so t(m + 1, x + 1) ≤ t(m, x) and t(m − 1, x) ≤ t(m, x). A rejected cell therefore stays rejected when x rises by one or y falls by one. Stated with tails, this includes totals at which no count is rejected. It concerns the reference distribution from which the tail is computed, not the conditional law of the data under an alternative. So if every failed episode has a complete outcome that would have been observed, coding a failed SPP episode as 0 and a failed PSP episode as 1 can only turn a rejection into a non-rejection, path by path. The level is then kept even when failures depend on the hidden state or on one another, provided the complete experiment satisfies R7 (well defined, independent, stable) and a failure does not change later draws. The failures themselves need not be independent. If a failed episode has no defined complete outcome, for instance because no legal continuation exists, the argument stops and the question is one of feasibility. The coding is justified for this test only, not for the fitted model of section 6 or the assessments of section 5.

**The cost in power is not proportional to the failure rate.** An earlier version said that it is; that was wrong (independent review). With a common failure probability q in both scripts, independent across episodes and of the complete outcomes, the gap becomes (1 − q)(a − B) − q, which vanishes at q = 9/49 ≈ 0.184 for the Research Guide's worsening point. At n = 200 per script [X: R1c; confirmed by the follow-up check]:

| Failure probability q | 0 | 0.01 | 0.02 | 0.05 | 0.10 |
|---|---:|---:|---:|---:|---:|
| Power at w = 0.1 | 0.991 | 0.982 | 0.965 | 0.844 | 0.384 |
| Power at w = 0.2 | 0.927 | 0.882 | 0.822 | 0.558 | 0.131 |

A failure rate alone does not give these powers when failures are informative. Power is to be recalculated under the failure patterns the pilot makes plausible.

### 3.7 Two layers of conclusion

**Layer 1: a public statement, with no mechanism.** A rejection supports, at level α and under R1 to R7 for the complete experiment, with no assumption about the mechanism:

> One pull after one shake opens the door more often than pull–shake–pull does, even when both of its pulls are counted.

This is a statement about frequencies of public outcomes. It is also a practical one: it says that pulling first is not merely wasted but harmful.

**Layer 2: the mechanism.** That the harm is *a jam that a failed pull makes harder to clear by shaking* (w < r) follows only under the model of 1.1. The assumptions used, and what each excludes:

| Assumption | If it fails |
|---|---|
| A free door stays free under a shake and under a failed pull | A failed pull that can jam a free door also gives a > B |
| The probability p of a pull on a free door is the same at every pull | A second pull that is weaker than the first also lowers B |
| A jam is never opened by a pull | The roles of j and p change |
| Each shake clears independently with r (or w) | Only matters for scripts with more than one shake |
| The reset draws the jam with the same j for both scripts (R2) | The scripts are not comparable |

A rejection therefore identifies *a harmful effect of pulling first, inside the declared family*. It does not show that the agent has discovered a uniquely named hidden predicate (section 7).

**What the test cannot do.** It cannot certify that there is no worsening, and a non-rejection does not establish that the two scripts are equivalent: it is inconclusive, most plainly in the blind region. It cannot validate a fitted model. It requires n fixed in advance; sampling until the test rejects invalidates it.

---

## 4. A three-script variant without a blind region when jp > 0 (an option)

Add the script PP (pull, pull) and let e be the probability that PP opens at its *second* pull: e = c(1 − p). Then

    a + e − B = jp(r − w)      exactly,

so "no worsening" is the hypothesis a + e ≤ B, with no remainder term and, when jp > 0, no blind region.

**An exact test by thinning.** "Exact" means that the finite-sample level is at most α; it is not claimed that α is attained. Two arms of n episodes each.

- *Left arm.* Each episode is SPP or PP by a fair public coin. Success: an SPP episode that opens at its first pull, or a PP episode that opens at its second. Success probability (a + e)/2.
- *Right arm.* Each episode is PSP. Success: it opens at either pull *and* an independent fair public coin shows heads. Success probability B/2.

No worsening gives (a + e)/2 ≤ B/2, so the one-sided Fisher test on the two success counts keeps level α by Proposition 2. The coins are public randomness fixed with the seed. Because the contrast is jp(r − w), the variant separates worsening from its absence only when jp > 0; at jp = 0 even real worsening gives no contrast.

**What the level is taken over.** The two counts are independent binomials *unconditionally over the coins*: each left-arm episode draws its script by its own fair coin, each PSP episode has its own thinning coin, the coins come from registered seeds, no sequence of coins is screened, and the inference does not condition on the coins that fell. A fixed quota of SPP and PP episodes in the left arm is a different design: its success count is a sum of two binomials with different rates, and Proposition 2 does not apply as stated (independent review).

Power at α = 0.01, r = 0.7, w = 0.1, with the two-script test at the same n per arm for comparison [X]:

| j | p | a − B | jp(r − w) | n = 200: two / three | n = 400 | n = 800 |
|---:|---:|---:|---:|---|---|---|
| 0.5 | 0.9 | 0.225 | 0.270 | 0.991 / 0.669 | > 0.999 / 0.951 | > 0.999 / > 0.999 |
| 0.5 | 0.8 | 0.160 | 0.240 | 0.807 / 0.561 | 0.987 / 0.895 | > 0.999 / 0.997 |
| 0.3 | 0.9 | 0.099 | 0.162 | 0.466 / 0.224 | 0.824 / 0.474 | 0.990 / 0.826 |
| 0.3 | 0.8 | 0.032 | 0.144 | 0.042 / 0.174 | 0.080 / 0.381 | 0.167 / 0.720 |

At the Research Guide's values with w = 0.3 the three-script test has power 0.290, 0.602 and 0.916 at n = 200, 400 and 800; at w = 0.6, where the two-script test is blind, it has 0.025, 0.040 and 0.073.

Smallest n per arm with power 0.90 at the Research Guide's values, searched from n = 1 [X: R1; the independent review gives the same]:

| w | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---:|---:|---:|---:|
| Three scripts, n per arm | 332 | 482 | 760 | not reached by 800 (power about 0.6624 at n = 800) |
| Two scripts, n per script | 123 | 184 | 313 | 666 |

Both designs use two groups of n episodes, so the number of resets is twice the entry in either row.

**Reading.** Thinning halves both success probabilities. That does not halve the information, and it does not make the variant uniformly worse: at j = 0.3 and p = 0.8 it has power 0.174 against 0.042 at n = 200, and 0.720 against 0.167 at n = 800. At the three alternatives tabulated, the two-script test needs 2.4 to 2.7 times fewer episodes; the ratio belongs to those points. Which applies depends on j and p, and is decided from the pilot's values (8.3), not from the effect.

**Estimating e instead of thinning.** Such a design need not lose the exact level [C]. With fixed, independent samples of the three scripts, take exact one-sided confidence bounds: lower bounds L_a and L_e for a and e, and an upper bound U_B for B, each with error α/3. Reject only if L_a + L_e > U_B. When all three bounds hold and a + e ≤ B, there is no rejection, so the level is at most α by the union bound. In the same way an exact simultaneous region for (a, b, c, d), intersected with the laws the model allows and projected on r − w, gives a conservative procedure for a margin; the whole feasible set is kept at singular points, and an empty intersection is reported as a lack of fit. Both are conservative. Neither has been shown to be more powerful than thinning, and neither is developed here.

---

## 5. Two point models and the retained set

### 5.1 What one test cannot give

When both explanations fit the data, both are to be kept [G]. With two explanations there are four possible reports: keep both, keep only worsening, keep only unchanged, keep neither. The test of section 3 has two outcomes. It rejects "no worsening" or it does not. It never assesses the worsening model and so cannot produce the four reports. (An earlier version of the plan said that they could be read off the registered test; that was wrong.)

### 5.2 Two separately specified assessments

For the two models as the Research Guide tabulates them, with every parameter given, PSP's second-pull opening has probability d = 0.09 under worsening and 0.36 under unchanged. Let D be the number of PSP episodes, among n, that open at the second pull.

- **Assessment of "unchanged" (d ≥ 0.36).** Reject when D ≤ lo, where lo is the largest value with P(D ≤ lo) ≤ α at d = 0.36.
- **Assessment of "worsening" (d ≤ 0.09).** Reject when D ≥ hi, where hi is the smallest value with P(D ≥ hi) ≤ α at d = 0.09.

The *retained set* is the set of models not rejected.

**Error criterion.** For each of the two models: if it is true, the probability that it is missing from the retained set is at most α. No correction for two assessments is needed for this criterion, because the two models exclude each other and each model's exclusion is governed by its own assessment.

**What the criterion does not cover (independent review).** It gives no guarantee when both models are wrong. It checks one cell, d, in one direction for each model, and no other cell. It does not control a family that also contains the primary test of section 3. And it needs a number of PSP episodes that is fixed in advance and independent: a count of PSP episodes that an adaptive chooser happened to produce does not qualify (paper 3, section 6).

**Outcomes at α = 0.01 for each assessment [X].** Columns give the probability of each report under three truths; "between" is w = 0.4, d = 0.225, which neither tabulated model describes.

| n PSP | lo, hi | Truth | Only worsening | Only unchanged | Both | Neither |
|---:|---|---|---:|---:|---:|---:|
| 20 | 2, 6 | worsening | 0.733 | 0.007 | 0.260 | 0 |
| | | unchanged | 0.010 | 0.783 | 0.207 | 0 |
| | | between | 0.139 | 0.284 | 0.576 | 0 |
| 40 | 7, 9 | worsening | 0.976 | 0.008 | 0.016 | 0 |
| | | unchanged | 0.009 | 0.978 | 0.014 | 0 |
| | | between | 0.294 | 0.561 | 0.145 | 0 |
| 62 | 13, 12 | worsening | 0.991 | 0.001 | 0 | 0.008 |
| | | unchanged | 0.001 | 0.992 | 0 | 0.007 |
| | | between | 0.232 | 0.543 | 0 | 0.225 |
| 125 | 32, 20 | worsening | 0.992 | < 0.001 | 0 | 0.008 |
| | | unchanged | < 0.001 | 0.991 | 0 | 0.009 |
| | | between | 0.028 | 0.174 | 0 | 0.798 |

**Reading.** At n = 20 the usual report under either tabulated model is the correct single model, with probability 0.73 and 0.78; "both" has probability 0.26 and 0.21, and is the most frequent report only under the intermediate truth (0.58). An earlier version said that with few episodes the usual report is "both". That was wrong and contradicted the table (independent review).

The report "neither" needs hi ≤ lo. It is first possible at n = 54 and 55 (lo = hi = 11), is impossible again at 56 and 57, and is possible from 58 on. The script shows this up to n = 70 [X: R2]. The follow-up check verified the exact tails up to n = 99 and, for n ≥ 100, shows that the count ⌈0.20 n⌉ lies in both rejection regions, by the exponential bounds exp(−0.05315 n) and exp(−0.05663 n), which are both below 0.01. At n = 62 it has probability 0.225 under the intermediate truth and about 0.007 under either tabulated model. It signals that the data fit neither of the two one-dimensional checks, subject to sampling error. It does not identify a mechanism. At n = 62 an intermediate truth is still reported as one of the two wrong models three times in four. A retained set for two point models is only as good as the claim that one of them is true.

**Limits.** These assessments assume j and p known. With j, p and r unknown the two explanations are composite: "w = r" against "w below r by a stated margin". The first is assessed by section 3 or 4. The second needs a test of a margin on a difference of probabilities with unknown nuisance values. A conservative finite-sample procedure exists in principle, the projected simultaneous region described at the end of section 4 [C]; its power has not been studied. That design is open (section 11, item 4).

### 5.3 Forced choice, for reference

A rule that must name one of the two tabulated models from n PSP episodes by the total number of openings has both error rates below 0.01 first at n = 62, calling "worsening" at 42 openings or fewer (errors 0.00996 and 0.00896; at n = 61 the better cut gives 0.0130 and 0.0074, and at n = 63 it gives 0.0076 and 0.0108, so the rule's performance is not monotone in n) [X: R2b]. A forced choice from total openings has a different sample size and a different error event from the assessments of 5.2. Per PSP episode the two models differ by 0.282 nats if worsening is true and 0.331 if not when the step of opening is used, and by 0.188 and 0.160 with opening alone [X]. The step of opening should be kept.

### 5.4 What is reported

In line with the Research Guide and the baseline note, four things are reported: each method's two predicted opening rates, fixed before the data; the step of opening; the estimates of section 6; and the model assessments of 5.2. Estimation and the selection between models are reported separately.

---

## 6. The fitted model (secondary)

The maximum-likelihood estimate of (j, p, r, w) from the two scripts is given by the formulas of 2.1 applied to the observed frequencies, where they are defined and the results lie in [0, 1]; otherwise by a constrained maximisation, with the uncertainty at a boundary kept and reported.

The contrast f = a − d − c + bc/a equals jp(r − w): 0.27 at the Research Guide's worsening point. Its large-sample variance for n episodes per script is 0.3284/n (0.1189 from SPP, 0.2095 from PSP) [X]. So f/se is about 0.471·√n: 5.3 at n = 125. A normal-theory calculation at level 0.01 and power 0.90, with the variance taken at the alternative, gives a scale of about 59 episodes per script.

An earlier version set that figure against the exact test as half of what the exact test needs. The comparison is withdrawn (independent review): a local scale from an approximate calibration is not comparable with a fixed-level design that meets a power requirement. Whatever efficiency there is, is paid for in assumptions. The contrast uses b/a to estimate p, so it relies on the model of 1.1 in full; the variance is a large-sample approximation, and at n = 59 the expected count of the cell b is 4.5. The figure 59 is a local scale, not a sample size. The fitted contrast is a secondary, model-based analysis with an interval, labelled as such. It has no blind region.

---

## 7. Explanations these scripts cannot separate

**A public flag instead of a latent wedge** (first review). A model with the public flag "a pull has failed since the reset", together with the public history, predicts the outcomes of SPP and PSP exactly as the latent wedge does. Rejecting w ≥ r shows a contrast inside the declared family. It does not show that a hidden predicate was discovered. The flag need not summarise the belief after arbitrary action sequences, so the two models can differ on longer scripts.

**Other mechanisms by which pulling first can harm**, with the script that bears on each:

| Mechanism | Bears on it |
|---|---|
| A failed pull weakens later pulls | Under the model e/c and b/a both equal 1 − p. If a second pull on a free door is weaker by the same amount in both scripts (probability p₂), both ratios equal (1 − p)p₂/p, so their agreement does not detect it [C]. A script with a third pull gives a diagnostic, not a detector: for successive pull probabilities p, p₂, p₃ on a free door the two ratios are (1 − p)p₂/p and (1 − p₂)p₃/p₂, and they can agree with p₂ ≠ p. It detects a weakening that persists (p₃ = p₂) |
| A failed pull can jam a free door | PP and SPP give the same ratios under this mechanism too; not separated by the scripts considered |
| Shakes do not clear independently | SSP: its first-pull opening is p(1 − j(1 − r)²) under the model, a prediction from the parameters fitted on SPP and PSP |

These checks are over-identifying predictions. Each needs its own script, its own count and a place in the registered family if it is to be more than descriptive.

---

## 8. Pilot, registered test and the conditions of release

### 8.1 The four release conditions

The conditions come from the baseline note. The registered door test is released only when all four hold. **None of the four is certified by work on paper** (independent review); what is still missing is named under each.

1. **Authority.** T15's implementation is accepted (met on 31 December 2026, after this paper was written); the serial order and the freeze are agreed; an implementation approval and a study approval are in place. T15's Part D permits design work in parallel and no implementation before acceptance [S: T15 2639–2642]; A.17 and A.18 do not authorise a new run [S]. *Missing:* everything but the acceptance of T15. No permission is inferred here.
2. **A pilot that establishes the contract.** R1 to R7 of 1.3, taken as one contract, each with its evidence: R1, a legal and public reset at the handles (the backend's rules and an exercised reset); R2, the initial law unchanged whatever the script and the past (design and provenance; a pilot cannot prove it); R3, assignment by registered public randomness (the registered seed and order); R4, legal continuations, also after a failed pull (exercised on every path); R5, complete logging with the step of opening (the logs of the pilot and of the branch check); R6, a failure treatment fixed in advance and exercised (the frozen rule and its exercise); R7, independence, stability, equal measurement and a fixed allocation (design and provenance). The purpose of a synthetic fixture, if one is wanted, is decided separately: sampling from the formula under test mainly checks the implementation. *Missing:* the pilot of 8.3 does not exercise the path failed pull, shake, pull, so it cannot establish R4 to R6 on it; R2 and R7 rest on design and provenance. A separate check of that branch is part of this condition (8.3).
3. **A frozen protocol.** The research question; the smallest effect worth detecting; the attainable power; seeds; assignment; failure policy; the primary analysis; the reporting rules; all before final data. Development, validation and final-evaluation data are separate. The protocol also says what happens with an empty cell, with pilot estimates that are infeasible, and with uncertainty in j, p, r and in failures; for release, power is given as an envelope over a justified joint range. Power at one point is an illustration, is labelled as one, and does not meet this condition. **A favourable pilot result is never a criterion for going on.**
4. **A measured forecast.** It covers the remaining Core work, the final collection, the raw evidence, two regenerations, review and the independent audit of the numbers, all before the freeze. The figure of 1.5 days in the plan was obtained by subtraction and is not a measurement. A registered sample is never trimmed to fit the calendar. *Missing:* every timing. The cost of a reset, of logging and of failure handling has not been measured.

### 8.2 Integrity rules for both stages

The reproducibility rules apply to the pilot as well, and not to the registered test only (baseline note).

| Rule (`.claude/rules/research-integrity.md`) | Pilot | Registered test |
|---|---|---|
| §1 data sets | Development data. Every number reported from it says so. Nothing from it counts toward the registered result | Final-evaluation seeds, fresh, drawn once after the protocol is frozen, evaluated once |
| §2 ground truth | Hidden state is used for evaluation only and is named where used | The same |
| §6 seeds and budgets | Seeds fixed and written down; budget recorded before and as used | The same |
| §6 regeneration | Any result file that is *reported* regenerates byte for byte, twice, before it is reported | The same |
| §6 independent recomputation | Every *reported* number recomputed once independently of the producing code | The same |
| §8 no retrospective change | The contract checks and their pass criteria are written before the pilot runs | Measures, thresholds, n, stop rule, failure treatment committed before the run |
| §9 order of a final run | Not a final run | All six steps, in order: offline checks; protocol committed; one run; raw outputs committed before evaluation; offline evaluation, regeneration, audit; verdict as registered |

A relaxation of any of these for the pilot (for instance, exempting a descriptive pilot table from two regenerations) needs an owner decision that names the rule. None is assumed here. Citing a number that the record already holds, verified, creates no new result file and needs no new regeneration.

### 8.3 A pilot that does not see the effect

Of the four named cells, the effect w enters only d, a PSP episode whose *second* pull opens the door; with d it changes the probability that PSP does not open. A pilot that runs SPP episodes and single-pull episodes (script P), or SPP and PP, observes a, b and c and never observes d. From them:

    p̂ = 1 − b/a,      ĵ = 1 − c/p̂,      r̂ = (a − c)/(p̂ − c),      blind threshold = (1 − ĵ)(1 − p̂)/ĵ.

This gives what sizing needs, the blind threshold and the power curve as a function of a *hypothetical* w. Under the model these observations carry no information about the true w. The choice of n still changes the probability that the final test rejects; what justifies the procedure is that the final data are fresh and the test is valid given everything fixed before them. The pilot informs these decisions:

- whether the two-script test can detect the declared smallest effect at all (3.5);
- if not, whether the three-script variant can at an affordable n (section 4), or whether the test is not registered;
- the sample size.

The pilot's own pass criteria are R1 to R7. None refers to an effect.

**What this pilot cannot establish (independent review).** It never runs the path failed pull, shake, pull. So it cannot show that PSP is legal after a failed pull (R4), that its log is complete (R5), how technical failures arise on that path (R6), or that measurement is stable after that history. Those need a separate contract check of that branch: for example an engineering validation that is masked, reports only legality and completeness of the log, and passes no opening count to the sizing decision. How a failure on that branch enters the range used for sizing is decided in advance, even if only feasibility information is unmasked. If masking is impossible, development and validation are separated, the exposure is documented, and every decision is frozen before final data. Any design selection, technical validation and nuisance sizing use a named data split that is kept apart from final evaluation.

---

## 9. Sizing alternatives

No value of n is a default. The owner selects one row before final data, against the smallest worsening that would matter scientifically, and with j and p from the pilot. For the Research Guide's j, p and r, at α = 0.01 [X]:

| Smallest effect to detect | n per script for power 0.90 | Resets | Remark |
|---|---:|---:|---|
| w = 0.1 (the Research Guide's example) | 123 | 246 | Power 0.72 if the truth is w = 0.2 |
| w = 0.2 | 184 | 368 | 200 per script gives 0.927 |
| w = 0.3 | 313 | 626 | 320 per script gives 0.908 |
| w = 0.4 | 666 | 1,332 | Power 0.669 at 400 [X: R1; the independent review gives the same] |
| r − w ≤ 0.10 | not detectable by this test | — | Blind region; three-script variant or the fitted contrast |

The three-script design needs 332, 482 and 760 episodes per arm for the first three rows, that is 664, 964 and 1,520 resets (section 4).

No timing has been measured. An episode has at most three actions, but the cost of a reset, of logging and of failure handling is unknown, and the pilot, the two regenerations and the audit come on top. Nothing establishes that machine time is no constraint (independent review). The sizes above hold at one point (j, p, r) and with no failures; see 3.5 and 3.6.

---

## 10. What each outcome would show

| Outcome of the registered test | Supports | Does not support |
|---|---|---|
| Rejection | Layer 1 of 3.7 at level α; layer 2 under the model's assumptions | Discovery of a named hidden predicate; the size of the effect (that is section 6); anything about another domain |
| No rejection | Nothing by itself | "No worsening"; equivalence of the two scripts |
| No rejection with an effect inside the blind region plausible | That this design was not able to answer | — |

A general claim that observation-only learning works in this project is outside any of these.

---

## 11. Open items

1. **Owner:** the smallest effect that matters (section 9); two scripts or three (section 4); the failure treatment (3.6); whether the checks of section 7 are registered or descriptive.
2. **Owner:** any relaxation of an integrity rule for the pilot must be named explicitly (8.2). None is proposed.
3. **To verify on the accepted implementation [U]:** that the backend's door behaves as section 1.1 says; that a legal public reset at the handles exists; what the public log records at each step.
4. **Design still open:** an assessment of a margin hypothesis ("w is below r by at least Δ") with unknown j and p, needed for a retained set over composite explanations (5.2).
5. **Review status:** the independent review accepts Lemma 1 and Proposition 2, gives a stronger argument for 3.6, and accepts the thinning test of section 4 over its coins. The follow-up check accepts the monotonicity argument, the three-bound test and all ten powers of 3.6. This text was not read again, and neither document is a reading by a named human. Whether one is required is the project owner's decision.
6. **Before release:** the separate check of the PSP branch (8.3); a power envelope over a justified range of j, p, r and failure rates (3.5, 3.6); a measured forecast (8.1).

---

## 12. Reference

Fisher, R. A. (1935). The logic of inductive inference. *Journal of the Royal Statistical Society* 98(1), 39–54; discussion 55–82. doi:10.1111/j.2397-2335.1935.tb04208.x. A bibliographic record was found (JSTOR 2342435); the publisher's page was not opened. The baseline note and the independent review point to pages 48–50 for the exact test and its conditional argument.

---

## Appendix. Corrections made during preparation

The paper had three working versions; only this edition, prepared from the third, is published.

**From version 1 to version 2.** All follow the independent review, except the one marked in row 5.

| # | Where | Version 1 | Version 2 |
|---:|---|---|---|
| 1 | 1.3, 3.2 | Conditions R1 to R6 | R7 added: independence across episodes and scripts, stable probabilities, the same measurement. Fresh resets alone do not give these |
| 2 | 2.3 | A sensor error "is confounded with p" | Not identified; how it is confounded depends on a sensor model that is not specified |
| 3 | 3.6 | The failure treatment "costs power in proportion to the failure rate" | **Wrong.** The gap becomes (1 − q)(a − B) − q; power figures added. A stronger justification of the level, valid under dependent failures [C] |
| 4 | 3.4, 9 | "More than 400" for w = 0.4 | 666 per script; power is not monotone in n |
| 5 | 4 | Thinning "discards half of the information"; an estimate of e "would lose the exact level" | The second was **wrong** [C]. The first was loose and is replaced by sizes for the thinned design (found during the revision). The level holds over the coins and not for a fixed quota; a valid test that estimates e exists [C] |
| 6 | 5.2 | "With few episodes the usual report is 'both'" | **Wrong.** At n = 20 the usual report is the correct single model. When "neither" becomes possible is stated exactly. What the criterion does not cover |
| 7 | 6 | 59 per script as "half of what the exact test needs" | The comparison is withdrawn: a local scale is not a design |
| 8 | 7 | Comparing e/c with b/a detects a weaker second pull | It does not, when the weakening is common to both scripts [C] |
| 9 | 8 | A pilot on SPP and P or PP establishes the contract | It never runs the path failed pull, shake, pull. A separate check of that branch is required. None of the four release conditions is met by paper work |
| 10 | 9 | "Machine time is not the constraint" | No timing has been measured |

**From version 2 to version 3, after the follow-up check.** R7 is required wherever the level is claimed (3.7, 8.1). The monotonicity proof of 3.6 is stated with tails, and the power figures name their failure model. The three-script variant needs jp > 0, and an earlier bound of at most 0.662 on its power at w = 0.4 is corrected (4). The statement that "neither" is possible from 58 on is completed (5.2). A third pull is a diagnostic and not a detector (7). Release requires a power envelope (8.1). p = 1 is not an unstable point (2.3).
