# Paper 1. Protection of correct structures: statements and proofs

**Paper 1 of the T16–T17 research plan (`T16-T17-RESEARCH-PLAN.md`) · Work of 28 December 2026 · Public edition of 1 January 2027**

**Status.** This is a research planning document. Its publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an experimental registration or an authorisation of implementation. It contains mathematics only. Nothing here is an ADR, an implementation, an experiment or a result on project data. The paper was written before the final run of T15 and uses no final result of T15; the accepted results are in section 1.5 of the plan.

**Companions.** Papers 2 (door analysis), 3 (test selection), 4 (public triggers) and 5 (calculations).

**What a reader should know before relying on this paper**

- **Verification.** An independent review reports a line-by-line reading of the first version. It accepts Lemmas 1 and 2, Theorem A, Propositions B1 and B2, Theorem C, Corollary C′ and Propositions D1 to D3 with the precisions now written in, found Proposition B3 false as stated, and found the exit analysis of 5.6 insufficient. Both are corrected. A follow-up check read the corrected text; its remaining points are applied here and were not read again. In the name "independent review", the word "independent" means only that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human, external or complete check.
- **AI disclosure.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented. The reviews are also no certification under the project's integrity rules. Whether a human reader must check the proofs is the project owner's decision (open task 1 in section 10).
- **The main result is narrow.** Theorem C bounds how often a registered route whose own null is true crosses. It is not a guarantee that a correct deployed head is never left: that needs the exit analysis of 5.6, which leaves two exits open.
- The results are about rules stated on paper. Whether T15's code realises the rules as T15's decision record states them was not checked; the code had not been accepted when the paper was written. T15 has been accepted since, and the check is still to be made. Section 9 lists every point of correspondence.
- Theorem A is T15's own theorem. It is restated so that later results can refer to its steps. Propositions B2 and B3 put into symbols two things T15's record already says in words. Theorem C and section 6 are the new material. The question behind Theorem C, and the conditions to start from (surroundings that do not change, new data after every adoption, an error allowance stated in advance), come from the Research Guide [G]. The statements and the proofs were worked out for this paper.
- Corrections to earlier versions are marked where they matter and listed in the appendix. The names of the unpublished working documents (baseline note, independent review, follow-up check) are explained at the head of the plan.

**Evidence tags.** [G] the Research Guide, unpublished research guidance given to this project; it is not the work of this paper's authors. [S] read in the project record of this repository, with file and line; "T15" is `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md` and "IMPL" is `docs/thesis/THESIS_IMPLEMENTATION.md`, both at commit `9b56758`. [X] computed exactly in paper 5. [A] an assumption. [U] not verified. [C] supplied by the independent review and checked for this paper.

**Vocabulary,** as in the plan: *law-correct* (a representation in the closed cube), *interior-correct* (a representation strictly inside) and *boundary-only* (law-correct but not interior-correct).

---

## 0. Results in one table

| Result | Statement | Standing |
|---|---|---|
| Lemma 1 | A product of predictive ratios is a nonnegative supermartingale | standard |
| Lemma 2 | Ville's inequality, conditional on the past at a stopping time, with a threshold known at that time | standard; proved here |
| Theorem A | With probability at least 1 − α, no document in the ledger of a law-correct structure crosses | T15's theorem [S: T15 780–836] |
| Corollary A1 | Given an event of probability ρ, the bound becomes min(1, α/ρ) and no better in general | proved here |
| Example A2 | A law-correct head that is reached on a selected path can be left with conditional probability ½ | proved here; numbers [X] |
| Proposition B1 | Theorem A holds unchanged when the true parameter lies on the boundary of the parameter cube | a reading of T15's proof |
| Proposition B2 | A candidate nested in the head never gains forward evidence: its statistic is at most 1 on every data set | T15 says it in words [S: T15 1152–1154]; proved here |
| Proposition B3 | When the head contradicts no record and already explains every record of the touched part with certainty, no candidate with that touched part gains | corrected; the record states the observation for the stuck units [S: IMPL 9054–9059] |
| Theorem C | Fresh-start protection: over all epochs and routes, including routes registered late, a route whose protected null is true crosses with probability at most α_acq | proved here; accepted by the independent review with the precisions of 5.2 |
| Corollary C′ | The same bound for the sum of a document's entries, when all routes of the epoch share one null | proved here; accepted by the independent review |
| Proposition C″ | One wealth process over the true-null routes only: a second proof of Theorem C for every valid route | [C]; checked here |
| Section 5.6 | Which steps of T15's look can still leave a law-correct head | analysis of T15's text; corrected; two exits stay open |
| Proposition D1 | A removal test for one label with error at most 1/T for every label of rate at least ε | proved here; accepted by the independent review |
| Proposition D2 | The family of valid removal bets and the best one against a given rate | proved here; accepted by the independent review |
| Proposition D3 | A merge test with a certified denominator | proved here; accepted by the independent review under the conditions of 6.4 |
| Section 7 | Five meanings of "correct" and four counterexamples that separate them | proved here; two counterexamples corrected |

---

## 1. Setting and notation

### 1.1 Records and information

A unit produces records z_1, z_2, … in order. A record is an initial state, or a transition (s, a, s′, o): the state before, the attempted call, the state after and the observation [S: T15 Decision 1, from line 636]. Write x_t for the *context* of record t (empty for an initial state; the pair (s, a) for a transition) and y_t for its *outcome* (the initial state; the pair (s′, o)). Outcomes take finitely many values.

Two families of information are used.

- G_t is everything fixed before the outcome of record t is drawn: all earlier records, every random choice of the learner, the policy, the exploration rule and the language model up to that point, and the context x_t.
- F_t is G_t together with the outcome y_t and with every decision the learner completes on the records up to t before the next context is fixed: a look, its registrations, tests, selection and deployment, and any private random number those decisions used. So F_{t−1} ⊂ G_t ⊂ F_t.

Within one record count the order is: outcome, then the look, then the next context. A registration made at a look after record t, its weight, a random tie-break and the head published at that look are therefore all known in F_t, even when several happen at the same count. An entry registered at count σ is scored on the records after σ only. Without this convention a randomised decision taken after an outcome would use randomness that is in neither family (independent review).

A *stopping time* is a record count σ such that the event {σ ≤ n} is decided by F_n for every n. F_σ is the information at that count. Every time at which the learner does something (a look, a registration, a deployment) is a stopping time.

### 1.2 Documents and their laws

A *structure* or *document* M with parameter vector θ gives each record a probability p_M(y | x; θ) [S: T15 Decision 1, from line 636]. Each parameter is the success probability of one Bernoulli choice and ranges over the closed interval [0, 1]. The *closed cube* is the set of all parameter vectors. It is used for the supremum of a likelihood and for limits of laws. Nothing here says that a fitted value of 0 or 1 may be deployed; that is a matter of T15's parameter rule. A document *contradicts* a record when it gives the record probability 0 for every θ.

**Factorisation (T15's Lemma 1) [S: T15 1.4].** For a head M and a candidate X let Θ = Θ(X, M) be the *touched* parameters: every parameter that an item whose written definition differs names in either document, and every parameter that only one document declares [S: T15 690–693]. A touched parameter that also occurs in an item outside the differing ones "is counted in full on both sides and does not cancel" [S: T15 704–705]. On every record that neither document contradicts,

    p_X(z; θ) = T_X(z; θ_Θ) · R(z; θ_rest),      p_M(z; θ) = T_M(z; θ_Θ) · R(z; θ_rest),

with the same factor R, which contains untouched parameters only, where T_X and T_M are products of powers θ_j and (1 − θ_j) of touched parameters, wherever in the document they occur. The lemma speaks of jointly supported histories and of nothing else [S: T15 704]. This paper uses the lemma as T15 states it and does not prove it again; it depends on the definition of the repair language (section 9, row 1).

### 1.3 The statistic

For evidence E (the records after a count r up to the present), write u_j and v_j for the numbers of successes and failures of parameter j in E, n_j = u_j + v_j, and U_j^r, V_j^r for X's counts over the records up to r that X does not contradict [S: T15 709–711]. With prior Beta(a_j, b_j):

    Pred_X^r(E; Θ) = 1[X contradicts no record of E] · Π_{j ∈ Θ ∩ par(X)} B(a_j + U_j^r + u_j, b_j + V_j^r + v_j) / B(a_j + U_j^r, b_j + V_j^r)
    Lmax_M(E; Θ)  = 1[M contradicts no record of E] · Π_{j ∈ Θ ∩ par(M)} (u_j / n_j)^{u_j} (v_j / n_j)^{v_j},      0^0 = 1
    λ = Pred_X^r(E; Θ) / Lmax_M(E; Θ)

[S: T15 1.5, 1.6]. A touched parameter with no trial on E (n_j = 0) has the factor 1; the expression 0/0 is never evaluated [S: T15 717–718]. Once X contradicts a record of E its predictor is 0 for the rest of that segment [S: T15 719–721]. When X contradicts a record before r, the counts U^r, V^r still define a valid starting distribution, but Pred is then "a registered predictor" and "not presented as conditioning on the complete history" [S: T15 722–724]. Two facts are used throughout.

- *Chain rule.* Pred is the probability that the Beta–Bernoulli predictor, started from the counts at r, gives to the touched part of E. It equals the product over the records of E of the one-step predictive probabilities, in any order. (For one parameter the one-step probabilities are (a + U + u′)/(a + b + U + V + u′ + v′) for a success and the complement for a failure; their product telescopes to the ratio of Beta functions.)
- *Maximum.* The function θ ↦ θ^u (1 − θ)^v on the closed interval [0, 1] has maximum (u/n)^u (v/n)^v. So when M contradicts no record of E, Lmax_M(E; Θ) is the largest value of Π_t T_M(z_t; θ_Θ) over the closed cube. When M contradicts a record of E, Lmax is 0 by its indicator.

### 1.4 The ledger and T15's assumptions

One ledger per head structure M. An entry h has a document X_h, a weight w_h ≥ 0 and an evidence start r_h. The weights of a ledger sum to at most 1. A document *crosses* at a look when the sum of w_h · λ_h over its entries reaches 1/α [S: T15 733–778].

T15's assumptions, in the words of the record [S: T15 733–778]:

- **P1.** "For some θ*, the backend's law of an initial state, and of (s′, o) given the past and an attempted (s, a) that M's gate offers, is M's law at θ*."
- **P2.** "Every initial state and every outcome the backend draws enters the evidence once, in order; no record is removed or altered."
- **P3.** "The next call, the exploration draws, an LLM answer, a solver result, a pause, the time of a look and the decision to stop are functions of the past and of randomness independent of the outcomes still to come."
- **P4.** The ledger: a sweep entry is a function of M's document alone; a language-model entry's document, weight and evidence start are functions of the past at registration; the weights sum to at most 1.
- **P5.** "If the backend may have drawn something that is not recorded, no crossing is evaluated in that unit from that moment on."

P5 is not a rule that drops records without looking at their outcome, as an earlier version paraphrased it. P5 stops testing; it does not license dropping anything, and a rule that deletes records, even blindly, is not what T15 assumes (independent review).

In the notation of 1.1, P1 and P3 together say: **for every t whose context M's gate offers, the conditional law of y_t given G_t is p_M(· | x_t; θ*).** P3 includes that the learner's private randomness is independent of the outcomes still to come.

**Definition (law-correct).** M is *law-correct* when P1 holds for M with some θ* in the closed cube: one vector that represents the conditional laws of all contexts together. It is *interior-correct* when θ* can be taken with every coordinate strictly between 0 and 1, and *boundary-only* when it is law-correct but not interior-correct. Since θ ↦ p_M(· ; θ) is continuous and the cube is compact, the laws of the closed cube are exactly the limits of interior laws.

**Assumption E (fixed environment) [A].** Within a unit, the backend's conditional law of an outcome given G_t depends on the past only through the context x_t, and is the same function throughout the unit. Under E, whether a given structure is law-correct is a fact about the structure and the environment, not about the data.

---

## 2. Two lemmas

**Lemma 1 (predictive ratios).** Let σ be a stopping time. For each t let q_t be a function of the outcome, chosen with the information G_t, with q_t ≥ 0 and Σ_y q_t(y) ≤ 1. Let p_t be the true conditional law of y_t given G_t. Put S_n = 1 for n ≤ σ and

    S_n = Π_{σ < t ≤ n} q_t(y_t) / p_t(y_t)      for n > σ.

Then S is nonnegative and E[S_{n+1} | F_n] ≤ S_n for every n. A record that is not scored has q_t = p_t, so its factor is 1.

*Proof.* The event {p_t(y_t) = 0} has probability 0, so the ratio is defined almost surely. Given G_t,

    E[ q_t(y_t) / p_t(y_t) | G_t ] = Σ_{y: p_t(y) > 0} p_t(y) · q_t(y) / p_t(y) = Σ_{y: p_t(y) > 0} q_t(y) ≤ 1.

On {σ ≤ n}, an event decided by F_n ⊂ G_{n+1}, S_{n+1} = S_n · q_{n+1}(y_{n+1}) / p_{n+1}(y_{n+1}) with S_n known in G_{n+1}; so E[S_{n+1} | G_{n+1}] ≤ S_n, and conditioning further on F_n keeps the inequality. On {σ > n}, S_{n+1} = S_n = 1. ∎

**Lemma 2 (Ville's inequality at a stopping time).** Let σ be a stopping time, and let S be adapted, integrable and nonnegative with S_n = 1 for n ≤ σ and E[S_{n+1} | F_n] ≤ S_n for all n. Let c > 0 be known at σ (measurable with respect to F_σ). Then, on {σ < ∞},

    P( S_n ≥ c for some n ≥ σ | F_σ ) ≤ min(1, 1/c)      almost surely.

*Proof.* Let ν be the first n ≥ σ with S_n ≥ c (ν = ∞ if there is none). Since c is known at σ, ν is a stopping time, and ν ≥ σ. Fix an integer N, a number δ > 0 and an event A decided by F_σ inside {σ < ∞, c ≥ δ}. Put A_N = A ∩ {σ ≤ N}; it is decided by F_{σ∧N}. The optional sampling theorem for supermartingales at the bounded stopping times σ∧N ≤ ν∧N gives E[S_{ν∧N} | F_{σ∧N}] ≤ S_{σ∧N}. On A_N, S_{σ∧N} = S_σ = 1. Multiplying by 1_{A_N}/c, which is taken as 0 off A_N, is known at σ∧N and is at most 1/δ,

    E[ 1_{A_N} · S_{ν∧N} / c ] ≤ E[ 1_{A_N} / c ].

On {ν ≤ N}, S_{ν∧N}/c ≥ 1, so P(A_N ∩ {ν ≤ N}) ≤ E[1_{A_N}/c]. Let N → ∞ and then δ → 0: P(A ∩ {ν < ∞}) ≤ E[1_A / c] for every A decided by F_σ inside {σ < ∞}. That is the claim. ∎

For σ = 0 and constant c this is Ville's inequality (Ville 1939). In a unit of finite length no limit is needed.

---

## 3. Result A: T15's theorem, restated

### 3.1 Statement and proof

**Theorem A (T15, Decision 3) [S: T15 780–836].** Fix a structure M. Assume P1 to P5 for M, with θ* anywhere in the closed cube. Then with probability at least 1 − α no document of M's ledger crosses at any look of the unit.

*Proof* (T15's, in the notation above). *Support first.* P1 gives M's law only for contexts that M's gate offers, and a unit may contain records gathered under other heads. Run M's ledger as a hypothetical process from record 0 (its sweep entries are functions of M's document alone), and freeze every process below just before the first record whose context M's gate does not offer. That record is recognised in G_t, before its outcome, and a frozen supermartingale is a supermartingale. Up to the freeze every record has positive probability under M at θ*, almost surely, so M contradicts none and Π_t T_M(z_t; θ*_Θ) > 0. On every history on which M's ledger is actually evaluated at a look, the freeze has not happened: attempts are drawn from the deployed gate, and applicability never shrinks [S: T15 956], so every earlier attempt is one M's gate offers. If that implication failed, the proof would need another support argument; conditioning the whole proof on reaching M is not one (Example A2; independent review).

(i) For an entry h with document X, start r and touched set Θ, define for a record z after r

    Q_h(z | past) = 1[X does not contradict z] · R(z; θ*_rest) · ∫ T_X(z; φ) π_h(dφ | records r + 1, …, t − 1),

the predictive probability of the touched part under X's prior, with the untouched part at its true value. For each φ, R(z; θ*_rest) · T_X(z; φ) is p_X(z; (φ, θ*_rest)) on the records neither document contradicts, by the factorisation. Hence

    Σ_{z: p_M(z; θ*) > 0} Q_h(z | past) ≤ ∫ Σ_z p_X(z; (φ, θ*_rest)) π_h(dφ | …) ≤ 1.

By Lemma 1 with σ = r, the process S_h(n) = Π_{r < t ≤ n} Q_h(z_t | past) / p_M(z_t; θ*), with S_h = 1 up to r, is a nonnegative supermartingale.

(ii) Let W(n) = (1 − the weights registered by n) + Σ_{h registered by n} w_h S_h(n). At a registration W does not jump, because the new entry enters with S_h = 1. Between registrations W is a sum of supermartingales with nonnegative weights known in the past. The weights sum to at most 1, so W ≥ 0, and W(0) = 1.

(iii) The factor R cancels in S_h, and by the chain rule

    S_h(n) = Pred_X^r(E; Θ) / Π_t T_M(z_t; θ*_Θ).

The maximum of Π_t T_M(z_t; θ_Θ) over the closed cube is Lmax_M(E; Θ), and θ*_Θ is a point of the cube. So Lmax_M(E; Θ) ≥ Π_t T_M(z_t; θ*_Θ) > 0, and λ_h ≤ S_h on every path. Therefore Σ_h w_h λ_h ≤ W.

(iv) By Lemma 2 with σ = 0 and c = 1/α, P(W(n) ≥ 1/α for some n) ≤ α. A crossing of any document needs Σ w_h λ_h ≥ 1/α over a subset of the entries, hence W ≥ 1/α. After a class-B fault no crossing is evaluated (P5). The looks at which crossings are evaluated are then a subset of the times of the full process, "whatever decided the fault" [S: T15 872–876]; no assumption that records are missing at random is needed. ∎

### 3.2 What the theorem is about

It is a statement about *one fixed structure* and the *whole unit*. T15 says so: "For a fixed correct document the theorem bounds the event that its ledger crosses at some look. It does not bound that probability given that the session has reached the document" [S: T15 822–824]. Its enumeration test 5, for reaching a correct head and leaving it, checks the unconditional event [S: T15 909].

**Support.** P1 speaks only of contexts that M's gate offers. A sweep entry is scored on all the evidence from record 0 on, including records gathered under earlier heads. Those records are covered because T15 does not let applicability shrink: "Applicability does not shrink; this is asserted at every change of the head" [S: T15 956]. A later phase that allowed a change which shrinks applicability would have to re-examine this step.

**Corollary A1 (conditioning).** Under Theorem A, for every event A with P(A) = ρ > 0,

    P( some document of M's ledger crosses | A ) ≤ min(1, α/ρ).

*Proof.* P(cross | A) = P(cross and A)/P(A) ≤ P(cross)/ρ ≤ α/ρ. ∎

The corollary cannot be improved without using more than Theorem A. If the crossing event has probability exactly α and A contains it, the conditional probability is α/ρ. If ρ is below α, take A inside the crossing event: the conditional probability is 1.

### 3.3 Example A2: the conditional probability is not small

This example is constructed. It shows what the mathematics permits. It is not a description of any T15 run, and how often anything like it happens there has not been measured.

Records carry one binary outcome and a public flag that alternates 0, 1, 0, 1, …. The truth: every outcome is 1 with probability ½, independently. The head M has one case with one parameter; it is law-correct at θ* = ½. The candidate X splits the case by the flag, with one parameter for each value and uniform priors. Its ledger entry has weight 1 and evidence start 0, as a sweep entry has. Take α = 0.01, so the entry crosses when λ ≥ 100.

Let A_m be the event that the first 2m records show 1 at every flag-0 record and 0 at every flag-1 record. P(A_m) = 4^{−m}. On A_m,

    Pred_X = B(1 + m, 1) · B(1, 1 + m) = 1/(m + 1)²,      Lmax_M = (½)^{2m},      λ = 4^m / (m + 1)².

For m = 6: P(A_6) = 1/4096 ≈ 0.000244 and λ = 83.59, below the threshold. If the next record (flag 0) is again 1, which has probability ½, then λ = 140.76 and X crosses [X: paper 5, section G].

Now suppose a learner reaches M at record 12 exactly on A_6, for instance because the pattern that defines A_6 is what triggers the change that leads to M. Then

    P( M's ledger crosses at the next record | M was reached ) = ½,

although M is law-correct and α = 0.01. Theorem A is not violated: the probability of reaching M in this way and crossing at the next record is 1/8192. A crossing is not yet a departure: the learner leaves M only if X is then selected and its deployment succeeds.

**What the example shows.** Unconditional validity alone gives no guarantee conditional on reaching a head. The records that brought the learner to M are here the same records on which M's competitors are scored, and they are not a typical sample. Earlier evidence that is independent of how the head was reached could still be scored validly; nothing in this paper uses that. This is the reason for the fresh start in Theorem C.

---

## 4. Result B: boundary laws, nested candidates and saturated heads

### 4.1 Proposition B1 (boundary)

**Proposition B1.** Theorem A holds when θ* has coordinates equal to 0 or 1.

*Proof.* The proof in 3.1 uses θ* in three places: the sum in step (i) runs over the records with p_M(z; θ*) > 0; the product Π_t T_M(z_t; θ*_Θ) is positive on the records that occur; and Lmax is a maximum over the closed cube, which contains θ*. None needs θ* to be interior. ∎

This is a reading of T15's proof, not a new theorem. The condition is joint: one parameter vector, or one limit of interior vectors, must represent the conditional laws of all contexts together. An unused label alone proves nothing about the other parameters, or about a parameter the case shares with another item. Its use: a head that carries a label the environment never produces (true rate 0), and is right in every other respect, is law-correct, and Theorem A protects it against further false expansions exactly as it protects an interior-correct head.

**What B1 does not say.** It does not say that such a head will be simplified, and it does not say that it cannot be. An earlier version of the plan inferred from the boundary result an explanation of why the 23 stuck units of T15 cannot simplify. That inference is withdrawn (baseline note). The record's own reason is different and direct; it is Proposition B3 below.

### 4.2 Proposition B2 (a nested candidate never gains)

**Proposition B2.** Let X be a candidate whose touched part is a special case of the head's: for every value φ of X's touched parameters there is a point θ(φ) of the closed cube with T_X(z; φ) = T_M(z; θ(φ)) for every record z that neither contradicts. Then on every data set E that the head does not contradict,

    Pred_X^r(E; Θ) ≤ Lmax_M(E; Θ),      so λ ≤ 1.

*Proof.* Pred_X^r(E; Θ) = ∫ Π_t T_X(z_t; φ) π(dφ) = ∫ Π_t T_M(z_t; θ(φ)) π(dφ) ≤ max_θ Π_t T_M(z_t; θ) = Lmax_M(E; Θ), because an average is at most the maximum. If X contradicts a record of E, Pred is 0. ∎

The same point θ(φ) must serve for the whole evidence set. For a document's sum over several entries the bound holds when every entry is nested in this sense and the weights total at most one.

Examples of nested candidates: fixing a Bernoulli parameter of the head at 0 or at 1 (removing a label); giving two cases of the head one common parameter (a merge).

T15 states the same in words for the withdrawal of a forced relaxation: "The usual forward statistic cannot support a withdrawal: the relaxed document contains the other, so its maximised likelihood is not smaller on any evidence" [S: T15 1152–1154]. It also notes the mirror image for the reverse test: an expansion that contains its predecessor "is not rolled back by R2" [S: T15 1200–1202].

**Consequence.** A candidate that is nested in the head in the sense of the proposition cannot cross a threshold above 1 on a forward route with this statistic, whatever the data. A restriction of that kind needs a test with a different null hypothesis; section 6 gives two. A compound edit that restricts one part of the head and expands another need not be nested and is not covered by this statement.

### 4.3 Proposition B3 (a saturated head)

**Proposition B3 (corrected).** Suppose that the head M contradicts no record of the evidence E, and that on E every touched parameter of the head has seen at most one of its two sides: u_j · v_j = 0 for every j in Θ ∩ par(M). Then Lmax_M(E; Θ) = 1, and λ = Pred_X^r(E; Θ) ≤ 1 for every candidate X with that touched set.

*Proof.* The indicator of Lmax is 1 by the first condition. With v_j = 0 the factor is (u_j/n_j)^{u_j} · 0^0 = 1, likewise with u_j = 0, and a parameter with no trial has the factor 1. Pred is a probability, so it is at most 1. ∎

The first condition is needed (independent review). Without it the statement is false: a head whose touched part has no Bernoulli trial at all, and which makes a record impossible, satisfies the saturation condition vacuously and has Lmax = 0.

The record describes the stuck units of stratum E in these terms [S: IMPL 9048–9062]: at the horizon the relaxed cases "have seen the new label in 124 to 203 records each and the old one in none"; the evidence of a candidate "is a ratio against the present model at its best parameter values. The parameter at 1 already explains every record, so the logarithm of that ratio is at most 0 as long as the old label does not come back. The largest found is 0.0."

**What B3 does and does not establish.** It is a statement about the forward statistic on one evidence set, for as long as the saturation lasts, and for a candidate *all* of whose touched head parameters are saturated, the counts being taken over *all uses* of each such parameter on the evidence. The 124 to 203 one-sided records of a relaxed case establish that for a candidate that touches that case only, provided the case's parameter is not shared with another case in which the other side occurred. A candidate that touches further parameters is still covered when all of them are saturated. Where one of them is not, B3 does not apply, and what stands is the record's own observation on those prefixes ("The largest found is 0.0"). B3 is therefore a diagnosis of that observation and not a proof of it for every candidate. The record adds that in 22 of the 23 units a single admissible change at the horizon would end in the meaning of the true model, and that unit 143 needs more than one step [S: IMPL 9054–9059]. Neither B3 nor the record proves that these units could never recover: the saturation ends if the old label returns, the evidence set changes when the boundary moves, and steps other than stage T exist. The record lists as *not known* whether the units would have recovered had the other change been taken [S: IMPL 9086–9089].

**B2 and B3 together** say what the forward statistic rewards: better prediction than the head at its best. A candidate that predicts as well as the head and is structurally simpler, or structurally right where the head is merely adequate, cannot cross.

---

## 5. Result C: protection of acquired heads

### 5.1 Why a second statement is needed

Theorem A leaves three gaps for a head that is reached during learning.

1. It is unconditional. Example A2 shows that the conditional probability of leaving a law-correct head, given that it was reached, can be ½.
2. It is about one fixed structure. A unit can visit several law-correct structures: by B1, a law-correct head with a superfluous label or a superfluous split is still law-correct. Theorem A gives α for each, with no statement across them.
3. Its support argument needs the rule that applicability never shrinks.

Theorem C closes all three for a rule that starts a new ledger each time the head changes. **T15 does not implement this rule.** Whether T16A adopts it is the owner's decision; its cost is in 5.5.

### 5.2 Construction

**Epochs.** Let τ_1 < τ_2 < … be the record counts at which a *successful publication changes the head structure*. Several edits published together are one transition. A refit alone, a failed deployment, and a document that exists only inside a look and is never published do not start an epoch; a segment can restart without a new epoch. Each τ_k is a stopping time. H_k is the head in force after τ_k, and *epoch k* is the stretch of records after τ_k up to τ_{k+1} (or the end of the unit). H_k is known at τ_k. Returning to a structure that was the head before starts a new epoch like any other change.

**Allowance.** Each epoch has an allowance α_k ≥ 0, known at τ_k, with Σ_k α_k ≤ α_acq on every path. An epoch with allowance 0 has no active route. Example: α_k = α_acq / (k(k + 1)), whose sum over all k is α_acq.

**Routes.** In epoch k, *routes* j = 1, 2, … are registered. Route (k, j) has

- a registration time σ_kj ≥ τ_k, a stopping time;
- a weight w_kj ≥ 0;
- a statistic Λ_kj(n), defined for n ≥ σ_kj, nonnegative, equal to 1 at n = σ_kj, computed from the records after σ_kj and from quantities known at σ_kj;
- a *protected null* N_kj: a condition whose truth, under the fixed law of the environment, is determined by what is known at σ_kj. The learner need not be able to tell whether it holds. A condition on the states the unit will visit later, or on what survives later, is not admissible.

Routes are numbered in the order of registration, ties broken by a fixed rule, and a route belongs to the epoch in force when it is registered. The weight, the documents and every tuning quantity of the statistic are known at σ_kj, before any record the route scores. On every path Σ_j w_kj ≤ 1; a route that is never registered has σ_kj = ∞ and weight 0, and a route with α_k w_kj = 0 is inactive: it cannot cross, and nothing is divided by zero. The route *crosses* when w_kj · Λ_kj(n) ≥ 1/α_k for some n in the epoch.

**Validity of a route.** Route (k, j) is *valid* when there is an adapted, integrable, nonnegative process S, with S = 1 up to σ_kj and frozen at the end of epoch k, such that on the event that the protected null is true: E[S_{n+1} | F_n] ≤ S_n for all n ≥ σ_kj, and Λ_kj(n) ≤ S_n for every n from σ_kj to the end of the epoch.

**Forward routes are valid.** A forward route has a candidate document X, a prior π known at σ_kj, the statistic

    Λ_kj(n) = Pred_X(E; Θ) / Lmax_{H_k}(E; Θ),      E = the records after σ_kj up to n,   Θ = Θ(X, H_k),

and the protected null "H_k is law-correct". The prior may be any distribution fixed at σ_kj, for instance Beta counts started from the records up to σ_kj that X does not contradict, which is T15's Pred^r. When X contradicts an earlier record this is a registered starting distribution and not a posterior (1.3). *Proof of validity.* During epoch k the deployed gate is H_k's, so every context is one that H_k's gate offers [S: T15 1328–1333; A: exploration draws only from what the derived gate offers, T15 1323–1326]. If H_k is law-correct, steps (i) and (iii) of 3.1 apply with r = σ_kj: S = Π Q/p_{H_k}(·; θ*) is a supermartingale from σ_kj by Lemma 1, and Λ ≤ S. After the epoch ends, freeze S; a stopped supermartingale is a supermartingale. ∎

Under Assumption E the truth of "H_k is law-correct" is a function of the document H_k, which is known at τ_k. So the indicator I_kj of "route (k, j) is registered and its protected null is true" is known at σ_kj, in the sense that it is determined under the fixed law; the learner does not observe it.

### 5.3 Theorem C

**Theorem C (fresh-start protection).** Under P2, P3, P5 and Assumption E, with epochs, allowances and valid routes as in 5.2,

    P( for some k and j: the protected null of route (k, j) is true and the route crosses ) ≤ α_acq.

More precisely, for each k, almost surely on {τ_k < ∞},

    P( some route of epoch k with a true protected null crosses | F_{τ_k} ) ≤ α_k.

*Proof (route by route).* Fix k and j, and write σ = σ_kj, w = w_kj, I = I_kj.

*Step 1: one process on the whole space.* Let S′ be the process that equals the dominating supermartingale S of the validity condition on {I = 1}, and equals 1 before σ, on {I = 0} (no registration, or a false null), and is frozen at the end of the epoch. The pasting is legitimate because both pieces equal 1 at σ and the event {I = 1} is known then. Both pieces satisfy the supermartingale inequality from σ on, so S′ satisfies the hypotheses of Lemma 2.

*Step 2: conditional bound at registration.* Let B be the event that the route crosses. On {I = 1}, crossing needs Λ(n) ≥ 1/(α_k w) for some n, hence S′_n ≥ c with c = 1/(α_k w). (If α_k w = 0 the route cannot cross.) The threshold c is known at σ. Lemma 2 gives

    P( B and I = 1 | F_σ ) ≤ I · α_k · w      almost surely.

*Step 3: back to the start of the epoch.* Since σ ≥ τ_k, F_{τ_k} ⊂ F_σ. Take the conditional expectation given F_{τ_k}; α_k is known at τ_k:

    P( B_kj and I_kj = 1 | F_{τ_k} ) ≤ α_k · E[ I_kj w_kj | F_{τ_k} ].

*Step 4: union over the routes of the epoch.* Take the countable union over j, exchanging sum and conditional expectation by monotone convergence, and use Σ_j I_kj w_kj ≤ Σ_j w_kj ≤ 1:

    P( ∪_j (B_kj and I_kj = 1) | F_{τ_k} ) ≤ α_k · E[ Σ_j I_kj w_kj | F_{τ_k} ] ≤ α_k.

*Step 5: union over epochs.* Multiply by the indicator that epoch k exists, take expectations and sum over k: the probability is at most E[Σ_k α_k 1{τ_k < ∞}] ≤ α_acq. ∎

Step 3 is the step that the baseline note asks to be written out: the weight of a late route is not known at the start of the epoch, so the bound must be taken at the route's own registration time and then averaged back.

Nothing in the proof needs independence between routes, between epochs or between records. It does need the conditional law of each record given its past, and the supermartingale property of each route under that law. Calibration of each route taken alone would not be enough.

**What the theorem is.** It bounds the event "a route whose protected null is true at its registration crosses". Each null is taken at the route's own registration time, which is stronger and clearer than asking that every later hypothesis be true when the epoch begins (independent review). It says nothing about reaching a correct model, nothing about how fast an incorrect one is corrected, and nothing about T15's rule as it stands.

### 5.4 Corollary C′ and a second proof

T15 lets a document cross on the *sum* over its entries. The route-by-route proof does not cover a sum. The following does, when all routes of the epoch share one null.

**Corollary C′ (summed form).** Suppose every route of epoch k is a forward route, so that all have the protected null "H_k is law-correct", and that finitely many routes are registered by any finite time. Then, on {τ_k < ∞ and H_k is law-correct},

    P( Σ_{j registered by n} w_kj Λ_kj(n) ≥ 1/α_k for some n in the epoch | F_{τ_k} ) ≤ α_k.

*Proof.* On the event that H_k is law-correct, which is known at τ_k, let S_kj be the supermartingales of 5.2 and put, for n from τ_k to the end of the epoch,

    W_k(n) = 1 + Σ_{j: σ_kj ≤ n} w_kj ( S_kj(n) − 1 ).

W_k(τ_k) = 1. W_k ≥ 1 − Σ_j w_kj ≥ 0. The number of routes registered by n is finite but may be unbounded over paths; the terms w_kj S_kj are nonnegative, so sums and conditional expectations exchange by monotone convergence. For the one-step inequality: a route registered at n + 1 enters with S_kj(n + 1) − 1 = 0 and adds nothing; a route registered by n contributes w_kj (S_kj(n + 1) − S_kj(n)), whose conditional expectation given F_n is at most 0 because w_kj ≥ 0 is known. So W_k is a nonnegative supermartingale from τ_k, and Lemma 2 at σ = τ_k with c = 1/α_k gives P(W_k(n) ≥ 1/α_k for some n | F_{τ_k}) ≤ α_k. Finally Σ_j w_kj Λ_kj(n) ≤ Σ_j w_kj S_kj(n) ≤ W_k(n). ∎

The corollary also re-proves Theorem C by a different argument (a single wealth process instead of a union bound), but for forward routes with one common null only. It is not a second proof of Theorem C as a whole, and it does not cover T15's historical ledger when a structure is reached again (independent review). The following does give a second proof of the whole theorem.

**Proposition C″ (wealth over the true-null routes) [C].** In the setting of Theorem C fix an epoch k and let, for n from τ_k to the end of the epoch,

    Z_n = 1 + Σ_{j: σ_kj ≤ n} I_kj w_kj ( S_kj(n) − 1 ),

where S_kj is the dominating process of route (k, j). Then Z is a nonnegative supermartingale from τ_k with Z(τ_k) = 1, it dominates I_kj w_kj Λ_kj for every j and every sum of such terms, and

    P( some route of epoch k with a true protected null crosses, or a sum over true-null routes reaches 1/α_k | F_{τ_k} ) ≤ α_k.

*Proof.* Z ≥ 1 − Σ_j I_kj w_kj ≥ 0. A route registered at n + 1 enters with S − 1 = 0. A route registered by n contributes I_kj w_kj (S_kj(n + 1) − S_kj(n)); I_kj and w_kj are known at σ_kj ≤ n, and on {I_kj = 1} the conditional expectation of the increment is at most 0. For an unbounded number of routes, write Z_n = 1 − B_n + A_n, with A_n = Σ I_kj w_kj S_kj(n) and B_n = Σ I_kj w_kj over the routes registered by n. A new registration adds the same amount to A and to B. For the routes already registered the terms of A are nonnegative, so conditional monotone convergence gives that the expectation of their sum at n + 1, given F_n, is at most A_n; and B is bounded by 1. Monotone convergence is applied to these nonnegative terms, not to the signed increments. An epoch with α_k = 0 has no active route. Lemma 2 at τ_k with c = 1/α_k gives the bound for Z. If a true-null route crosses, I_kj w_kj S_kj ≥ w_kj Λ_kj ≥ 1/α_k, and Z ≥ 1 − Σ_i I_ki w_ki + Σ_i I_ki w_ki S_ki ≥ I_kj w_kj S_kj. ∎

The learner does not need to know which nulls are true: Z is a device of the proof. The proposition is due to the independent review; each step was checked for this paper. It has two uses. It lets a forward sum and separately funded reverse or removal routes share one allowance. And it marks a limit. Entries with different nulls that are all true are covered together. A sum that contains an entry whose null is false can be carried over the threshold by that entry while a true entry stays at 1: the crossing is then evidence against the intersection of the nulls, and it does not identify the true entry as rejected. Neither proof gives a conditional guarantee to a historical ledger that is resumed.

### 5.5 Remarks

**(a) Why earlier records cannot be scored, and where they can be used.** The count τ_k is chosen by a rule that has seen the records before it. Example A2 shows what scoring them does. They may enter everything that is fixed at registration: the prior, the choice of candidates, the weights, the allowance. They are not scored a second time as fresh evidence; a rule that reuses them at a discount needs either prior counts fixed at registration or its own proof.

**(b) What may depend on the data.** The pool of routes of an epoch may be chosen at τ_k from all earlier data. A late route may come from a language model that has read every record up to its registration. The allowance may depend on how the head was reached. None of these may depend on records after the registration they belong to.

**(c) Support.** In epoch k every context is offered by H_k's own gate, so the support condition holds without the rule that applicability never shrinks.

**(d) Thresholds [X: paper 5, section G].** A sweep-like route with weight γ/|pool| in epoch k crosses at Λ ≥ |pool| · k(k + 1) / (α_acq · γ). With the pool of 3,007 [S: T15 Decision 6.3] and α_acq = 0.01:

| Epoch k | Share γ = 1 | nats | Records at certainty against ½ | Share γ = ½ | nats | Records |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 601,400 | 13.31 | 20 | 1,202,800 | 14.00 | 21 |
| 2 | 1,804,200 | 14.41 | 21 | 3,608,400 | 15.10 | 22 |
| 3 | 3,608,400 | 15.10 | 22 | 7,216,800 | 15.79 | 23 |
| 5 | 9,021,000 | 16.02 | 24 | 18,042,000 | 16.71 | 25 |
| 12 | 46,909,200 | 17.66 | 26 | 93,818,400 | 18.36 | 27 |

"Records at certainty against ½" is the number of records a candidate that predicts with certainty needs against a head that predicts ½; it is a scale, as T15's own column is ("They are not sample sizes" [S: T15 878–896]). For comparison T15's S1 threshold is 300,700, 12.61 nats, 19 records. If a unit has at most 12 deployments (T15 allows at most 12 looks with one deployment each [S: T15 1320–1326]; whether T16 keeps that cap is open [A]), an equal allowance α_acq/12 gives 3,608,400 (15.10 nats, 22 records) in every epoch: worse than k(k + 1) in epochs 1 and 2, equal in epoch 3, better from epoch 4 on. The equal split is valid only if the rule itself caps the number of funded epochs at 12; an epoch beyond the cap has allowance 0. The theorem needs allowances known at entry and a total respected on every path. Which schedule is used is a choice of protocol, to be fixed before any data.

**(e) The cost.** The threshold itself costs one to eight records at certainty. The larger cost is that evidence gathered before the head was reached is not scored: after each change the count starts again. How much power this loses in the Wedge strata is an empirical question the theorem does not answer.

### 5.6 Exit analysis: which steps can leave a law-correct head

Theorem C bounds crossings of registered routes. A head can also change in other steps of T15's look [S: T15 1072–1098, 1100–1161, 1186–1202].

**The event.** An *exit* is the first successful publication of a structure other than the protected structure H while H is in force. Three further things are tracked apart: whether the new law is incorrect (a different law-correct structure is an exit without harm), whether the change becomes permanent, and how long any harm lasts. A later restoration does not undo a harmful publication.

The table takes each step in T15's order, for a head H that is law-correct and was published at τ, with complete trustworthy records.

| Step of the look | Can it publish another structure? | Under a law-correct head |
|---|---|---|
| 1. R1 (rollback on a record against a provisional change c) | yes | Needs a record of the segment that H makes impossible. Probability 0 under the true conditional law. The argument is made for H as published, before any rollback or internal edit of the same look; T15 freezes the evidence E through the look. |
| 2. Segment check | no; closes the segment | Needs a record impossible under H. Probability 0. |
| 3. R2 (reverse test, R_c ≥ 20) | yes, to the rebased deletion document | **Open exit.** R2 examines every eligible provisional *tested* change, the most recent first, and acts on the first with R_c ≥ 20 [S: T15 1078–1081]. A forced F1 change is not a tested change. For one fixed pair (H, H∖c), with the predictor fixed before the outcomes it scores and a fresh segment, the probability that R_c ever reaches 20 is at most 0.05 given the segment's start, however many looks examine it (Lemmas 1 and 2). If the deletion document actually used is nested in H, R_c ≤ 1 by B2; that must be checked for the rebased pair, because the deletion can remove genuine dependents. "At most one rollback in a look" is not "at most one test": see the accounting below. |
| 4. Confirmation | no; status only | No structural effect. It can end a change's exposure to R2, and it can make a withdrawal W possible in the same look. |
| 5. Stage F (forced repair) | yes | Stage F acts when the head contradicts a trustworthy complete record of the *whole* history D_n, not only of the new segment [S: T15 1085]. Probability 0 needs two things. No later record is impossible under H: that is law-correctness. And no retained earlier record is: that follows because attempts are drawn from the deployed gate and applicability never shrinks [S: T15 956], so every past attempt is one H's gate offers, and H gives its outcome positive probability. A correct future cannot clear an old contradiction: a head published while contradicting a retained record stays "repair pending" or "refuted-unresolved" [S: T15 1188–1198]. |
| 6. Stage T | yes | Theorem C for single crossings and Corollary C′ for a document's sum, *under the fresh-start rule*. T15 resumes a structure's old ledger and repeats stage T within one look from each new head [S: T15 762, 1086–1089]; a head that exists only inside a look has no data of its own. Mapping one look's chain of changes to routes needs a rule (open task 7). As T15 has it, this step is covered by Theorem A for the fixed structure and by nothing conditional. |
| 7. Replacement W_A (withdrawal of a forced relaxation A) | yes: H∖A is deployed at once [S: T15 1115–1118] | **Open exit.** It can be the first departure, with no forward crossing at all. See below. |
| 8. Refit | no | Values only. |
| 9. Deployment; a failed deployment (7.7) | publishes what the earlier steps chose | No further structure. A failure restores the previous deployment; registrations and spent weights are kept [S: T15 1166–1184], so a failed attempt is not a free restart. |
| Class-B fault (Decision 4) | — | Stage T, forward confirmation, the reverse test and replacement are closed for the unit. R1 and forced repair continue on trustworthy complete records, and so do refits and deployments [S: T15 857–860, 1193]. Exits through R1 and stage F therefore remain available. That a step is available says nothing about its probability: under a law-correct head that rests on the arguments of rows 1 and 5. **So it would be wrong to say that nothing leaves after a class-B fault.** |
| A rule that picks among qualifying changes (the first idea at IMPL 9090–9095) | chooses which crossing is taken | No new exit, provided every departure still needs a covered crossing. |

**Accounting for R2.** The event and the count must have the same scope. A *pair* is an eligible, non-nested, provisional tested change exposed to R2 on a fresh segment under a law-correct protected head; its predictor, its start and its eligibility are fixed before its outcomes are scored. A pair is counted once for each fresh segment, not once for each look. It is counted when the segment starts, before its outcomes, and it counts even if an earlier reversal in the order of examination keeps it from being examined. Let N be the number of pairs over a stated risk period. Summing the conditional bounds of 0.05 and averaging,

    P( a funded route with a true null crosses, or R2 fires on one of the N pairs ) ≤ min( 1, α_acq + 0.05 · E[N] ).

For one head H, the risk period is that spell of H up to its first exit, and N counts the pairs of that spell only. For a statement about the whole unit, N counts the pairs of every protected spell up to its first exit, re-entries included. For a statement conditional on the past at τ_k, use α_k and the conditional expectation of the pairs of epoch k. A count for one head cannot pay for the risk of the whole unit. A cap on N that the rule itself enforces can replace E[N]. The realised count cannot be substituted after the data are seen. The withdrawal W and the other exits are not in this bound.

Counting segment starts instead of pairs would be wrong (independent review). A counterexample: in one segment let two disjoint events each have true probability 0.05, and let two fixed predictors each put all their mass on their own event. Each ratio reaches 20 with probability 0.05; testing in order and acting on the first hit gives 0.10. The example shows the gap in the inference; it is not claimed that this pair occurs in Wedge.

**Consequences for a statement about the head, not only about routes.** Three ways are open, and the choice is the owner's.

1. *Give R2 a route.* Every new pair (change, segment), including a restart of the segment on the same head, draws its weight from one pathwise allowance and fires at R_c ≥ 1/(α_k w_R) instead of 20. Theorem C, or Proposition C″ with a shared allowance, then covers it. The price: a wrong tested change is reversed later. This changes T15's rule.
2. *Keep R2 at 20 and say so.* The bound is the one displayed above. It grows with the number of exposed pairs.
3. *Limit the claim.* State protection only for heads all of whose tested changes are permanent or nested. This removes the R2 exposure and nothing else; the withdrawal W still needs its own treatment.

**The withdrawal W.** A withdrawal W_A opens only when all of these hold: the unit is open; the head contradicts no record of D_n; every active change other than A is permanent; A has no genuine dependent; the reduced document H∖A is valid and contradicts no record of D_n; W_A is not closed for the unit [S: T15 1107–1113]. On opening, the reduced document is deployed at once. Trials are classified under the rebased counterfactual with A restored. Each parameter of A needs 59 identified retained-label trials and no excluded-label record on W_A's segment; ambiguous and missing records advance nothing; the counts start again when the boundary moves; an excluded-label record leads to a restoration by R1, whose deployment can itself fail [S: T15 1120–1161].

For a label of true rate θ on its trials, (1 − θ)^n is the probability that n *prespecified* trials at a constant conditional rate θ show no excluded label: 0.94, 0.74, 0.55, 0.30 and 0.049 at n = 59 for θ = 0.001, 0.005, 0.01, 0.02 and 0.05 [X]. These numbers show how weakly 59 clean trials protect a rare label. They are **not** the probability that a withdrawal opens, and not the probability that one becomes permanent: the opening is gated and selected, several parameters must pass, the counts restart, and none of that is described by a fixed clean sequence. Conditioning afterwards on having reached n trials, stayed eligible or avoided a reset is not valid. (An earlier version read them as probabilities of permanence, which was wrong; independent review.) T15 itself states that the count "is not a simultaneous or anytime-valid statement" [S: T15 1156–1161]. The options for W are in section 6.6.

This table reads T15's decision text. Whether the code follows that text is a row of section 9.

### 5.7 The combined statement

Let T15's α = 0.01 protect the start head (Theorem A) and α_acq = 0.01 protect acquired heads under the fresh-start rule (Theorem C). If the start head is law-correct, the probability that its ledger crosses, or that any route with a true protected null crosses in any later epoch, is at most 0.02 by the union bound. This is an upper bound for the union of those two crossing events. It is not a measured rate, and the true probability may be much smaller. It is not a bound on leaving a correct head: the exits of 5.6 through R2 and W are outside it. And it supposes that the start ledger is funded once; a fresh start ledger at every return to the start structure would need new funding.

### 5.8 What Theorem C does not say

- For the forward construction, nothing about a head that is not law-correct (the abstract statement about routes is wider; see below). It is not a power statement: it does not say that a wrong head is left.
- Nothing about reaching a law-correct head.
- It bounds routes. For the head itself, add the exit analysis of 5.6.
- The abstract theorem is about routes. A route whose own null is true is covered even on a head that is wrong in another respect, if a dominating process exists. The forward construction of 5.2 is narrower: it needs the head's full conditional law and complete records with the true states (P2). A variant for learning from public observations (T17) would need its own observable predictor and null.
- For the forward construction, a head that is nearly but not exactly law-correct is outside it, as it is outside T15's theorem [S: T15 "Not covered"].
- A guarantee that a route rarely crosses under its null is not a reason to register the route. Which routes exist is a design decision.

---

## 6. Result D: tests for a restriction

By Proposition B2 the forward statistic cannot support a restriction. A restriction is supported by evidence against the claim that it would be wrong. That claim becomes the null hypothesis.

### 6.1 Removing one label

**Setting.** A case of the head has two labels, the *retained* label and the *candidate* label ℓ, with a parameter for the choice. A *trial* is a record that selects the case and on which the two labels give different records. Trials are numbered i = 1, 2, … in the order they occur after the registration of the test; y_i = 1 if the trial shows ℓ, y_i = 0 if it shows the retained label.

**Two requirements on the trials.**

- *Predictable.* Whether record t is a trial is decided before its outcome is drawn (with G_t). A rule that decides after seeing the outcome whether the record counts is not allowed.
- *Distinguishable.* On a trial the two labels give different records, so the outcome shows which label occurred.

T15's classification into identified, ambiguous, excluded-label and missing records [S: T15 1120–1135] meets these requirements if a record's class other than by its label is fixed by its context. Whether that holds in the implementation, in particular for *missing* records, is a row of section 9 [U]. If whether a record is missing can depend on its outcome, skipping it is not covered by the argument below.

**Null hypothesis H0(ε), for 0 < ε < 1.** At every trial, the conditional probability of ℓ given G_t, the same information that decides whether the record is a trial, is at least ε.

**Statistic.** M_0 = 1 and M_i = M_{i−1} · 1{y_i = 0} / (1 − ε). So M_i = (1 − ε)^{−i} while no trial has shown ℓ, and 0 afterwards.

**Proposition D1.** Under H0(ε), for every T > 1, P(M_i ≥ T for some i) ≤ 1/T, conditionally on the past at registration. The test first reaches T after

    n(ε, T) = ⌈ ln T / (−ln(1 − ε)) ⌉

trials, all of which show the retained label.

*Proof.* Let p_i ≥ ε be the conditional probability of ℓ at trial i. Then E[1{y_i = 0}/(1 − ε) | past] = (1 − p_i)/(1 − ε) ≤ 1. Because the trials are predictable, the product over trials is a product over records in which non-trials contribute the factor 1, so Lemma 1 applies (with q_t(y) = p_t(y) · 1{y is not ℓ}/(1 − ε) on trials, whose sum is at most 1). Lemma 2 gives the bound. The count follows from (1 − ε)^{−n} ≥ T. ∎

| ε | T = 20 | T = 100 | T = 400 | T = 1,200 | T = 2,400 |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 149 | 228 | 297 | 351 | 386 |
| 0.05 | 59 | 90 | 117 | 139 | 152 |
| 0.10 | 29 | 44 | 57 | 68 | 74 |
| 0.20 | 14 | 21 | 27 | 32 | 35 |

[X: paper 5, section G]

**Relation to T15's count of 59.** T15 makes a withdrawal permanent after 59 identified retained-label trials with no excluded-label occurrence, and derives 59 from the one-sided 95 percent bound 1 − 0.05^{1/59} [S: T15 1152–1161]. The number equals n(0.05, 20). The procedures differ: T15's is a fixed-count rule for one parameter and one window, and T15 says that it is not anytime-valid and not simultaneous across parameters, windows or repeated withdrawals. D1 is valid at every trial, and a threshold T = 1/(α_k w) makes it a route of Theorem C. The price of that is a larger count: with α_k w = 1/400, 117 trials instead of 59. The equality of T15's 59 with n(0.05, 20) is numerical. D1 covers one test from its registration; a rule that starts the count again after a reset is a family of tests, a much weaker requirement to pass than one window, and each restart needs its own funding.

### 6.2 The family of valid bets

**Proposition D2.** For any b_i in [0, 1/(1 − ε)] chosen before trial i, the process

    M_i = M_{i−1} · ( 1 + b_i · ( 1{y_i = 0} − (1 − ε) ) )

is a nonnegative supermartingale under H0(ε). The choice b = 1/(1 − ε) is the test of 6.1. Against a constant rate 0 < p < ε the expected logarithmic growth per trial is largest at b* = (ε − p)/(ε(1 − ε)) (at p = 0 the best bet is the endpoint b = 1/(1 − ε)); the factors are then (1 − p)/(1 − ε) on a retained trial and p/ε on a trial that shows ℓ, and the growth is KL(Bernoulli(p) ‖ Bernoulli(ε)).

*Proof.* The factor is 1 + bε ≥ 0 when y = 0 and 1 − b(1 − ε) ≥ 0 when y = 1. Its conditional mean is 1 + b((1 − p_i) − (1 − ε)) = 1 − b(p_i − ε) ≤ 1 under H0. For the optimum, differentiate (1 − p) ln(1 + bε) + p ln(1 − b(1 − ε)) in b: the derivative vanishes when (1 − p)ε(1 − b(1 − ε)) = p(1 − ε)(1 + bε), that is at b*; the function is concave in b. Substituting gives the two factors, which are the likelihood ratio of Bernoulli(p) to Bernoulli(ε). ∎

| Bet tuned to rate p (ε = 0.05) | Growth per trial (nats) | Factor after an ℓ-trial | Trials for T = 20 | for T = 400 |
|---:|---:|---:|---:|---:|
| 0 (the test of 6.1) | 0.0513 | 0 | 59 | 117 |
| 0.005 | 0.0345 | 0.10 | 87 | 173 |
| 0.01 | 0.0247 | 0.20 | 121 | 242 |
| 0.02 | 0.0121 | 0.40 | 247 | 493 |

[X: paper 5, section G. The trial counts for p > 0 are ln T divided by the growth, a scale and not an exact count.]

The all-or-nothing bet is fastest when ℓ never occurs and is destroyed by one occurrence. A tolerant bet survives occurrences and is slower. Which to use is a design choice to be made before data.

### 6.3 What the removal test does and does not establish

- **It protects labels of rate at least ε, and no others.** For one fixed rate θ > 0, the probability (1 − θ)^n that n trials show no ℓ can be made as small as wanted by taking n large. What cannot be had is a bound that is uniform in θ: for every finite n the supremum of (1 − θ)^n over 0 < θ < ε is 1. More generally, a test of finite length that removes a label of rate 0 with substantial probability removes a label of rate close enough to 0 with nearly the same probability, by continuity. (The broader statement, that no finite test can make the probability small, is wrong; independent review.) This is not a defect of the test. It is why "ε-minimal" (section 7) is a different notion from "law-correct".
- **It speaks of the trials that occurred.** H0(ε) is about the trial sequence. If the label is needed only in states that the policy did not visit during the test, the test can pass and the removal is wrong there. The removal must be reported with the states its trials covered. This is the coverage requirement of the research-integrity rules (RI 4, `.claude/rules/research-integrity.md`).
- **ε is a declared tolerance, not an estimate.** It is fixed before the data.
- **A valid route is not an authorisation.** That the error of a removal route is bounded does not decide whether the language should contain removals. That is an owner decision (the withdrawal W is the one exception T15 authorises, [S: T15 1100–1105]).

### 6.4 Merging two cases

**Setting.** Two cases with Bernoulli parameters θ_1 and θ_2. The restriction gives them one common parameter. Its error would be that the parameters differ.

**Null hypothesis H0(δ), for 0 < δ < 1.** |θ_1 − θ_2| ≥ δ, both parameters constant over the trials. The two cases are fixed sets of contexts named at registration, their trials are selected predictably, and the prior of the merged predictor is fixed at registration. A null whose truth depends on which states are sampled later is not admissible (5.2).

**Statistic.** With E the trials of the two cases after registration,

    Λ_merge(E) = Pred_merged(E) / D(E),      D(E) ≥ sup { L(E; θ_1, θ_2) : |θ_1 − θ_2| ≥ δ },

where Pred_merged is the Beta–Bernoulli predictive probability of E under one common parameter, L is the likelihood θ_1^{u_1}(1 − θ_1)^{v_1} θ_2^{u_2}(1 − θ_2)^{v_2}, and D is any *certified upper bound* of the supremum.

**Proposition D3.** Under H0(δ), P(Λ_merge ≥ T at some time) ≤ 1/T, conditionally on the past at registration.

*Proof.* Let (θ_1*, θ_2*) be the true parameters; they lie in the null set. S = Pred_merged(E)/L(E; θ_1*, θ_2*) is a product of predictive ratios, hence a supermartingale by Lemma 1. D(E) ≥ L(E; θ_1*, θ_2*), so Λ_merge ≤ S, and Lemma 2 applies. ∎

**The denominator must not be underestimated.** If a numerical search returns less than the supremum, Λ is too large and the proof fails. (The error need not then exceed the bound in every instance, but nothing guarantees that it does not.) A case with no trial has no sample proportion, and its coordinate is free. The other coordinate x stays constrained: some value of the free coordinate lies at distance δ or more only if x ≤ 1 − δ or x ≥ δ. For δ ≤ ½ that is every x, and the supremum is the unconstrained maximum of the observed case. For δ > ½ the middle is excluded and the supremum is taken over the two allowed intervals: with one success, one failure and δ = 0.75, the unconstrained maximum is 0.25 at x = ½, and the supremum over [0, 0.25] ∪ [0.75, 1] is 0.1875. The unconstrained maximum is always a safe upper bound, if a loose one. With no trial in either case the supremum is 1. So the supremum is not the unconstrained maximum in every case (corrected by the follow-up check). The null set is the union of the two convex pieces {θ_1 − θ_2 ≥ δ} and {θ_2 − θ_1 ≥ δ}. On each piece the logarithm of L is concave, so its maximum is either the unconstrained maximum (u_1/n_1, u_2/n_2), when that point lies in the piece, or lies on the edge θ_1 − θ_2 = ±δ.

*Certificate.* On an edge, g(θ) = ln L(E; θ + δ, θ) is concave in θ on its interval [lo, hi]. For any point θ_0 strictly inside the interval, where g is finite and differentiable, concavity gives g(θ) ≤ g(θ_0) + g′(θ_0)(θ − θ_0) for all θ, hence

    max g ≤ g(θ_0) + max( g′(θ_0)(hi − θ_0), g′(θ_0)(lo − θ_0) ).

The right side is computable in exact or interval arithmetic and tends to max g as θ_0 approaches the maximiser. The tangent point θ_0 is taken strictly inside the interval, where g is finite and differentiable; an endpoint is handled as a limit. Both orientations of the edge are checked. D is the exponential of the larger of the two pieces' certified bounds. Every rounding goes outward: upward for D, through the logarithms and the exponential, and downward for the numerator.

**Rate [X].** If the truth is θ_1 = θ_2 = ½ with equal numbers of trials in the two cases, the nearest null points are (½ + δ/2, ½ − δ/2) and its mirror image, and the leading drift of the statistic is −½ ln(1 − δ²) nats per trial: 0.00503 for δ = 0.10 and 0.0204 for δ = 0.20. That drift supposes a denominator that is tight on the logarithmic scale (the valid choice D = 1 gives no growth at all), and it leaves out the prior's term of order ln n and the random fluctuation of the likelihood, including which of the two signs the supremum takes. Dividing ln 1,200 by the drift gives 1,411 and 347: scales of information, not waiting times. A merge test is therefore expensive at small δ, and this cost, not the mathematics, decides whether it belongs in a thesis-sized study.

### 6.5 Composition with Theorem C

A removal or merge test is a valid route in the sense of 5.2 with its own null H0 as the protected null, stated on trials defined at registration, and statistic M or Λ_merge started at its registration. The dominating process needs H0 only. Adding "H_k is law-correct" to the null is unnecessary here and would be wrong for a withdrawal that is already deployed (6.6). Theorem C then bounds, across all epochs and routes together, the probability that any restriction whose null is true ever crosses.

### 6.6 The withdrawal W in the light of 6.1 to 6.5

T15 deploys the withdrawn document at once and makes it permanent after 59 clean trials [S: T15 1115–1118, 1152–1161]. Three options for T16A, none decided here:

1. **Keep T15's rule and report it as T15 does**: a registered count rule, not an error-controlled test.
2. **Keep the immediate deployment and replace the permanence criterion** by the route of 6.1 with threshold 1/(α_k w). After the withdrawal opens, the deployed head is the reduced one, and it may be wrong, for instance when the label is real and shows on the support visited. (A real label can also be indistinguishable there, and the head can have other defects, so the reduced head is not wrong exactly when the label is real.) The route's null therefore cannot mention the deployed head. It is a separate statement about the true law, fixed at registration over the eligible contexts and independent of which visits happen later: at every prespecified, distinguishable trial of the *restored reference document* (the rebased counterfactual with A restored), the excluded label has conditional probability at least ε. A real label of rate below ε, say 0.001 at ε = 0.05, can be removed wrongly without any true null of this kind being rejected. Each window and each changed reference is a new test with its own funding. Separate allowances for the parameters suffice. For one joint decision that needs every parameter to pass, fixed in advance, false permanence is controlled within a window whenever at least one component null is true: the event is then contained in the rejection of that component, and no independence is needed. This does not protect separate decisions on the single components at the same time. Either way the bound is on permanence. It does not bound the initial deployment of the reduced document.
3. **Test first, deploy after.** The label stays deployed until the removal route crosses. For a label of rate at least ε, with valid trials, fresh evidence and funding, the removal then happens with probability at most the route's share. It does not protect every label of positive rate, and a bound of this kind does not by itself authorise a new operation. The cost: the simpler model is deployed later.

Options 2 and 3 change behaviour that T15 fixed with an owner decision of 24 December 2026 [S: T15 1103–1105]. Either needs a new owner decision.

**Which label.** T15's withdrawal removes the label that a forced repair *added* [S: T15 1103–1105]. In the 23 stuck units the label that would have to go is the *old* one, which occurred in none of 124 to 203 records while the new one occurred in all [S: IMPL 9048–9049]. T15 has no operation for that. The record lists "a withdrawal to the new label in the place of the old one" among four ideas "thought of after these data were seen", each of which "needs new ones" [S: IMPL 9090–9095]. Proposition D1 applies to either label, since the test does not care which label is the candidate. Two cautions follow. Records seen before a test is registered do not count towards it. And a removal rule designed after seeing these 23 units cannot be evaluated on them.

---

## 7. Five meanings of "correct", and what separates them

| Name | Definition | Decided by |
|---|---|---|
| **Law-correct** | P1 holds for some θ* in the closed cube | the environment |
| **Boundary-only** | law-correct, and every such θ* has a coordinate at 0 or 1 | the environment |
| **Family recovered** | the head is semantically equivalent to the document that generated the environment: "the same applicability and the same family of distributions, parameters matched one to one by their uses, over the reachable states of the true document", with priors reported apart [S: T15 1607, 1612–1615] | comparison with the generating document |
| **ε-minimal for a declared menu** | law-correct, and for every restriction of the declared menu the null hypothesis of its test is true (every removable label has rate at least ε; every mergeable pair differs by at least δ) | the environment and the menu |
| **Decision-equivalent** | planning with the head gives the same value on the stated tasks as planning with the truth | the environment, the tasks and the planner |

**Implications, with their conditions.** Family recovered implies law-correct on the support the comparison covers, when the generating document is in the language: T15's comparison is over reachable states and sets priors apart, so the contexts, the initial law and the environment must be matched to that scope before P1 is inferred. ε-minimal implies law-correct by definition. Law-correct at the right parameter vector implies decision-equivalent only with the same rewards, information and feasible actions, and with exact planning or one specified planner for both; a gate that offers less than the environment allows can remove the best action. No converse holds:

**Counterexample 1 (law-correct, not family recovered, and not minimal).** The generating document has one case with one parameter θ. The head has split the case in two with parameters θ_1, θ_2. With θ_1 = θ_2 = θ the head is law-correct. It is not the generating family. A menu with a merge test would find the restriction available.

**Counterexample 2 (minimal for the menu, not family recovered).** In counterexample 1, declare a menu without merges. No restriction of the menu applies, so the head is ε-minimal *for that menu*. Minimality is always relative to a menu, and the menu must be named with the claim.

**Counterexample 3 (two law-correct documents; the family is not identifiable).** Two Bernoulli cells. Family A ties them: (p, p). Family B opposes them: (q, 1 − q). Each has one parameter and neither contains the other. They meet at (½, ½). If the truth is (½, ½), both are law-correct, and *as point laws* they give every data set the same probability, so no evidence about the law prefers one. Their likelihood families differ, and their predictions integrated over a prior can differ, so a statistic of the kind used here can favour one on a finite sample. Whether each is minimal depends on the menu: with a merge test for equal rates in the menu, B is not minimal at q = ½, because that restriction is available. Both are minimal for a menu that only deletes labels, with ε = 0.1 (the plan's example); in general, only for a menu with no applicable equal-rate merge and a suitable ε. "Minimal under any menu" would be too broad (independent review). If B generated the data, a learner that ends at A has not recovered the family, and no test of the law can fault it. Recovery must be scored against a class of indistinguishable documents, not against one winner (RI 4).

**Counterexample 4 (decision-equivalent, not law-correct) [C].** One action is mandatory and its reward is 1 with certainty. The head also describes a sensor that plays no part in the task and fixes its probability at a wrong value, with no free parameter. Every policy has the same value under the head and under the truth, and the head's law is wrong. The stuck units are not such an example. Their mean return is 1.3629 under S1 and 1.3634 under S0 at factor 10³ [S: IMPL 9080–9084]. Similar sample means do not prove equal values, and a relaxed head whose fitted rate is near 1 may represent the exact law at the boundary, in which case it is law-correct after all (independent review). Conversely a law-correct head with poorly estimated parameters may plan worse than a wrong head. Structural recovery, law-correctness and planning value are separate claims (RI 5).

---

## 8. Limits of the whole paper

1. **Exactness.** Every guarantee of the forward construction is for a head that is exactly law-correct. A route with its own null needs that null to hold exactly (5.8, 6.5). Nothing is proved for a head or a null that is close.
2. **Hidden states.** Lemmas 1 and 2 and the abstract Theorem C do not need the true states: a route with an observable predictor and a null about observable laws is covered. The forward construction does need them, because its touched factors are products over records that contain the states. With public observations only, the likelihood is a sum over hidden paths and that factorisation fails. T17 needs its own predictor, null and analysis, and paper 2 does not use any result of this paper.
3. **Fixed environment.** Assumption E excludes an environment that changes within a unit.
4. **Routes, not heads.** Theorem C is about registered routes. Section 5.6 lists the other exits.
5. **Error, not power.** No result says that a wrong head is corrected or that a recoverable structure is recovered.
6. **Rare labels.** The removal test protects rates of at least the declared ε. No test of finite length that removes a label of rate 0 with substantial probability protects, uniformly at a small error level, every label whose rate is positive and arbitrarily small. A test that never removes protects every rate, trivially (6.3).
7. **Rules on paper.** The rules analysed are those of T15's decision text and of this paper. Section 9 lists what must be checked in code.
8. **Familiar ingredients.** Lemmas 1 and 2 are classical. The form "predictive numerator over maximised null likelihood" is that of universal inference (Wasserman, Ramdas and Balakrishnan 2020). Spending an error allowance over a sequence of hypotheses that arrive over time is online control of the familywise error rate (Tian and Ramdas 2021; compare Foster and Stine 2008). What may be new is the application: the hypotheses are the heads a structure learner acquires, the allowance is spent at acquisition, routes register late, and the exits of a concrete revision loop are accounted for. A defensible contribution would name the acquisition rule, prove the statement matched to it, and account for each actual exit (independent review). A literature check for that combination has not been done [U], and priority for it is open; it is open task 4.

---

## 9. Correspondence with T15, still to be verified

Nothing below was checked when the paper was written: the code had not been read, because T15 had not been accepted. T15 was accepted on 31 December 2026. The checks are still open and need the project owner's approval.

| # | This paper assumes | Where T15's text says it | To verify in the accepted implementation |
|---:|---|---|---|
| 1 | The factorisation of 1.2 for every pair (candidate, head) the pool can produce | Lemma 1, T15 1.4 | that the items-differ rule and the touched set are computed as the lemma states, including a touched parameter that also occurs outside the differing items |
| 2 | Lmax is the maximum over the closed interval, with 0^0 = 1 | T15 1.5 | the code path for u = 0 or v = 0 |
| 3 | A late entry's document, weight and start are fixed at registration | P4; T15 733–778 | that a refit changes values only and never a weight or a start |
| 4 | In an epoch, every attempted pair is offered by the deployed head's gate | Decision 10; 9.3 | exploration and the planner both draw only from the derived gate |
| 5 | Every draw enters the evidence once, in order, unaltered (P2); after a possibly hidden draw no crossing is evaluated in the unit (P5) | Decision 2; Decision 4 | class A and class B handling; that R1 and forced repair after a class-B fault use trustworthy complete records only |
| 6 | The look order and the conditions of each step are as in 5.6 | 7.5, 7.6, 7.8 | each row of the exit table against the session code |
| 7 | Whether a record is a trial of a withdrawal, and its class, do not depend on the outcome beyond its label | 7.6 | the definition of *missing* and *ambiguous* records in code |
| 8 | At most 12 deployments per unit | 9.3 | only if the equal allowance of 5.5(d) is chosen |
| 9 | The exact pool size and the shares | Decision 5; 6.3 | the number 3,007 and γ as used at run time |
| 10 | A protected head, when published, contradicts no retained record of the whole history (5.6, row 5). T15 can publish a head that contradicts a record, with the status "repair pending" or "refuted-unresolved"; such a head is not protected | 7.5 step 5; 7.8 | the status of the head at every publication of a protected entry |
| 11 | One look is one transaction; which of its internal documents are published; what starts an epoch | 7.5; 7.7 | the chain of stage-T changes inside a look, and what a failed deployment restores and keeps |
| 12 | Which (change, segment) pairs R2 examines; that a forced F1 change is not among them; whether the rebased deletion is nested | 7.2 to 7.5 | the count N of 5.6 |
| 13 | The windows of a withdrawal: when the counts restart and what a restoration does | 7.6 | the number of windows per parameter and unit |

---

## 10. Open tasks

1. **A human reading.** The independent review and the follow-up check are described at the head of this paper; the present text carries what the check still asked for and was not read again. Whether a named human reader must also check Lemmas 1 and 2, Theorem C, Proposition C″ and Propositions D1 to D3 is the owner's decision (O2).
2. **Head-level statement.** Choose among the three options of 5.6 for R2 and the three of 6.6 for W. Owner decisions.
3. **Schedule of allowances.** k(k + 1) or equal split; fixed before data.
4. **Novelty check.** Search the literature on anytime-valid model selection, online multiple testing and theory revision for the combination described in section 8, item 8.
5. **Power on paper.** For one Wedge-like case, compute the expected number of records to cross under the fresh-start rule and under T15's rule, to put a number on 5.5(e). This is arithmetic on a stated model.
6. **Correspondence.** Section 9, with the project owner's approval.
7. **A transaction rule for stage T.** State how one look's chain of changes maps to routes and epochs under the fresh-start rule (5.6, row 6). Paper work.
8. **Accounting for R2 and W.** If the owner wants a statement about the head, choose among the options of 5.6 and 6.6 and fix a cap or an allowance for the pairs and the windows. No change to T15 is proposed here.

---

## 11. References

| Reference | Verification |
|---|---|
| Ville, J. (1939). *Étude critique de la notion de collectif.* Gauthier-Villars, Paris | Standard attribution of the inequality; not searched |
| Shafer, Shen, Vereshchagin, Vovk (2011). Test martingales, Bayes factors and p-values. *Statistical Science* 26(1), 84–101. doi:10.1214/10-STS347 | Bibliographic record found |
| Wasserman, Ramdas, Balakrishnan (2020). Universal inference. *PNAS* 117(29), 16880–16890. doi:10.1073/pnas.1922664117 | Verified for the first draft of the plan |
| Ramdas, Grünwald, Vovk, Shafer (2023). Game-theoretic statistics and safe anytime-valid inference. *Statistical Science* 38(4), 576–601. doi:10.1214/23-STS894 | Verified for the first draft of the plan |
| Tian, Ramdas (2021). Online control of the familywise error rate. *Statistical Methods in Medical Research* 30(4), 976–993. doi:10.1177/0962280220983381 | Bibliographic record found; publisher page not opened |
| Foster, Stine (2008). α-investing. *JRSS B* 70(2), 429–444. doi:10.1111/j.1467-9868.2007.00643.x | Verified for the revised draft of the plan |
| Dawid (1984). Statistical theory: the prequential approach. *JRSS A* 147(2), 278–292 | Verified for the revised draft of the plan; DOI not confirmed |

"Verified" means a public bibliographic record agrees with the citation. It does not mean the work was re-read for this paper.

---

## Appendix. Corrections made during preparation

The paper had three working versions; only this edition, prepared from the third, is published. The corrections are listed because some of them change a statement and not only its wording.

**From version 1 to version 2, after the independent review.**

| # | Where | Version 1 | Version 2 |
|---:|---|---|---|
| 1 | 1.1 | Information fixed before and after an outcome | The order within one record count is stated, and decisions made after an outcome, with their private randomness, are part of the history |
| 2 | 1.2, 1.3 | Touched parameters as those of the differing items | T15's full touched set; a parameter with no trial has factor 1; what the prefix counts are when the candidate contradicts an earlier record |
| 3 | 1.4 | P2 and P5 paraphrased; P5 as a rule for dropping records | P2, P3 and P5 quoted. P5 stops testing. **The paraphrase of P5 was wrong** |
| 4 | 3.1 | "Almost surely M contradicts no record" | The ledger is frozen before the first record M's gate does not offer; why that changes nothing where M's ledger is evaluated |
| 5 | 3.2, 3.3 | Sharpness for ρ ≥ α only; "cannot give a guarantee" | Sharpness for every ρ; leaving also needs selection and deployment; the claim limited to unconditional validity alone |
| 6 | 4.1, 4.2 | An unused label makes a head law-correct; a restriction "can never be adopted" | The joint condition on all parameters; the claim limited to nested candidates on a forward route |
| 7 | 4.3 | B3 without a condition on the head | **B3 was false as stated.** It needs a head that contradicts no record of the evidence. Its reach over the stuck units is limited to candidates whose touched set is saturated |
| 8 | 5.2, 5.3 | Epochs at any deployment that changes the head; nulls "known at registration" | Epochs at successful publications that change the structure; conventions for unregistered and unfunded routes; a null must be determined at registration under the fixed law |
| 9 | 5.4 | One second proof, for forward routes | The limit of C′ stated; Proposition C″ added, a second proof of Theorem C for all valid routes [C] |
| 10 | 5.6 | R2 counted by segment starts; W as probabilities of permanence; "Nothing leaves" after a class-B fault; stage F on the new segment | **Three errors corrected.** R2 is counted by pairs of change and segment; (1 − θ)^n is the probability of a clean prespecified sequence and nothing more; after a class-B fault R1 and forced repair continue. Stage F reads the whole history. The exit event is defined |
| 11 | 5.7 | At most 0.02 for the two crossing events, which version 1 already named, without saying what the bound leaves out | The same bound; added that it is not a bound on leaving a correct head, and that the start ledger is funded once.  |
| 12 | 6.3, 8 | No finite test can make the removal of a rare label improbable | Corrected: for a fixed rate it can; what fails is a bound uniform over all small rates |
| 13 | 6.4 | Certificate and rate for the merge test | Conditions on the tangent point and on rounding; unobserved cases; the rate is a drift under a tight denominator and not a waiting time |
| 14 | 6.5, 6.6 | The protected null of a restriction includes "the head is law-correct" | **Null mismatch corrected.** The null is the test's own. For a withdrawal already deployed it is a statement about the restored reference document |
| 15 | 7 | "Minimal under any menu"; similar returns as a counterexample | Counterexample 3 limited to point laws and a named menu; counterexample 4 replaced by an exact one [C]; conditions added to the two implications |
| 16 | 8, 9, 10 | — | Hidden states: what does and does not need them; four rows added to the correspondence table; open tasks updated |

**From version 2 to version 3, after the follow-up check.**

| # | Where | Version 2 | Version 3 |
|---:|---|---|---|
| 1 | 4.3 | B3 applied to candidates that touch one case only | Counts are over all uses of each touched parameter; further touched parameters do not prevent B3 if all are saturated |
| 2 | 5.4 | Monotone convergence "as in C′"; a sum with different nulls "cannot certify" | The summation step written out; different nulls that are all true are covered; a sum with a false entry tests the intersection |
| 3 | 5.6 | N defined for one head, the event readable for the unit | The event and the count have the same scope; a pair counts once for each fresh segment |
| 4 | 5.8, 8 | Exactness required of the head everywhere | Required of the head by the forward construction; a route with its own null needs that null |
| 5 | 6.4 | With an unobserved case the supremum "is the unconstrained maximum" | **Wrong for δ > ½.** The observed coordinate stays constrained; example. The tangent point is interior |
| 6 | 6.6 | The deployed head "is wrong exactly when the label is real"; the joint decision | Corrected; the null is fixed at registration; what a joint decision controls |
| 7 | 7, 8 | Predictions under a prior "differ"; rare labels without the qualification | "Can differ"; the deletion-only menu named; the qualification restored |
| 8 | 9 | Every published head contradicts no retained record | Checked for protected entries |
