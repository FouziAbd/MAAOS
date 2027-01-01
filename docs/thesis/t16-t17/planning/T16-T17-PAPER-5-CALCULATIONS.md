# Paper 5. Record of the calculations

**Paper 5 of the T16–T17 research plan (`T16-T17-RESEARCH-PLAN.md`) · Work of 28 December 2026 · Public edition of 1 January 2027**

**Status.** This is a research planning document. Its publication does not constitute approval of the scientific proposals, a roadmap amendment, an accepted ADR, an experimental registration or an authorisation of implementation. It records planning arithmetic. Every number is a finite sum or a deterministic search on an abstract model stated in papers 1 to 4. No project code was imported, no project data was read, no backend was run, no random number was drawn, no language model was called. The paper was written before the final run of T15 and uses no final result of T15; the accepted results are in section 1.5 of the plan.

**Verification.** Section 3 says which numbers were computed twice and by whom. An independent review examined the first version of this paper, and a follow-up check read the corrected text; the corrections of both are applied. The final text was not read again. In the name "independent review", the word "independent" means only that the reviewing AI system was separate from the drafting one and made its own calculations. It claims no human, external or complete check. The names of the unpublished working documents (baseline note, independent review, follow-up check) are explained at the head of the plan.

**AI disclosure.** Under the researcher's direction, AI systems contributed to document drafting, mathematical analysis, computational verification and technical review. Separate AI systems were used for drafting and review. These reviews do not constitute human peer review or formal proof verification. Independent human verification of the proofs has not been documented.

**Source of the door model.** The door experiment, its two hypotheses and its example values originate in the Research Guide [G], unpublished research guidance given to this project. The calculations recorded here were made for these papers.

## 1. What this record is for

Papers 1 to 4 and the plan quote numbers tagged [X]. They come from the script listed in section 5, whose complete output is section 4. Numbers tagged [X: R…] come from a second script (sections 7 to 9), written later to check the numerical statements of the independent review and to supply the numbers that were added after it. Both scripts and both outputs are printed here in full, so that every number can be computed again.

This is not a result file of an experiment. It is kept in the spirit of section 6 of the project's research-integrity rules (`.claude/rules/research-integrity.md`) all the same: each script is deterministic, it was run twice, and its two outputs are identical byte for byte.

**What was changed for this edition.** In four lines of the first script and five lines of the second, the wording of a label or a comment was changed, because it named an unpublished document. No calculation was touched. The original scripts were run twice each on 28 December 2026 (Python 3.12.10 on Windows). For this edition the original and the reworded scripts were run on 1 January 2027 (Python 3.12.3 on Linux). The originals gave the recorded output again, and the reworded ones gave the output printed here, which differs from the recorded one in those labels only. The identities below are of the reworded scripts.

## 2. The first script: identity of the run

| Item | Value |
|---|---|
| Script | `prep_calculations.py`, 518 lines, standard library only; printed in section 5 |
| Command | `python -I prep_calculations.py` |
| SHA-256 of the script as printed | `51dce1494401ebf8b085c1ef2b8ada1e4a6f28c48f3414d30dfe05467a6617be` |
| SHA-256 of its output as printed in section 4 | `78913b89b9d77ff07070fc8ad17c863a550daa2ada1e7159e37d2e593758ff9d` |
| Interpreter for these two values | Python 3.12.3 on Linux |

The hashes are of the text between the code marks, with line feeds as line ends and one at the end. The floating-point sums could differ in the last printed digit on another platform or Python version; nothing in the papers depends on a last digit.

## 3. What has been checked independently, and what has not

The independent review reconstructed the calculations from the stated models before reading the script, by its own exact sums, and did not run this script. It reports that every figure reproduces to the precision that matters for its use, subject to the labels and rounding listed in section 6 below. It also confirmed that the script and output, as they were first recorded, had the hashes recorded with them; it does not attest the two runs themselves.

| Output section | Used in | Independent check |
|---|---|---|
| A. Door identities | paper 2, sections 1 and 2 | Exact rational arithmetic at 6,561 parameter points; the algebra is in the paper; the independent review re-derives the identities |
| B1, B2. Fisher test | paper 2, 3.4 | B1: the table of the second review. B2: the rows w = 0.1 to 0.4 at the sizes of the baseline note; that table does not supply the other cells of B2 |
| B3 to B7 | paper 2, 3.3 to 3.5 and 4 | The independent review: all agree. The second script recomputes B3 and the first sizes of B4 with new code |
| C, C2, D | paper 2, 5 and 6 | The independent review: all 60 retained-set probabilities and the variance agree |
| E1, E2, E3, E5 | paper 3 | The independent review: all agree. The second script recomputes E1 with new code |
| E4 | paper 3, 4.2 | The independent review: a fit of its own in other coordinates agrees, and a lower bound shows that the minimum at shares 0.50 and 0.51 is global to within 3 × 10⁻⁹. The second script reproduces the two minima by a third method and recomputes the constants of the bound. No interval arithmetic was used on either side, and the twelve-decimal fits are evaluated approximations, not certified digits. The other rows of E4 are numerical optima |
| F. Paired power | the plan, 3.4 | The baseline note, for the twelve entries it shares with the output. The output has fifteen; the three of the added row at disagreement 0.05 have no independent check |
| G | paper 1 | The independent review: all rows agree |
| H. Weekdays | the plan, 11 | A separate count made in the reviews |

**What this does and does not amount to.** Most numbers of the first script now have a second computation, made separately from the first; the rows above say which comparisons were made. A second script from the same side, as in sections 7 to 9, is a useful check and is not an independent reader's recomputation. The independent review describes its own work as a planning calculation that does not replace the project's integrity requirements or a human reading. Two limits remain. Within the first script, the two summation orders of B1 share one routine for the critical values, so they are not fully independent of each other. And a number that goes into the thesis or a registration is recomputed from committed files under section 6 of the research-integrity rules; a planning recalculation does not discharge that.

## 4. Complete output

```text
== A. Door model: identities checked in exact rational arithmetic ==
 6,561 rational parameter points; violations of the four identities and of 'w>=r implies a<=B': 0
 Research Guide point, worsening: a=153/200 b=153/2000 c=9/20 d=9/100  SPP=1683/2000 PSP=27/50
 Research Guide point, unchanged: a=153/200 b=153/2000 c=9/20 d=9/25  SPP=1683/2000 PSP=81/100

== B1. Exact test of a <= B: the reference table (alpha .01 and .005) ==
 n=100 cells=3720 power.01=0.820155 null.01=0.000536 power.005=0.744452 | second path 0.820155 monotone=True
 n=125 cells=6015 power.01=0.907502 null.01=0.000409 power.005=0.858863 | second path 0.907502 monotone=True
 n=150 cells=8895 power.01=0.955431 null.01=0.000333 power.005=0.926710 | second path 0.955431 monotone=True
 n=200 cells=16360 power.01=0.990914 null.01=0.000197 power.005=0.982638 | second path 0.990914 monotone=True
 agreement with the reference six-decimal figures and between the two paths: PASS

== B2. Power by the size of the worsening (j=.5, p=.9, r=.7, alpha .01) ==
   w    a-B   n=125  n=200  n=320  n=400
  0.1  +0.225  0.9075  0.9909  0.9999  1.0000
  0.2  +0.180  0.7243  0.9266  0.9938  0.9990
  0.3  +0.135  0.4461  0.6994  0.9076  0.9623
  0.4  +0.090  0.1890  0.3349  0.5501  0.6687
  0.5  +0.045  0.0488  0.0792  0.1321  0.1704
  0.6  +0.000  0.0067  0.0073  0.0078  0.0080
  0.7  -0.045  0.0004  0.0002  0.0001  0.0000

== B3. Actual size on the edge of the null a = B (alpha .01) ==
 n=125  0.30: 0.00684  0.54: 0.00666  0.77: 0.00672  0.90: 0.00529  | largest on the grid .01...99: 0.00723 at 0.63
 n=200  0.30: 0.00755  0.54: 0.00714  0.77: 0.00728  0.90: 0.00625  | largest on the grid .01...99: 0.00791 at 0.40
 n=320  0.30: 0.00793  0.54: 0.00777  0.77: 0.00777  0.90: 0.00708  | largest on the grid .01...99: 0.00828 at 0.60

== B4. Smallest n per script with power >= .90 at alpha .01, and the next ten n ==
 w=0.1: first n with power>=.90 is 123 (0.9021); stays >=.90 from n=123; power at that n 0.9021
 w=0.2: first n with power>=.90 is 184 (0.9012); stays >=.90 from n=184; power at that n 0.9012
 w=0.3: first n with power>=.90 is 313 (0.9012); stays >=.90 from n=313; power at that n 0.9012

== B5. Sensitivity to the other parameters at n=200 per script (r=.7, alpha .01) ==
   j     p    blind if r-w <=   w=.1: a-B  power    w=.3: a-B  power
  0.3  0.80      0.467          +0.032  0.042     -0.016  0.003  
  0.3  0.90      0.233          +0.099  0.466     +0.045  0.092  
  0.3  0.95      0.117          +0.138  0.844     +0.081  0.374  
  0.5  0.80      0.200          +0.160  0.807     +0.080  0.223  
  0.5  0.90      0.100          +0.225  0.991     +0.135  0.699  
  0.5  0.95      0.050          +0.261  0.999     +0.166  0.907  
  0.7  0.80      0.086          +0.288  1.000     +0.176  0.865  
  0.7  0.90      0.043          +0.351  1.000     +0.225  0.987  
  0.7  0.95      0.021          +0.385  1.000     +0.252  0.998  

== B6. A three-script exact test without a blind region (thinning construction) ==
 left arm: SPP first-pull opening or PP second-pull opening, by a fair public coin; right arm: PSP opening
 at either pull, kept by a fair public coin.  Null w>=r  <=>  (a+e)/2 <= B/2, with e = c(1-p).
  w=0.1  p1=0.4050 p2=0.2700  n=200: 0.669  n=400: 0.951  n=800: 1.000
  w=0.3  p1=0.4050 p2=0.3150  n=200: 0.290  n=400: 0.602  n=800: 0.916
  w=0.5  p1=0.4050 p2=0.3600  n=200: 0.068  n=400: 0.138  n=800: 0.298
  w=0.6  p1=0.4050 p2=0.3825  n=200: 0.025  n=400: 0.040  n=800: 0.073
  w=0.7  p1=0.4050 p2=0.4050  n=200: 0.008  n=400: 0.008  n=800: 0.009

== B7. Two-script and three-script tests at the same n per arm, less favourable j and p (r=.7, w=.1) ==
  j=0.5 p=0.9  a-B=+0.225  jp(r-w)=0.270 |  n=200: two 0.991 three 0.669  n=400: two 1.000 three 0.951  n=800: two 1.000 three 1.000
  j=0.5 p=0.8  a-B=+0.160  jp(r-w)=0.240 |  n=200: two 0.807 three 0.561  n=400: two 0.987 three 0.895  n=800: two 1.000 three 0.997
  j=0.3 p=0.9  a-B=+0.099  jp(r-w)=0.162 |  n=200: two 0.466 three 0.224  n=400: two 0.824 three 0.474  n=800: two 0.990 three 0.826
  j=0.3 p=0.8  a-B=+0.032  jp(r-w)=0.144 |  n=200: two 0.042 three 0.174  n=400: two 0.080 three 0.381  n=800: two 0.167 three 0.720

== C. Two known points: information per PSP episode and the fixed rule ==
 with the step of opening: KL(worse||unch)=0.28197  KL(unch||worse)=0.33107
 with opening alone:       KL(worse||unch)=0.18778  KL(unch||worse)=0.16043
 n=61 PSP episodes: best cut 41 openings, errors 0.013043 and 0.007362
 n=62 PSP episodes: best cut 42 openings, errors 0.009964 and 0.008962

== C2. Two separate exact assessments on n PSP episodes (count D of second-pull openings) ==
 assessment of 'unchanged' (d >= .36): reject when D <= lo;  of 'worsening' (d <= .09): reject when D >= hi;
 each at level .01.  Retained set = the models not rejected.  Truths: worsening d=.09, unchanged d=.36, between d=.225
 n= 20 lo= 2 hi= 6 | worsening: W 0.733 U 0.007 both 0.260 neither 0.000 | unchanged: W 0.010 U 0.783 both 0.207 neither 0.000 | between: W 0.139 U 0.284 both 0.576 neither 0.000 |
 n= 30 lo= 4 hi= 8 | worsening: W 0.872 U 0.004 both 0.124 neither 0.000 | unchanged: W 0.006 U 0.898 both 0.097 neither 0.000 | between: W 0.163 U 0.358 both 0.479 neither 0.000 |
 n= 40 lo= 7 hi= 9 | worsening: W 0.976 U 0.008 both 0.016 neither 0.000 | unchanged: W 0.009 U 0.978 both 0.014 neither 0.000 | between: W 0.294 U 0.561 both 0.145 neither 0.000 |
 n= 62 lo=13 hi=12 | worsening: W 0.991 U 0.001 both 0.000 neither 0.008 | unchanged: W 0.001 U 0.992 both 0.000 neither 0.007 | between: W 0.232 U 0.543 both 0.000 neither 0.225 |
 n=125 lo=32 hi=20 | worsening: W 0.992 U 0.000 both 0.000 neither 0.008 | unchanged: W 0.000 U 0.991 both 0.000 neither 0.009 | between: W 0.028 U 0.174 both 0.000 neither 0.798 |

== D. Fitted contrast f = a - d - c + bc/a = jp(r-w): delta-method variance per script ==
 f=0.2700  variance x n: SPP 0.11889 + PSP 0.20948 = 0.32837  f^2/variance = 0.2220 per reset pair

== E1. Every script of length 1 to 4: information between the two tabulated models ==
 (nats per episode and per action; the action count is the expected one under each model)
 informative scripts of length 3: ['PSP']
 informative scripts of length <= 4, by nats per action when worsening is true:
  PSSP  KLw=0.4580 acts=2.650 rate=0.1728 | KLu=0.4258 acts=2.650 rate=0.1607
  PSPP  KLw=0.3474 acts=2.560 rate=0.1357 | KLu=0.3835 acts=2.290 rate=0.1675
  PSP   KLw=0.2820 acts=2.100 rate=0.1343 | KLu=0.3311 acts=2.100 rate=0.1577
  PPSP  KLw=0.3169 acts=2.560 rate=0.1238 | KLu=0.4292 acts=2.560 rate=0.1676
  PSPS  KLw=0.2820 acts=2.560 rate=0.1101 | KLu=0.3311 acts=2.290 rate=0.1446
  SPSP  KLw=0.0608 acts=2.470 rate=0.0246 | KLu=0.0574 acts=2.470 rate=0.0232

== E2. The family pull, k shakes, pull ==
  k=1  KLw=0.28197 acts=2.100 rate=0.13427 | KLu=0.33107 acts=2.100 rate=0.15765  scale ln(100)/rate: 34 / 29 actions
  k=2  KLw=0.45799 acts=2.650 rate=0.17283 | KLu=0.42580 acts=2.650 rate=0.16068  scale ln(100)/rate: 27 / 29 actions
  k=3  KLw=0.48968 acts=3.200 rate=0.15302 | KLu=0.39587 acts=3.200 rate=0.12371  scale ln(100)/rate: 30 / 37 actions
  k=4  KLw=0.44614 acts=3.750 rate=0.11897 | KLu=0.33745 acts=3.750 rate=0.08999  scale ln(100)/rate: 39 / 51 actions
  k=5  KLw=0.38324 acts=4.300 rate=0.08913 | KLu=0.28122 acts=4.300 rate=0.06540  scale ln(100)/rate: 52 / 70 actions

== E3. Uniform random choice among the eight scripts of length 3, against PSP and PSSP ==
  random over length 3: rate 0.01501 (worsening true), 0.01763 (unchanged true) nats per action
  PSP : rate 0.13427 and 0.15765; ratio to random 8.9 and 8.9
  PSSP: rate 0.17283 and 0.16068; ratio to random 11.5 and 9.1

== E4. Unknown j, p, r: the smallest divergence from the truth to the tied family (w = r) ==
 truth j=.5 p=.9 r=.7 w=.1.  A design is a split of episodes among scripts.  The value is the
 minimum over tied models of the weighted KL: zero means the tied family can copy the truth.
  SPP only                     min KL 0.000000 at tied (j,p,r)=(0.300,0.900,0.500)
  PSP only                     min KL 0.000000 at tied (j,p,r)=(0.500,0.900,0.100)
  SPP share 0.10, PSP 0.90:   min KL 0.01808 per episode, 0.00855 per action; tied copy (0.473,0.900,0.114)
  SPP share 0.20, PSP 0.80:   min KL 0.03247 per episode, 0.01527 per action; tied copy (0.447,0.900,0.131)
  SPP share 0.30, PSP 0.70:   min KL 0.04312 per episode, 0.02015 per action; tied copy (0.421,0.899,0.151)
  SPP share 0.40, PSP 0.60:   min KL 0.04992 per episode, 0.02318 per action; tied copy (0.396,0.899,0.174)
  SPP share 0.50, PSP 0.50:   min KL 0.05275 per episode, 0.02434 per action; tied copy (0.372,0.899,0.203)
  SPP share 0.60, PSP 0.40:   min KL 0.05142 per episode, 0.02358 per action; tied copy (0.350,0.899,0.237)
  SPP share 0.70, PSP 0.30:   min KL 0.04575 per episode, 0.02085 per action; tied copy (0.329,0.899,0.281)
  SPP share 0.80, PSP 0.20:   min KL 0.03547 per episode, 0.01607 per action; tied copy (0.310,0.899,0.334)
  SPP share 0.90, PSP 0.10:   min KL 0.02032 per episode, 0.00915 per action; tied copy (0.296,0.899,0.400)
  best split of the pair on the grid of twentieths: per episode SPP 0.50 (0.05275); per action SPP 0.50 (0.02434)
  best design over SPP, PSP, PSSP, PPS on the grid of tenths, per action: 0.02434 (per episode 0.05275) at {'SPP': 0.5, 'PSP': 0.5}
  equal shares of the four: 0.03817 per episode, 0.01689 per action

== E5. Decision value: reward 1 for an open door, cost lambda for each shake ==
 menu: every script of length <= 3
  lambda=0.00  best if worsening SSP  (0.8595)  best if unchanged SSP  (0.8595)  best at prior 1/2 SSP   value of knowing 0.0000
  lambda=0.05  best if worsening SPP  (0.7915)  best if unchanged SPP  (0.7915)  best at prior 1/2 SPP   value of knowing 0.0000
  lambda=0.10  best if worsening SPP  (0.7415)  best if unchanged PSP  (0.7550)  best at prior 1/2 SPP   value of knowing 0.0067
  lambda=0.20  best if worsening SPP  (0.6415)  best if unchanged PSP  (0.7000)  best at prior 1/2 SPP   value of knowing 0.0292
  lambda=0.30  best if worsening SPP  (0.5415)  best if unchanged PSP  (0.6450)  best at prior 1/2 SPP   value of knowing 0.0517
  lambda=0.40  best if worsening PPP  (0.4995)  best if unchanged PSP  (0.5900)  best at prior 1/2 PPP   value of knowing 0.0452
  lambda=0.50  best if worsening PPP  (0.4995)  best if unchanged PSP  (0.5350)  best at prior 1/2 PPP   value of knowing 0.0177
 menu: every script of length <= 4
  lambda=0.00  best if worsening SSPP (0.9454)  best if unchanged SSPP (0.9454)  best at prior 1/2 SSPP  value of knowing 0.0000
  lambda=0.05  best if worsening SSPP (0.8454)  best if unchanged SPSP (0.8743)  best at prior 1/2 SSPP  value of knowing 0.0144
  lambda=0.10  best if worsening SPPP (0.7491)  best if unchanged SPSP (0.8125)  best at prior 1/2 SPSP  value of knowing 0.0088
  lambda=0.20  best if worsening SPPP (0.6491)  best if unchanged PSPP (0.7360)  best at prior 1/2 SPPP  value of knowing 0.0434
  lambda=0.30  best if worsening SPPP (0.5492)  best if unchanged PSPP (0.6810)  best at prior 1/2 SPPP  value of knowing 0.0659
  lambda=0.40  best if worsening PPPP (0.4999)  best if unchanged PSPP (0.6260)  best at prior 1/2 PPPP  value of knowing 0.0630
  lambda=0.50  best if worsening PPPP (0.4999)  best if unchanged PSPP (0.5710)  best at prior 1/2 PPPP  value of knowing 0.0355
 two-script menu SPP, PSP: SPP-PSP = .3015-.45 lambda (worsening), .0315-.45 lambda (unchanged);
  value of knowing at prior 1/2 is largest at lambda=.37: 0.0675 per later episode

== F. Paired power for a 5-point net difference, two-sided .05, at least ten discordances ==
  disagreement   300 pairs  600 pairs  1,000 pairs
     0.05        0.935     1.000     1.000
     0.13        0.625     0.917     0.992
     0.19        0.465     0.782     0.948
     0.25        0.367     0.663     0.876
     0.35        0.277     0.518     0.748
  feasible disagreement for success rates .96 and .91: from 0.05 to 0.13

== G. Protection theory: thresholds, removal counts, betting rates ==
  epoch  1 share 1: threshold 601,400 = 13.31 nats, 20 records at certainty against 1/2
  epoch  1 share 1/2: threshold 1,202,800 = 14.00 nats, 21 records at certainty against 1/2
  epoch  2 share 1: threshold 1,804,200 = 14.41 nats, 21 records at certainty against 1/2
  epoch  2 share 1/2: threshold 3,608,400 = 15.10 nats, 22 records at certainty against 1/2
  epoch  3 share 1: threshold 3,608,400 = 15.10 nats, 22 records at certainty against 1/2
  epoch  3 share 1/2: threshold 7,216,800 = 15.79 nats, 23 records at certainty against 1/2
  epoch  5 share 1: threshold 9,021,000 = 16.02 nats, 24 records at certainty against 1/2
  epoch  5 share 1/2: threshold 18,042,000 = 16.71 nats, 25 records at certainty against 1/2
  epoch 12 share 1: threshold 46,909,200 = 17.66 nats, 26 records at certainty against 1/2
  epoch 12 share 1/2: threshold 93,818,400 = 18.36 nats, 27 records at certainty against 1/2
  removal test, first passing count of clean trials  n = ceil(ln T / -ln(1-eps)):
   eps=0.02  T=20: 149  T=100: 228  T=400: 297  T=1200: 351  T=2400: 386
   eps=0.05  T=20: 59  T=100: 90  T=400: 117  T=1200: 139  T=2400: 152
   eps=0.10  T=20: 29  T=100: 44  T=400: 57  T=1200: 68  T=2400: 74
   eps=0.20  T=20: 14  T=100: 21  T=400: 27  T=1200: 32  T=2400: 35
  probability that a label of true rate theta survives n clean trials, (1-theta)^n, eps=.05:
   T=20 n=59: theta=0.001: 0.9427  theta=0.005: 0.7440  theta=0.010: 0.5527  theta=0.020: 0.3036  theta=0.050: 0.0485
   T=400 n=117: theta=0.001: 0.8895  theta=0.005: 0.5563  theta=0.010: 0.3085  theta=0.020: 0.0941  theta=0.050: 0.0025
  merge test, nats per observation at rates 1/2 and gap delta, -0.5 ln(1-delta^2):
   delta=0.05: 0.001252 nats; ln(1200)/rate = 5665 observations
   delta=0.10: 0.005025 nats; ln(1200)/rate = 1411 observations
   delta=0.20: 0.020411 nats; ln(1200)/rate = 347 observations
   delta=0.30: 0.047155 nats; ln(1200)/rate = 150 observations
  equal allowance over at most 12 epochs, pool 3,007, alpha .01: threshold 3,608,400 = 15.10 nats, 22 records
  tolerant removal bet at eps=.05 tuned to a rate p: growth KL(Bern(p)||Bern(eps)) per trial, ln(T)/growth:
   p=0.000: growth 0.05129; multiplier on a retained trial 1.05263, on an excluded-label trial 0.000; T=20: 58 trials, T=400: 117
   p=0.005: growth 0.03454; multiplier on a retained trial 1.04737, on an excluded-label trial 0.100; T=20: 87 trials, T=400: 173
   p=0.010: growth 0.02474; multiplier on a retained trial 1.04211, on an excluded-label trial 0.200; T=20: 121 trials, T=400: 242
   p=0.020: growth 0.01214; multiplier on a retained trial 1.03158, on an excluded-label trial 0.400; T=20: 247 trials, T=400: 493
  example of the proofs (section 3.3): head = one Bernoulli, candidate = split by a public alternating flag,
  uniform priors; event A_m = first 2m records are 1 under flag 0 and 0 under flag 1 (probability 4^-m at rate 1/2)
   m=5: P(A_m)=9.766e-04  statistic on A_m = 28.44 (closed form 4^m/(m+1)^2 = 28.44); after one more record 1 under flag 0: 46.59
   m=6: P(A_m)=2.441e-04  statistic on A_m = 83.59 (closed form 4^m/(m+1)^2 = 83.59); after one more record 1 under flag 0: 140.76
   m=7: P(A_m)=6.104e-05  statistic on A_m = 256.00 (closed form 4^m/(m+1)^2 = 256.00); after one more record 1 under flag 0: 440.18

== H. Weekdays in January 2027 ==
  from 2027-01-11 (Monday): by 17 Jan 5, by 23 Jan 10, by 31 Jan 15
  from 2027-01-12 (Tuesday): by 17 Jan 4, by 23 Jan 9, by 31 Jan 14
  from 2027-01-18 (Monday): by 17 Jan 0, by 23 Jan 5, by 31 Jan 10
```

## 5. Complete script

```python
"""Exact planning arithmetic for the T16-T17 paper preparation.

Finite sums and deterministic searches on stated abstract models only.
No simulation, no random number, no project code, no project data.
Standard library only.  Run with:  python -I prep_calculations.py
"""
import sys
from datetime import date, timedelta
from fractions import Fraction as Fr
from math import comb, exp, lgamma, log, ceil, inf

sys.stdout.reconfigure(encoding="utf-8")
P = print


# ----------------------------------------------------------------- helpers
def logpmf(n, k, p):
    if p <= 0.0:
        return 0.0 if k == 0 else -inf
    if p >= 1.0:
        return 0.0 if k == n else -inf
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * log(p) + (n - k) * log(1 - p)


def pmf_list(n, p):
    return [exp(logpmf(n, k, p)) for k in range(n + 1)]


def kl(pd, qd):
    """KL(P || Q) in nats for two dicts on the same keys."""
    s = 0.0
    for k, pv in pd.items():
        if pv <= 0.0:
            continue
        qv = qd[k]
        if qv <= 0.0:
            return inf
        s += pv * log(pv / qv)
    return s


# ------------------------------------------------- A. the door model, exact
def door(j, p, r, w):
    a = p * (1 - j + j * r)
    b = a * (1 - p)
    c = p * (1 - j)
    d = c * (1 - p) + j * p * w
    return a, b, c, d


P("== A. Door model: identities checked in exact rational arithmetic ==")
bad = 0
grid = [Fr(k, 10) for k in range(1, 10)]
for j in grid:
    for p in grid:
        for r in grid:
            for w in grid:
                a, b, c, d = door(j, p, r, w)
                B = c + d
                if a - B != j * p * (r - w) - c * (1 - p):
                    bad += 1
                if a - d - c * p != j * p * (r - w):
                    bad += 1
                # identification
                if not (1 - b / a == p and 1 - c / p == j and (a - c) / (p - c) == r
                        and (d - c * (1 - p)) / (p - c) == w):
                    bad += 1
                if (w >= r) and not (a <= B):
                    bad += 1
P(" 6,561 rational parameter points; violations of the four identities and of 'w>=r implies a<=B':", bad)
a, b, c, d = door(Fr(1, 2), Fr(9, 10), Fr(7, 10), Fr(1, 10))
P(" Research Guide point, worsening: a=%s b=%s c=%s d=%s  SPP=%s PSP=%s" % (a, b, c, d, a + b, c + d))
a, b, c, d = door(Fr(1, 2), Fr(9, 10), Fr(7, 10), Fr(7, 10))
P(" Research Guide point, unchanged: a=%s b=%s c=%s d=%s  SPP=%s PSP=%s" % (a, b, c, d, a + b, c + d))


# ------------------------------------- B. one-sided Fisher exact test, exact
_CRIT = {}


def crit(n, anum=1, aden=100):
    """crit[m] = smallest x with P(X >= x | X + Y = m) <= alpha at odds ratio 1; None if none."""
    key = (n, anum, aden)
    if key in _CRIT:
        return _CRIT[key]
    C = [comb(n, i) for i in range(n + 1)]
    out = [None] * (2 * n + 1)
    for m in range(2 * n + 1):
        tot = comb(2 * n, m)
        run = 0
        x = None
        for i in range(min(n, m), max(0, m - n) - 1, -1):
            run += C[i] * C[m - i]
            if run * aden <= anum * tot:
                x = i
            else:
                break
        out[m] = x
    _CRIT[key] = out
    return out


def cells(n, cr):
    return sum(min(n, m) - x + 1 for m, x in enumerate(cr) if x is not None)


def power(n, cr, p1, p2):
    px, py = pmf_list(n, p1), pmf_list(n, p2)
    tot = 0.0
    for m, x in enumerate(cr):
        if x is None:
            continue
        for i in range(x, min(n, m) + 1):
            tot += px[i] * py[m - i]
    return tot


def power_by_rows(n, cr, p1, p2):
    """Independent path: for each x the largest rejected y, then a binomial cdf."""
    px, py = pmf_list(n, p1), pmf_list(n, p2)
    cdf = [0.0] * (n + 1)
    run = 0.0
    for k in range(n + 1):
        run += py[k]
        cdf[k] = run
    tot = 0.0
    mono = True
    for x in range(n + 1):
        ymax = -1
        seen_gap = False
        for y in range(n + 1):
            cx = cr[x + y]
            rej = cx is not None and x >= cx
            if rej:
                if seen_gap:
                    mono = False
                ymax = y
            else:
                seen_gap = True
        if ymax >= 0:
            tot += px[x] * cdf[ymax]
    return tot, mono


P("\n== B1. Exact test of a <= B: the reference table (alpha .01 and .005) ==")
ok = True
ref = {100: (0.820155, 0.000536, 0.744452), 125: (0.907502, 0.000409, 0.858863),
       150: (0.955431, 0.000333, 0.926710), 200: (0.990914, 0.000197, 0.982638)}
for n in (100, 125, 150, 200):
    c01, c005 = crit(n, 1, 100), crit(n, 1, 200)
    v = (power(n, c01, 0.765, 0.54), power(n, c01, 0.765, 0.81), power(n, c005, 0.765, 0.54))
    alt, mono = power_by_rows(n, c01, 0.765, 0.54)
    ok = ok and all(abs(x - y) < 5e-7 for x, y in zip(v, ref[n])) and abs(alt - v[0]) < 1e-10 and mono
    P(" n=%d cells=%d power.01=%.6f null.01=%.6f power.005=%.6f | second path %.6f monotone=%s"
      % (n, cells(n, c01), v[0], v[1], v[2], alt, mono))
P(" agreement with the reference six-decimal figures and between the two paths:", "PASS" if ok else "FAIL")

P("\n== B2. Power by the size of the worsening (j=.5, p=.9, r=.7, alpha .01) ==")
NS = (125, 200, 320, 400)
P("   w    a-B   " + "  ".join("n=%d" % n for n in NS))
for w in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    a, b, c, d = door(0.5, 0.9, 0.7, w)
    P("  %.1f  %+.3f  " % (w, a - (c + d)) + "  ".join("%.4f" % power(n, crit(n), a, c + d) for n in NS))

P("\n== B3. Actual size on the edge of the null a = B (alpha .01) ==")
for n in (125, 200, 320):
    cr = crit(n)
    row = ["%.2f: %.5f" % (q, power(n, cr, q, q)) for q in (0.30, 0.54, 0.765, 0.90)]
    worst = max((power(n, cr, q / 100, q / 100), q / 100) for q in range(1, 100))
    P(" n=%d  " % n + "  ".join(row) + "  | largest on the grid .01...99: %.5f at %.2f" % worst)

P("\n== B4. Smallest n per script with power >= .90 at alpha .01, and the next ten n ==")
for w, lo, hi in ((0.1, 105, 140), (0.2, 165, 215), (0.3, 285, 345)):
    a, b, c, d = door(0.5, 0.9, 0.7, w)
    pw = {n: power(n, crit(n), a, c + d) for n in range(lo, hi + 1)}
    first = min(n for n in pw if pw[n] >= 0.90)
    stable = min(n for n in pw if all(pw[k] >= 0.90 for k in range(n, min(n + 11, hi + 1))))
    P(" w=%.1f: first n with power>=.90 is %d (%.4f); stays >=.90 from n=%d; power at that n %.4f"
      % (w, first, pw[first], stable, pw[stable]))

P("\n== B5. Sensitivity to the other parameters at n=200 per script (r=.7, alpha .01) ==")
P("   j     p    blind if r-w <=   w=.1: a-B  power    w=.3: a-B  power")
for j in (0.3, 0.5, 0.7):
    for p in (0.8, 0.9, 0.95):
        row = "  %.1f  %.2f      %.3f       " % (j, p, (1 - j) * (1 - p) / j)
        for w in (0.1, 0.3):
            a, b, c, d = door(j, p, 0.7, w)
            row += "   %+.3f  %.3f  " % (a - (c + d), power(200, crit(200), a, c + d))
        P(row)

P("\n== B6. A three-script exact test without a blind region (thinning construction) ==")
P(" left arm: SPP first-pull opening or PP second-pull opening, by a fair public coin; right arm: PSP opening")
P(" at either pull, kept by a fair public coin.  Null w>=r  <=>  (a+e)/2 <= B/2, with e = c(1-p).")
for w in (0.1, 0.3, 0.5, 0.6, 0.7):
    a, b, c, d = door(0.5, 0.9, 0.7, w)
    e = c * (1 - 0.9)
    p1, p2 = (a + e) / 2, (c + d) / 2
    P("  w=%.1f  p1=%.4f p2=%.4f  " % (w, p1, p2) + "  ".join(
        "n=%d: %.3f" % (n, power(n, crit(n), p1, p2)) for n in (200, 400, 800)))


P("\n== B7. Two-script and three-script tests at the same n per arm, less favourable j and p (r=.7, w=.1) ==")
for j, p in ((0.5, 0.9), (0.5, 0.8), (0.3, 0.9), (0.3, 0.8)):
    a, b, c, d = door(j, p, 0.7, 0.1)
    e = c * (1 - p)
    row = "  j=%.1f p=%.1f  a-B=%+.3f  jp(r-w)=%.3f |" % (j, p, a - (c + d), j * p * 0.6)
    for n in (200, 400, 800):
        row += "  n=%d: two %.3f three %.3f" % (n, power(n, crit(n), a, c + d), power(n, crit(n), (a + e) / 2, (c + d) / 2))
    P(row)


# ------------------------------- C. two known points; D. the fitted contrast
P("\n== C. Two known points: information per PSP episode and the fixed rule ==")
aw = door(0.5, 0.9, 0.7, 0.1)
au = door(0.5, 0.9, 0.7, 0.7)
Pw = {1: aw[2], 2: aw[3], 0: 1 - aw[2] - aw[3]}
Pu = {1: au[2], 2: au[3], 0: 1 - au[2] - au[3]}
P(" with the step of opening: KL(worse||unch)=%.5f  KL(unch||worse)=%.5f" % (kl(Pw, Pu), kl(Pu, Pw)))
bw = {1: 0.54, 0: 0.46}
bu = {1: 0.81, 0: 0.19}
P(" with opening alone:       KL(worse||unch)=%.5f  KL(unch||worse)=%.5f" % (kl(bw, bu), kl(bu, bw)))
for n in (61, 62):
    best = None
    for cut in range(n + 1):
        e1 = sum(exp(logpmf(n, k, 0.54)) for k in range(cut + 1, n + 1))   # says unchanged when worse
        e2 = sum(exp(logpmf(n, k, 0.81)) for k in range(0, cut + 1))       # says worse when unchanged
        if best is None or max(e1, e2) < max(best[1], best[2]):
            best = (cut, e1, e2)
    P(" n=%d PSP episodes: best cut %d openings, errors %.6f and %.6f" % ((n,) + best))

P("\n== C2. Two separate exact assessments on n PSP episodes (count D of second-pull openings) ==")
P(" assessment of 'unchanged' (d >= .36): reject when D <= lo;  of 'worsening' (d <= .09): reject when D >= hi;")
P(" each at level .01.  Retained set = the models not rejected.  Truths: worsening d=.09, unchanged d=.36, between d=.225")
for n in (20, 30, 40, 62, 125):
    pu, pw_ = pmf_list(n, 0.36), pmf_list(n, 0.09)
    lo, run = -1, 0.0
    for k in range(n + 1):
        run += pu[k]
        if run <= 0.01:
            lo = k
        else:
            break
    hi, run = n + 1, 0.0
    for k in range(n, -1, -1):
        run += pw_[k]
        if run <= 0.01:
            hi = k
        else:
            break
    line = " n=%3d lo=%2d hi=%2d |" % (n, lo, hi)
    for name, dtrue in (("worsening", 0.09), ("unchanged", 0.36), ("between", 0.225)):
        pm = pmf_list(n, dtrue)
        onlyw = sum(pm[k] for k in range(n + 1) if k <= lo and k < hi)
        onlyu = sum(pm[k] for k in range(n + 1) if k >= hi and k > lo)
        both = sum(pm[k] for k in range(n + 1) if lo < k < hi)
        neither = sum(pm[k] for k in range(n + 1) if hi <= k <= lo)
        line += " %s: W %.3f U %.3f both %.3f neither %.3f |" % (name, onlyw, onlyu, both, neither)
    P(line)

P("\n== D. Fitted contrast f = a - d - c + bc/a = jp(r-w): delta-method variance per script ==")
a, b, c, d = aw
gs = (1 - b * c / a**2, c / a)                       # d f / d a, d f / d b   (SPP cells)
gp = (-1 + b / a, -1.0)                               # d f / d c, d f / d d   (PSP cells)
def quad(g, pr):
    return sum(g[i] * g[i] * pr[i] * (1 - pr[i]) for i in range(2)) - 2 * g[0] * g[1] * pr[0] * pr[1]
vs, vp = quad(gs, (a, b)), quad(gp, (c, d))
P(" f=%.4f  variance x n: SPP %.5f + PSP %.5f = %.5f  f^2/variance = %.4f per reset pair"
  % (a - d - c + b * c / a, vs, vp, vs + vp, 0.27**2 / (vs + vp)))


# --------------------------------------------- E. test selection on paper
def script_dist(script, j, p, r, w):
    """Three hidden states: free, jam, wedged (a jam after a failed pull).  Returns the law of
    the public outcome (index of the action at which the door opens, 0 = never) and the
    expected numbers of actions, shakes and pulls when the episode stops at the opening."""
    F, J, W = 1 - j, j, 0.0
    out, alive = {}, 1.0
    n_act = n_sh = n_pu = 0.0
    for t, act in enumerate(script, 1):
        n_act += alive
        if act == "S":
            n_sh += alive
            F, J, W = F + r * J + w * W, (1 - r) * J, (1 - w) * W
        else:
            n_pu += alive
            out[t] = p * F
            alive -= p * F
            F, J, W = (1 - p) * F, 0.0, J + W
    out[0] = alive
    return out, n_act, n_sh, n_pu


def scripts(L):
    if L == 0:
        return [""]
    return [s + x for s in scripts(L - 1) for x in "SP"]


TRUE_W = (0.5, 0.9, 0.7, 0.1)
TRUE_U = (0.5, 0.9, 0.7, 0.7)

P("\n== E1. Every script of length 1 to 4: information between the two tabulated models ==")
P(" (nats per episode and per action; the action count is the expected one under each model)")
rows = []
for L in (1, 2, 3, 4):
    for s in scripts(L):
        dw, cw, _, _ = script_dist(s, *TRUE_W)
        du, cu, _, _ = script_dist(s, *TRUE_U)
        k1, k2 = kl(dw, du), kl(du, dw)
        rows.append((s, k1, cw, k1 / cw, k2, cu, k2 / cu))
inf3 = [r_[0] for r_ in rows if len(r_[0]) == 3 and r_[1] > 1e-12]
P(" informative scripts of length 3:", inf3)
P(" informative scripts of length <= 4, by nats per action when worsening is true:")
for r_ in sorted([x for x in rows if x[1] > 1e-12], key=lambda x: -x[3]):
    P("  %-5s KLw=%.4f acts=%.3f rate=%.4f | KLu=%.4f acts=%.3f rate=%.4f" % r_)

P("\n== E2. The family pull, k shakes, pull ==")
for k in (1, 2, 3, 4, 5):
    s = "P" + "S" * k + "P"
    dw, cw, _, _ = script_dist(s, *TRUE_W)
    du, cu, _, _ = script_dist(s, *TRUE_U)
    k1, k2 = kl(dw, du), kl(du, dw)
    P("  k=%d  KLw=%.5f acts=%.3f rate=%.5f | KLu=%.5f acts=%.3f rate=%.5f  scale ln(100)/rate: %.0f / %.0f actions"
      % (k, k1, cw, k1 / cw, k2, cu, k2 / cu, log(100) / (k1 / cw), log(100) / (k2 / cu)))

P("\n== E3. Uniform random choice among the eight scripts of length 3, against PSP and PSSP ==")
tot_k1 = tot_c1 = tot_k2 = tot_c2 = 0.0
for s in scripts(3):
    dw, cw, _, _ = script_dist(s, *TRUE_W)
    du, cu, _, _ = script_dist(s, *TRUE_U)
    tot_k1 += kl(dw, du); tot_c1 += cw; tot_k2 += kl(du, dw); tot_c2 += cu
P("  random over length 3: rate %.5f (worsening true), %.5f (unchanged true) nats per action"
  % (tot_k1 / tot_c1, tot_k2 / tot_c2))
for s in ("PSP", "PSSP"):
    dw, cw, _, _ = script_dist(s, *TRUE_W)
    du, cu, _, _ = script_dist(s, *TRUE_U)
    P("  %-4s: rate %.5f and %.5f; ratio to random %.1f and %.1f"
      % (s, kl(dw, du) / cw, kl(du, dw) / cu, (kl(dw, du) / cw) / (tot_k1 / tot_c1), (kl(du, dw) / cu) / (tot_k2 / tot_c2)))

P("\n== E4. Unknown j, p, r: the smallest divergence from the truth to the tied family (w = r) ==")
P(" truth j=.5 p=.9 r=.7 w=.1.  A design is a split of episodes among scripts.  The value is the")
P(" minimum over tied models of the weighted KL: zero means the tied family can copy the truth.")
G = [0.02 + 0.04 * i for i in range(25)]
MENU = ("SPP", "PSP", "PSSP", "PPS")
TRUTH = {s: script_dist(s, *TRUE_W) for s in MENU}
GRID = []
for j in G:
    for p in G:
        for r in G:
            GRID.append(((j, p, r), {s: kl(TRUTH[s][0], script_dist(s, j, p, r, r)[0]) for s in MENU}))


def weighted(theta, design):
    j, p, r = theta
    return sum(wt * kl(TRUTH[s][0], script_dist(s, j, p, r, r)[0]) for s, wt in design.items() if wt > 0)


def min_tied(design):
    cand = sorted(GRID, key=lambda g: sum(wt * g[1][s] for s, wt in design.items()))[:4]
    best = (inf, None)
    for th, _ in cand:
        x = list(th)
        fx = weighted(x, design)
        step = 0.04
        while step > 1e-9:
            moved = False
            for i in range(3):
                for sgn in (1, -1):
                    y = list(x)
                    y[i] = min(1 - 1e-9, max(1e-9, y[i] + sgn * step))
                    fy = weighted(y, design)
                    if fy < fx - 1e-15:
                        x, fx, moved = y, fy, True
            if not moved:
                step /= 2
        if fx < best[0]:
            best = (fx, tuple(x))
    return best


def cost(design):
    return sum(wt * TRUTH[s][1] for s, wt in design.items())


for name, des in (("SPP only", {"SPP": 1.0}), ("PSP only", {"PSP": 1.0})):
    v, th = min_tied(des)
    P("  %-28s min KL %.6f at tied (j,p,r)=(%.3f,%.3f,%.3f)" % ((name, v) + th))
best_ep = best_ac = (-1, None)
for k in range(1, 20):
    pi = k / 20
    des = {"SPP": pi, "PSP": 1 - pi}
    v, th = min_tied(des)
    if v > best_ep[0]:
        best_ep = (v, pi)
    if v / cost(des) > best_ac[0]:
        best_ac = (v / cost(des), pi)
    if k % 2 == 0:
        P("  SPP share %.2f, PSP %.2f:   min KL %.5f per episode, %.5f per action; tied copy (%.3f,%.3f,%.3f)"
          % ((pi, 1 - pi, v, v / cost(des)) + th))
P("  best split of the pair on the grid of twentieths: per episode SPP %.2f (%.5f); per action SPP %.2f (%.5f)"
  % (best_ep[1], best_ep[0], best_ac[1], best_ac[0]))
best3 = (-1, None)
for i in range(0, 11):
    for k in range(0, 11 - i):
        for q in range(0, 11 - i - k):
            des = {"SPP": i / 10, "PSP": k / 10, "PSSP": q / 10, "PPS": (10 - i - k - q) / 10}
            v, _ = min_tied(des)
            val = v / cost(des)
            if val > best3[0]:
                best3 = (val, des, v)
P("  best design over SPP, PSP, PSSP, PPS on the grid of tenths, per action: %.5f (per episode %.5f) at %s"
  % (best3[0], best3[2], {s: w_ for s, w_ in best3[1].items() if w_ > 0}))
uni = {s: 0.25 for s in MENU}
v, _ = min_tied(uni)
P("  equal shares of the four: %.5f per episode, %.5f per action" % (v, v / cost(uni)))

P("\n== E5. Decision value: reward 1 for an open door, cost lambda for each shake ==")
for L in (3, 4):
    menu = [s for l in range(1, L + 1) for s in scripts(l)]
    P(" menu: every script of length <= %d" % L)
    for lam in (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        val = {}
        for hyp, th in (("w", TRUE_W), ("u", TRUE_U)):
            for s in menu:
                dist, _, nsh, _ = script_dist(s, *th)
                val[(hyp, s)] = (1 - dist[0]) - lam * nsh
        bw_ = max(menu, key=lambda s: (val[("w", s)], -len(s)))
        bu_ = max(menu, key=lambda s: (val[("u", s)], -len(s)))
        bm = max(menu, key=lambda s: (0.5 * val[("w", s)] + 0.5 * val[("u", s)], -len(s)))
        evpi = 0.5 * (val[("w", bw_)] - val[("w", bm)]) + 0.5 * (val[("u", bu_)] - val[("u", bm)])
        P("  lambda=%.2f  best if worsening %-4s (%.4f)  best if unchanged %-4s (%.4f)  best at prior 1/2 %-4s  value of knowing %.4f"
          % (lam, bw_, val[("w", bw_)], bu_, val[("u", bu_)], bm, evpi))
P(" two-script menu SPP, PSP: SPP-PSP = .3015-.45 lambda (worsening), .0315-.45 lambda (unchanged);")
P("  value of knowing at prior 1/2 is largest at lambda=.37: %.4f per later episode" % (0.5 * (0.45 * 0.37 - 0.0315)))


# ------------------------------------------- F. the stopping comparison
def paired_power(n, g, d, alpha=0.05, min_disc=10):
    q = (1 + g / d) / 2
    pm = pmf_list(n, d)
    tot = 0.0
    for m in range(min_disc, n + 1):
        if pm[m] < 1e-15:
            continue
        null = pmf_list(m, 0.5)
        alt = pmf_list(m, q)
        low = [0.0] * (m + 2)
        for k in range(m + 1):
            low[k + 1] = low[k] + null[k]
        rej = 0.0
        for k in range(m + 1):
            pv = min(1.0, 2 * min(low[k + 1], 1.0 - low[k]))
            if pv <= alpha:
                rej += alt[k]
        tot += pm[m] * rej
    return tot


P("\n== F. Paired power for a 5-point net difference, two-sided .05, at least ten discordances ==")
P("  disagreement   300 pairs  600 pairs  1,000 pairs")
for d in (0.05, 0.13, 0.19, 0.25, 0.35):
    P("     %.2f        " % d + "     ".join("%.3f" % paired_power(n, 0.05, d) for n in (300, 600, 1000)))
P("  feasible disagreement for success rates .96 and .91: from %.2f to %.2f" % (0.96 - 0.91, (1 - 0.96) + (1 - 0.91)))


# ------------------------------------------ G. thresholds and removal counts
P("\n== G. Protection theory: thresholds, removal counts, betting rates ==")
pool, alpha = 3007, Fr(1, 100)
for k in (1, 2, 3, 5, 12):
    for share in (Fr(1), Fr(1, 2)):
        thr = pool * k * (k + 1) / (alpha * share)
        P("  epoch %2d share %s: threshold %s = %.2f nats, %d records at certainty against 1/2"
          % (k, share, f"{int(thr):,}", log(thr), ceil(log(thr) / log(2))))
P("  removal test, first passing count of clean trials  n = ceil(ln T / -ln(1-eps)):")
for eps in (0.02, 0.05, 0.10, 0.20):
    P("   eps=%.2f  " % eps + "  ".join("T=%d: %d" % (T, ceil(log(T) / -log(1 - eps))) for T in (20, 100, 400, 1200, 2400)))
P("  probability that a label of true rate theta survives n clean trials, (1-theta)^n, eps=.05:")
for T in (20, 400):
    n = ceil(log(T) / -log(0.95))
    P("   T=%d n=%d: " % (T, n) + "  ".join("theta=%.3f: %.4f" % (th, (1 - th) ** n) for th in (0.001, 0.005, 0.01, 0.02, 0.05)))
P("  merge test, nats per observation at rates 1/2 and gap delta, -0.5 ln(1-delta^2):")
for dl in (0.05, 0.10, 0.20, 0.30):
    r_ = -0.5 * log(1 - dl * dl)
    P("   delta=%.2f: %.6f nats; ln(1200)/rate = %.0f observations" % (dl, r_, log(1200) / r_))
P("  equal allowance over at most 12 epochs, pool 3,007, alpha .01: threshold %s = %.2f nats, %d records"
  % (f"{3007 * 12 * 100:,}", log(3007 * 12 * 100), ceil(log(3007 * 12 * 100) / log(2))))
P("  tolerant removal bet at eps=.05 tuned to a rate p: growth KL(Bern(p)||Bern(eps)) per trial, ln(T)/growth:")
for p_ in (0.0, 0.005, 0.01, 0.02):
    g_ = (1 - p_) * log((1 - p_) / 0.95) + (p_ * log(p_ / 0.05) if p_ > 0 else 0.0)
    P("   p=%.3f: growth %.5f; multiplier on a retained trial %.5f, on an excluded-label trial %.3f; T=20: %.0f trials, T=400: %.0f"
      % (p_, g_, (1 - p_) / 0.95, p_ / 0.05, log(20) / g_, log(400) / g_))
P("  example of the proofs (section 3.3): head = one Bernoulli, candidate = split by a public alternating flag,")
P("  uniform priors; event A_m = first 2m records are 1 under flag 0 and 0 under flag 1 (probability 4^-m at rate 1/2)")
def beta_fn(x, y):
    return exp(lgamma(x) + lgamma(y) - lgamma(x + y))
def lam_split(u0, v0, u1, v1):
    u, v = u0 + u1, v0 + v1
    n = u + v
    lmax = (u / n) ** u * (v / n) ** v
    return beta_fn(1 + u0, 1 + v0) * beta_fn(1 + u1, 1 + v1) / lmax
for m in (5, 6, 7):
    P("   m=%d: P(A_m)=%.3e  statistic on A_m = %.2f (closed form 4^m/(m+1)^2 = %.2f); after one more record 1 under flag 0: %.2f"
      % (m, 4.0 ** -m, lam_split(m, 0, 0, m), 4.0 ** m / (m + 1) ** 2, lam_split(m + 1, 0, 0, m)))


# ------------------------------------------------------- H. calendar
P("\n== H. Weekdays in January 2027 ==")
def weekdays(first, last):
    n, dday = 0, first
    while dday <= last:
        if dday.weekday() < 5:
            n += 1
        dday += timedelta(days=1)
    return n
for start in (date(2027, 1, 11), date(2027, 1, 12), date(2027, 1, 18)):
    P("  from %s (%s): by 17 Jan %d, by 23 Jan %d, by 31 Jan %d"
      % (start.isoformat(), start.strftime("%A"), weekdays(start, date(2027, 1, 17)),
         weekdays(start, date(2027, 1, 23)), weekdays(start, date(2027, 1, 31))))
```

## 6. Errata to the output of section 4

The output of section 4 is a record and is not altered. These notes correct how it reads.

| Where | What it prints | What is meant |
|---|---|---|
| B3, third column | `0.77` | The rate is 0.765, printed with two decimals. At 0.77 the sizes would be 0.00669, 0.00727 and 0.00778 (section 8, R1b) |
| B3, last column | "largest on the grid" with one rate | A maximum over the grid 0.01 to 0.99, not over all rates. It is attained at two rates by symmetry: 0.37 and 0.63 for n = 125, 0.40 and 0.60 for n = 200 and 320. To nine decimals: 0.007229263, 0.007910909, 0.008283878. The second is slightly above the rounded 0.00791 |
| B4 | "stays >=.90 from n=…" | A check of the ten following values of n only. Section 8, R1, searches from n = 1 |
| C | cutoffs 41 and 42 | The largest count at which "worsening" is named. Section 8, R2b, prints the smallest count at which "unchanged" is named, one higher. The error rates are the same |
| G, tolerant bet | "T=20: 58 trials" for p = 0 | ln 20 divided by the growth, 58.4, rounded. The first trial at which the test can reach 20 is the 59th, as paper 1 states |
| E3 | ratios for PSSP against the length-three menu | PSSP is not on that menu. Section 8, R3, gives the like-for-like figures |

## 7. The second script: identity of the run

| Item | Value |
|---|---|
| Script | `review_checks.py`, 488 lines, standard library only; it shares no code with the first script |
| Command | `python -I review_checks.py` |
| SHA-256 of the script as printed in section 9 | `6913a48d0e91cd202e29acd2d4c82badefc7a4431708a1c89023472bb2c42f2a` |
| SHA-256 of its output as printed in section 8 | `b231b8850a80e96b64317b8e77e869b26ac5a481ad816bb8f0e3f8ff396291ae` |
| Interpreter for these two values | Python 3.12.3 on Linux |

The second script checks selected statements of the independent review. It does not repeat the full tables B5 to B7 or G, nor the review's comparisons with rival designs. What each part checks, and against what:

| Part | Content | Agreement |
|---|---|---|
| R1 | First n with power 0.90, searched from n = 1, for the two-script and the thinned design. Critical values in floating point, confirmed against exact integers at every reported n | The independent review: all sizes and all pairs of powers agree, including 666 for w = 0.4 and 332, 482, 760 |
| R1b | Sizes at a = B, with the column 0.77 | The independent review |
| R1c | Power when failed episodes are coded against rejection | The independent review gives the formula and the zero at q = 9/49. The follow-up check recomputed all ten powers by exact integer sums; they agree |
| R2, R2b | When "neither" is possible; the forced choice at n = 61 to 63 | The independent review |
| R3 | The six informative scripts; uniform choice over 30 and over 8 scripts | The independent review |
| R4 | Two episodes: best fixed pair, the adaptive rule given by the independent review, and the best adaptive rule by exhaustive search | The independent review, for the first two. The exhaustive search finds the same rule, and the follow-up check confirmed that optimum by its own enumeration |
| R5 | The tied-family minimum by a simplex search in (a, c, p); a grid of hundredths; the reference points and constants of the independent review | The independent review: both minima to twelve decimals, e, f, the coefficients and the endpoint values. The grid covers the shares 0.40 to 0.65 in hundredths. The follow-up check confirmed both winners (0.52 per episode, 0.51 per action) by a Newton solution and extended the ranking to all hundredths by concavity |
| R6 | The sign test at full disagreement; two binomial tails | The independent review |

The smallest distance between a conditional tail and the level 0.01 met in R1 is 1.1 × 10⁻⁸, far above the rounding error of the sums, so no critical value depends on a rounding.

## 8. Complete output of the second script

```text
R1. First n with power >= 0.90 at alpha = 0.01, searched from n = 1
  smallest |tail - alpha| at any decision, n = 1..800: 1.093e-08
  two  w=0.1: first n = 123; power 0.898364 -> 0.902089; next ten all >= 0.90: True
  two  w=0.2: first n = 184; power 0.898864 -> 0.901172; next ten all >= 0.90: True
  two  w=0.3: first n = 313; power 0.899828 -> 0.901152; next ten all >= 0.90: True
  two  w=0.4: first n = 666; power 0.899586 -> 0.900123; next ten all >= 0.90: True
  thin w=0.1: first n = 332; power 0.899754 -> 0.901018; next ten all >= 0.90: True
  thin w=0.2: first n = 482; power 0.899245 -> 0.900193; next ten all >= 0.90: True
  thin w=0.3: first n = 760; power 0.899943 -> 0.900296; next ten all >= 0.90: True
  thin w=0.4: largest power for n in 760..800: 0.662412
  exact-integer critical values agree with the float ones at the reported n:
    n = 123 and n - 1: True
    n = 184 and n - 1: True
    n = 313 and n - 1: True
    n = 332 and n - 1: True
    n = 482 and n - 1: True
    n = 666 and n - 1: True
    n = 760 and n - 1: True
  n=123 per script, power at w=0.2: 0.717633

R1b. Size at a = B, including the mislabelled column
  n=125: 0.30/0.54/0.765/0.77/0.90 = 0.00684049 0.00666167 0.00672132 0.00669212 0.00528958; grid max 0.007229263 at [0.37, 0.63]
  n=200: 0.30/0.54/0.765/0.77/0.90 = 0.00755184 0.00713859 0.00728452 0.00726972 0.00624590; grid max 0.007910909 at [0.4, 0.6]
  n=320: 0.30/0.54/0.765/0.77/0.90 = 0.00793153 0.00777500 0.00777296 0.00777511 0.00708123; grid max 0.008283878 at [0.4, 0.6]

R1c. Failures coded against rejection: X ~ Bin(n,(1-q)a), Y ~ Bin(n,(1-q)B+q); n = 200
  gap vanishes at q = D/(1+D) = 0.18367 for D = 0.225
  w=0.1  q=0.00: 0.9909  q=0.01: 0.9816  q=0.02: 0.9653  q=0.05: 0.8442  q=0.10: 0.3841
  w=0.2  q=0.00: 0.9266  q=0.01: 0.8822  q=0.02: 0.8220  q=0.05: 0.5577  q=0.10: 0.1306

R2. Retained set from PSP second-pull openings D: 'both' iff lo < D < hi, 'neither' iff hi <= D <= lo
  n=20: lo=2 hi=6  neither possible: False
  n=54: lo=11 hi=11  neither possible: True
  n=55: lo=11 hi=11  neither possible: True
  n=56: lo=11 hi=12  neither possible: False
  n=57: lo=11 hi=12  neither possible: False
  n=58: lo=12 hi=12  neither possible: True
  n=62: lo=13 hi=12  neither possible: True
  n <= 70 where 'neither' is possible: [54, 55, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70]
  n=62, worsening d=0.09: P(neither) = 0.007542
  n=62, unchanged d=0.36: P(neither) = 0.006596
  n=62, between d=0.225: P(neither) = 0.224597
  n=20, worsening: W only 0.7334, U only 0.0068, both 0.2598
  n=20, unchanged: W only 0.0096, U only 0.7829, both 0.2075
  n=20, between: W only 0.1394, U only 0.2844, both 0.5761

R2b. Forced choice from total PSP openings ~ Bin(n, 0.54) or Bin(n, 0.81)
  n=61: best cutoff 42, errors 0.01304305 / 0.00736166
  n=62: best cutoff 43, errors 0.00996394 / 0.00896186
  n=63: best cutoff 44, errors 0.00756652 / 0.01083074

R3. Scripts of length 1 to 4 (30 scripts); rates in nats per action
  informative scripts: 6
    PSSP  KL W->U 0.457993 cost 2.650 rate 0.172827 | KL U->W 0.425802 cost 2.650 rate 0.160680
    PSPP  KL W->U 0.347363 cost 2.560 rate 0.135689 | KL U->W 0.383497 cost 2.290 rate 0.167466
    PSP   KL W->U 0.281967 cost 2.100 rate 0.134270 | KL U->W 0.331068 cost 2.100 rate 0.157651
    PPSP  KL W->U 0.316887 cost 2.560 rate 0.123784 | KL U->W 0.429156 cost 2.560 rate 0.167639
    PSPS  KL W->U 0.281967 cost 2.560 rate 0.110143 | KL U->W 0.331068 cost 2.290 rate 0.144571
    SPSP  KL W->U 0.060821 cost 2.470 rate 0.024624 | KL U->W 0.057415 cost 2.470 rate 0.023245
  PSSP loses 0.00% of the best rate under W and 4.15% under U
  uniform over all 30: 0.024084 under W, 0.027195 under U; PSSP is 7.2 / 5.9 times that
  uniform over the 8 of length 3: 0.015014 under W, 0.017629 under U; PSSP is 11.5 / 9.1 times that

R4. Two episodes, equal prior on W and U, probability of naming the wrong one
  best fixed pair: PSSP then PSSP, error 0.259430; runner-up PSSP then PSPP, 0.271175
  best adaptive rule: first PSSP, error 0.2545565; gain over the best fixed pair 0.0048735
    after outcome 0 (0 = no opening): PPSP, contribution 0.0428765
    after outcome 1 (0 = no opening): PSSP, contribution 0.1521000
    after outcome 4 (0 = no opening): PSSP, contribution 0.0595800
  PSSP masses W: ['0.4195', '0.4500', '0.1305']
  PSSP masses U: ['0.0955', '0.4500', '0.4545']
  PPSP masses W: ['0.4555', '0.4500', '0.0450', '0.0495']
  PPSP masses U: ['0.1855', '0.4500', '0.0450', '0.3195']
  Rule given by the independent review (PSSP; PPSP after no opening, else PSSP): 0.2545565

R5. Smallest divergence from the truth over the tied family (w = r), SPP share rho, rest PSP
  rho=0.40: per episode 0.049924084, per action 0.023177384, rival (a,c,p) = (0.604693, 0.542651, 0.899161)
  rho=0.45: per episode 0.051842208, per action 0.023992691, rival (a,c,p) = (0.618330, 0.553523, 0.899041)
  rho=0.48: per episode 0.052507841, per action 0.024255285, rival (a,c,p) = (0.626500, 0.559930, 0.898969)
  rho=0.49: per episode 0.052647835, per action 0.024304796, rival (a,c,p) = (0.629221, 0.562045, 0.898945)
  rho=0.50: per episode 0.052746590, per action 0.024335220, rival (a,c,p) = (0.631941, 0.564148, 0.898922)
  rho=0.51: per episode 0.052803922, per action 0.024346507, rival (a,c,p) = (0.634660, 0.566240, 0.898898)
  rho=0.52: per episode 0.052819643, per action 0.024338606, rival (a,c,p) = (0.637378, 0.568320, 0.898874)
  rho=0.53: per episode 0.052793562, per action 0.024311465, rival (a,c,p) = (0.640094, 0.570388, 0.898851)
  rho=0.54: per episode 0.052725482, per action 0.024265029, rival (a,c,p) = (0.642809, 0.572442, 0.898828)
  rho=0.55: per episode 0.052615203, per action 0.024199242, rival (a,c,p) = (0.645523, 0.574484, 0.898805)
  rho=0.56: per episode 0.052462521, per action 0.024114047, rival (a,c,p) = (0.648235, 0.576512, 0.898783)
  rho=0.58: per episode 0.052029110, per action 0.023885190, rival (a,c,p) = (0.653655, 0.580526, 0.898739)
  rho=0.60: per episode 0.051423535, per action 0.023577962, rival (a,c,p) = (0.659069, 0.584479, 0.898696)
  rho=0.65: per episode 0.049144508, per action 0.022463494, rival (a,c,p) = (0.672573, 0.594071, 0.898601)
  largest per episode on this grid at rho = 0.52; largest per action at rho = 0.51
  rate at the per-action maximum exceeds the rate at 0.50 by 0.0464%
  Reference points and constants given by the independent review:
    rho=0.50: F(z0) = 0.052746589713 (review 0.052746589713); minimum found here 0.052746589713; |grad| max 3.05e-10
      e = 0.33828532, f = -0.37893686; coefficients 0.34862, 1.71068, 0.23706; discriminant at h=0, 1: 0.5694, 0.9502
    rho=0.51: F(z0) = 0.052803921803 (review 0.052803921803); minimum found here 0.052803921803; |grad| max 1.39e-10
      e = 0.33963757, f = -0.38067690; coefficients 0.35363, 1.73549, 0.23122; discriminant at h=0, 1: 0.5743, 0.9573

R6. Sign test, 300 pairs, every pair discordant, two-sided level 0.0125
  reject at wins >= 173 or <= 127; power at win probability 0.575: 0.501167
  P(Bin(40, 0.30) >= 6) = 0.991382; P(Bin(40, 0.30) >= 10) = 0.804075
```

## 9. Complete second script

```python
"""Checks of numerical statements in the independent review of 28 December 2026.

Exact finite sums and deterministic searches on stated abstract models only.
No simulation, no random number, no project code, no project data.
Standard library only.  Run with:  python -I review_checks.py
Written afresh: it shares no code with prep_calculations.py.
"""
import sys
from fractions import Fraction as Fr
from math import comb, exp, lgamma, log

sys.stdout.reconfigure(encoding="utf-8")
P = print
ALPHA = 0.01


def logc(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def pmf(n, p):
    if p <= 0.0:
        return [1.0] + [0.0] * n
    if p >= 1.0:
        return [0.0] * n + [1.0]
    lp, lq = log(p), log(1 - p)
    return [exp(logc(n, k) + k * lp + (n - k) * lq) for k in range(n + 1)]


# ------------------------------------------------------------------ R1. the conditional test
def crit_float(n, alpha=ALPHA):
    """xc[m] = smallest x with P(X >= x | X + Y = m) <= alpha, central hypergeometric.
    Summed from the top in a scaled form that cannot underflow.  Returns (xc, closest),
    closest = smallest |tail - alpha| met at a decision, to expose near-ties."""
    xc = [0] * (2 * n + 1)
    closest = 1.0
    for m in range(2 * n + 1):
        top = min(n, m)
        low = max(0, m - n)
        base = logc(n, top) + logc(n, m - top) - logc(2 * n, m)
        eb = exp(base) if base > -700.0 else 0.0
        t = 1.0
        cum = 0.0
        i = top
        prev = 0.0
        while True:
            cum += t
            val = cum * eb
            if val > alpha:
                closest = min(closest, val - alpha, alpha - prev)
                xc[m] = i + 1
                break
            prev = val
            if i == low:          # cannot happen: the full sum is 1
                xc[m] = low
                break
            t *= (i * (n - m + i)) / ((n - i + 1) * (m - i + 1))
            i -= 1
            if t > 1e200:
                t /= 1e200
                cum /= 1e200
                base += log(1e200)
                eb = exp(base) if base > -700.0 else 0.0
    return xc, closest


def crit_exact(n, anum=1, aden=100):
    row = [comb(n, k) for k in range(n + 1)]
    xc = [0] * (2 * n + 1)
    for m in range(2 * n + 1):
        top = min(n, m)
        low = max(0, m - n)
        tot = comb(2 * n, m) * anum
        cum = 0
        i = top
        while i >= low:
            cum += row[i] * row[m - i]
            if cum * aden > tot:
                break
            i -= 1
        xc[m] = i + 1
    return xc


def ymax_of(n, xc):
    """ym[x] = largest y with x >= xc[x + y], or -1."""
    for m in range(2 * n):
        assert 0 <= xc[m + 1] - xc[m] <= 1, "critical values must step by 0 or 1"
    ym = []
    y = -1
    for x in range(n + 1):
        while y + 1 <= n and xc[x + y + 1] <= x:
            y += 1
        ym.append(y)
    return ym


def power(n, ym, p1, p2):
    a = pmf(n, p1)
    b = pmf(n, p2)
    cdf = []
    s = 0.0
    for v in b:
        s += v
        cdf.append(s)
    return sum(a[x] * cdf[ym[x]] for x in range(n + 1) if ym[x] >= 0)


J, PP_, RR = 0.5, 0.9, 0.7
A_ = PP_ * (1 - J + J * RR)                 # 0.765
C_ = PP_ * (1 - J)                          # 0.45
E_ = C_ * (1 - PP_)                         # 0.045


def bigB(w):
    return C_ + C_ * (1 - PP_) + J * PP_ * w


P("R1. First n with power >= 0.90 at alpha = 0.01, searched from n = 1")
two = {0.1: None, 0.2: None, 0.3: None, 0.4: None}
thin = {0.1: None, 0.2: None, 0.3: None}
hist = {}
NMAX = 800
closest_all = 1.0
keep = {}
for n in range(1, NMAX + 1):
    xc, cl = crit_float(n)
    closest_all = min(closest_all, cl)
    ym = ymax_of(n, xc)
    if n in (123, 125, 200, 320):
        keep[n] = ym
    for w in two:
        pw = power(n, ym, A_, bigB(w))
        hist[("two", w, n)] = pw
        if two[w] is None and pw >= 0.90:
            two[w] = n
    for w in thin:
        pw = power(n, ym, (A_ + E_) / 2, bigB(w) / 2)
        hist[("thin", w, n)] = pw
        if thin[w] is None and pw >= 0.90:
            thin[w] = n
P("  smallest |tail - alpha| at any decision, n = 1..%d: %.3e" % (NMAX, closest_all))
for kind, table in (("two", two), ("thin", thin)):
    for w, n in table.items():
        if n is None:
            best = max(hist[(kind, w, k)] for k in range(1, NMAX + 1))
            P("  %-4s w=%.1f: not reached by %d; largest power %.6f" % (kind, w, NMAX, best))
            continue
        after = [hist[(kind, w, k)] for k in range(n, min(n + 11, NMAX + 1))]
        P("  %-4s w=%.1f: first n = %d; power %.6f -> %.6f; next ten all >= 0.90: %s"
          % (kind, w, n, hist[(kind, w, n - 1)], hist[(kind, w, n)], min(after) >= 0.90))
P("  thin w=0.4: largest power for n in 760..800: %.6f"
  % max(power(n, ymax_of(n, crit_float(n)[0]), (A_ + E_) / 2, bigB(0.4) / 2) for n in range(760, 801)))
P("  exact-integer critical values agree with the float ones at the reported n:")
for n in sorted(set(v for v in list(two.values()) + list(thin.values()) if v)):
    same = crit_exact(n) == crit_float(n)[0] and crit_exact(n - 1) == crit_float(n - 1)[0]
    P("    n = %d and n - 1: %s" % (n, same))
P("  n=123 per script, power at w=0.2: %.6f" % power(123, keep[123], A_, bigB(0.2)))

P()
P("R1b. Size at a = B, including the mislabelled column")
for n in (125, 200, 320):
    ym = keep[n]
    row = ["%.8f" % power(n, ym, q, q) for q in (0.30, 0.54, 0.765, 0.77, 0.90)]
    grid = [(power(n, ym, k / 100, k / 100), k / 100) for k in range(1, 100)]
    mx = max(grid)
    arg = [q for v, q in grid if abs(v - mx[0]) < 1e-12]
    P("  n=%d: 0.30/0.54/0.765/0.77/0.90 = %s; grid max %.9f at %s" % (n, " ".join(row), mx[0], arg))

P()
P("R1c. Failures coded against rejection: X ~ Bin(n,(1-q)a), Y ~ Bin(n,(1-q)B+q); n = 200")
P("  gap vanishes at q = D/(1+D) = %.5f for D = 0.225" % (0.225 / 1.225))
for w in (0.1, 0.2):
    row = []
    for q in (0.0, 0.01, 0.02, 0.05, 0.10):
        row.append("q=%.2f: %.4f" % (q, power(200, keep[200], (1 - q) * A_, (1 - q) * bigB(w) + q)))
    P("  w=%.1f  %s" % (w, "  ".join(row)))


# ------------------------------------------------------------------ R2. the two point assessments
def tail_ge(n, p, k):
    return sum(Fr(comb(n, i)) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def lo_hi(n):
    pu, pw = Fr(36, 100), Fr(9, 100)
    a = Fr(1, 100)
    lo = -1
    for k in range(n + 1):
        if 1 - tail_ge(n, pu, k + 1) <= a:
            lo = k
        else:
            break
    hi = n + 1
    for k in range(n, -1, -1):
        if tail_ge(n, pw, k) <= a:
            hi = k
        else:
            break
    return lo, hi


P()
P("R2. Retained set from PSP second-pull openings D: 'both' iff lo < D < hi, 'neither' iff hi <= D <= lo")
poss = []
for n in range(1, 71):
    lo, hi = lo_hi(n)
    if hi <= lo:
        poss.append(n)
    if n in (20, 54, 55, 56, 57, 58, 62):
        P("  n=%d: lo=%d hi=%d  neither possible: %s" % (n, lo, hi, hi <= lo))
P("  n <= 70 where 'neither' is possible: %s" % poss)
lo, hi = lo_hi(62)
for name, d in (("worsening d=0.09", 0.09), ("unchanged d=0.36", 0.36), ("between d=0.225", 0.225)):
    pm = pmf(62, d)
    P("  n=62, %s: P(neither) = %.6f" % (name, sum(pm[k] for k in range(hi, lo + 1))))
for n in (20,):
    lo, hi = lo_hi(n)
    for name, d in (("worsening", 0.09), ("unchanged", 0.36), ("between", 0.225)):
        pm = pmf(n, d)
        w_only = sum(pm[k] for k in range(0, min(lo, hi - 1) + 1))
        both = sum(pm[k] for k in range(lo + 1, hi))
        u_only = sum(pm[k] for k in range(max(hi, lo + 1), n + 1))
        P("  n=%d, %s: W only %.4f, U only %.4f, both %.4f" % (n, name, w_only, u_only, both))

P()
P("R2b. Forced choice from total PSP openings ~ Bin(n, 0.54) or Bin(n, 0.81)")
for n in (61, 62, 63):
    best = None
    pw_, pu_ = pmf(n, 0.54), pmf(n, 0.81)
    for cut in range(n + 2):
        e1 = sum(pw_[cut:])
        e2 = sum(pu_[:cut])
        if best is None or max(e1, e2) < max(best[1], best[2]):
            best = (cut, e1, e2)
    P("  n=%d: best cutoff %d, errors %.8f / %.8f" % (n, best[0], best[1], best[2]))


# ------------------------------------------------------------------ R3. scripts
def script_dist(script, j, p, r, w):
    free, jam, wed = 1.0 - j, j, 0.0
    dist = {}
    cost = 0.0
    alive = 1.0
    for idx, act in enumerate(script):
        cost += alive
        if act == "S":
            free += jam * r + wed * w
            jam *= 1.0 - r
            wed *= 1.0 - w
        else:
            op = free * p
            dist[idx + 1] = op
            free -= op
            wed += jam
            jam = 0.0
            alive -= op
    dist[0] = alive
    return dist, cost


def kl(pd, qd):
    s = 0.0
    for k, v in pd.items():
        if v > 0.0:
            s += v * log(v / qd[k])
    return s


MENU = []
for L in (1, 2, 3, 4):
    for code in range(2 ** L):
        MENU.append("".join("P" if (code >> (L - 1 - i)) & 1 else "S" for i in range(L)))
TW = (0.5, 0.9, 0.7, 0.1)
TU = (0.5, 0.9, 0.7, 0.7)
DW = {s: script_dist(s, *TW) for s in MENU}
DU = {s: script_dist(s, *TU) for s in MENU}

P()
P("R3. Scripts of length 1 to 4 (%d scripts); rates in nats per action" % len(MENU))
rates = []
for s in MENU:
    kw = kl(DW[s][0], DU[s][0])
    ku = kl(DU[s][0], DW[s][0])
    rates.append((kw / DW[s][1], ku / DU[s][1], s, kw, ku))
informative = [x for x in rates if x[3] > 1e-12]
P("  informative scripts: %d" % len(informative))
for rw, ru, s, kw, ku in sorted(informative, reverse=True):
    P("    %-4s  KL W->U %.6f cost %.3f rate %.6f | KL U->W %.6f cost %.3f rate %.6f"
      % (s, kw, DW[s][1], rw, ku, DU[s][1], ru))
bw = max(x[0] for x in rates)
bu = max(x[1] for x in rates)
ps = [x for x in rates if x[2] == "PSSP"][0]
P("  PSSP loses %.2f%% of the best rate under W and %.2f%% under U"
  % (100 * (1 - ps[0] / bw), 100 * (1 - ps[1] / bu)))
for name, sub in (("all 30", MENU), ("the 8 of length 3", [s for s in MENU if len(s) == 3])):
    rw = sum(kl(DW[s][0], DU[s][0]) for s in sub) / sum(DW[s][1] for s in sub)
    ru = sum(kl(DU[s][0], DW[s][0]) for s in sub) / sum(DU[s][1] for s in sub)
    P("  uniform over %s: %.6f under W, %.6f under U; PSSP is %.1f / %.1f times that"
      % (name, rw, ru, ps[0] / rw, ps[1] / ru))

P()
P("R4. Two episodes, equal prior on W and U, probability of naming the wrong one")


def keys(s):
    return sorted(DW[s][0].keys())


fixed = []
for s in MENU:
    for t in MENU:
        e = 0.0
        for x in keys(s):
            for y in keys(t):
                e += min(DW[s][0][x] * DW[t][0][y], DU[s][0][x] * DU[t][0][y])
        fixed.append((0.5 * e, s, t))
fixed.sort()
P("  best fixed pair: %s then %s, error %.6f; runner-up %s then %s, %.6f"
  % (fixed[0][1], fixed[0][2], fixed[0][0], fixed[1][1], fixed[1][2], fixed[1][0]))
adapt = []
for s in MENU:
    e = 0.0
    plan = {}
    for x in keys(s):
        best = None
        for t in MENU:
            v = sum(min(DW[s][0][x] * DW[t][0][y], DU[s][0][x] * DU[t][0][y]) for y in keys(t))
            if best is None or v < best[0] - 1e-15:
                best = (v, t)
        e += best[0]
        plan[x] = best
    adapt.append((0.5 * e, s, plan))
adapt.sort(key=lambda z: z[0])
e, s, plan = adapt[0]
P("  best adaptive rule: first %s, error %.7f; gain over the best fixed pair %.7f" % (s, e, fixed[0][0] - e))
for x in sorted(plan):
    P("    after outcome %s (0 = no opening): %s, contribution %.7f" % (x, plan[x][1], 0.5 * plan[x][0]))
P("  PSSP masses W: %s" % ["%.4f" % DW["PSSP"][0][k] for k in keys("PSSP")])
P("  PSSP masses U: %s" % ["%.4f" % DU["PSSP"][0][k] for k in keys("PSSP")])
P("  PPSP masses W: %s" % ["%.4f" % DW["PPSP"][0][k] for k in keys("PPSP")])
P("  PPSP masses U: %s" % ["%.4f" % DU["PPSP"][0][k] for k in keys("PPSP")])
# The rule given by the independent review: PSSP, then PSSP after an opening and PPSP after none
e = 0.0
for x in keys("PSSP"):
    t = "PPSP" if x == 0 else "PSSP"
    e += sum(min(DW["PSSP"][0][x] * DW[t][0][y], DU["PSSP"][0][x] * DU[t][0][y]) for y in keys(t))
P("  Rule given by the independent review (PSSP; PPSP after no opening, else PSSP): %.7f" % (0.5 * e))

# ------------------------------------------------------------------ R5. the tied-rival minimum
T_SPP = (0.765, 0.0765, 0.1585)
T_PSP = (0.45, 0.09, 0.46)
COST = (2.235, 2.100)


def F(rho, a, c, p):
    b = a * (1 - p)
    d = a - p * c
    q1 = (a, b, 1 - a - b)
    q2 = (c, d, 1 - c - d)
    if min(q1) <= 0 or min(q2) <= 0:
        return float("inf")
    s = 0.0
    for t, q in zip(T_SPP, q1):
        s += rho * t * log(t / q)
    for t, q in zip(T_PSP, q2):
        s += (1 - rho) * t * log(t / q)
    return s


def sig(x):
    return 1.0 / (1.0 + exp(-x))


def nm(f, x0, step, tol=1e-16, maxit=6000):
    n = len(x0)
    sx = [list(x0)] + [[x0[k] + (step if k == i else 0.0) for k in range(n)] for i in range(n)]
    fv = [f(x) for x in sx]
    for _ in range(maxit):
        order = sorted(range(n + 1), key=lambda i: fv[i])
        sx = [sx[i] for i in order]
        fv = [fv[i] for i in order]
        if fv[-1] - fv[0] < tol and max(abs(sx[-1][k] - sx[0][k]) for k in range(n)) < 1e-11:
            break
        cen = [sum(sx[i][k] for i in range(n)) / n for k in range(n)]
        xr = [2 * cen[k] - sx[-1][k] for k in range(n)]
        fr = f(xr)
        if fr < fv[0]:
            xe = [3 * cen[k] - 2 * sx[-1][k] for k in range(n)]
            fe = f(xe)
            sx[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fv[-2]:
            sx[-1], fv[-1] = xr, fr
        else:
            base = xr if fr < fv[-1] else sx[-1]
            xk = [cen[k] + 0.5 * (base[k] - cen[k]) for k in range(n)]
            fk = f(xk)
            if fk < min(fr, fv[-1]):
                sx[-1], fv[-1] = xk, fk
            else:
                for i in range(1, n + 1):
                    sx[i] = [sx[0][k] + 0.5 * (sx[i][k] - sx[0][k]) for k in range(n)]
                    fv[i] = f(sx[i])
    i = min(range(n + 1), key=lambda i: fv[i])
    return sx[i], fv[i]


def min_tied(rho):
    def g(x):
        p = sig(x[0])
        a = p * sig(x[1])
        c = a * sig(x[2])
        return F(rho, a, c, p)
    best = None
    for u in (-1.5, 0.0, 1.5, 3.0):
        for v in (-1.5, 0.0, 1.5):
            for z in (-1.5, 0.0, 1.5, 3.0):
                x, fx = nm(g, [u, v, z], 0.7)
                for step in (0.1, 0.01, 0.001):
                    x, fx = nm(g, x, step)
                if best is None or fx < best[0]:
                    best = (fx, x)
    fx, x = best
    p = sig(x[0])
    a = p * sig(x[1])
    c = a * sig(x[2])
    return fx, (a, c, p)


P()
P("R5. Smallest divergence from the truth over the tied family (w = r), SPP share rho, rest PSP")
tab = {}
for k in range(40, 66):
    rho = k / 100
    fx, z = min_tied(rho)
    tab[k] = (fx, fx / (rho * COST[0] + (1 - rho) * COST[1]), z)
for k in (40, 45, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 60, 65):
    fx, ra, z = tab[k]
    P("  rho=%.2f: per episode %.9f, per action %.9f, rival (a,c,p) = (%.6f, %.6f, %.6f)"
      % (k / 100, fx, ra, z[0], z[1], z[2]))
ke = max(tab, key=lambda k: tab[k][0])
ka = max(tab, key=lambda k: tab[k][1])
P("  largest per episode on this grid at rho = %.2f; largest per action at rho = %.2f" % (ke / 100, ka / 100))
P("  rate at the per-action maximum exceeds the rate at 0.50 by %.4f%%"
  % (100 * (tab[ka][1] / tab[50][1] - 1)))
P("  Reference points and constants given by the independent review:")
for rho, z0, F0 in ((0.50, (0.6319414659, 0.5641481338, 0.8989215162), 0.052746589713),
                    (0.51, (0.6346603039, 0.5662399907, 0.8988978875), 0.052803921803)):
    a0, c0, p0 = z0
    val = F(rho, a0, c0, p0)
    h = 1e-6
    grad = [(F(rho, a0 + h, c0, p0) - F(rho, a0 - h, c0, p0)) / (2 * h),
            (F(rho, a0, c0 + h, p0) - F(rho, a0, c0 - h, p0)) / (2 * h),
            (F(rho, a0, c0, p0 + h) - F(rho, a0, c0, p0 - h)) / (2 * h)]
    b0 = a0 * (1 - p0)
    d0 = a0 - p0 * c0
    e = rho * (T_SPP[1] / b0 - T_SPP[2] / (1 - a0 - b0))
    f = (1 - rho) * (T_PSP[1] / d0 - T_PSP[2] / (1 - c0 - d0))

    def coef(xi, t, q0, U):
        return xi * t * (U / q0 - 1 - log(U / q0)) / (U - q0) ** 2
    ca, cb, cc = coef(rho, T_SPP[0], a0, 1.0), coef(rho, T_SPP[1], b0, 0.25), coef(1 - rho, T_PSP[0], c0, 1.0)

    def disc(hh):
        return 4 * (0.34 + 1.65 * hh * hh) * (1.65 * a0 * a0 - f * f / (4 * 0.23)) - (e - 3.30 * a0 * hh) ** 2
    P("    rho=%.2f: F(z0) = %.12f (review %.12f); minimum found here %.12f; |grad| max %.2e"
      % (rho, val, F0, tab[int(round(rho * 100))][0], max(abs(x) for x in grad)))
    P("      e = %.8f, f = %.8f; coefficients %.5f, %.5f, %.5f; discriminant at h=0, 1: %.4f, %.4f"
      % (e, f, ca, cb, cc, disc(0.0), disc(1.0)))

# ------------------------------------------------------------------ R6. paired comparison
P()
P("R6. Sign test, 300 pairs, every pair discordant, two-sided level 0.0125")
n = 300
half = [Fr(comb(n, k), 2 ** n) for k in range(n + 1)]
up = n + 1
s = Fr(0)
for k in range(n, -1, -1):
    s += half[k]
    if 2 * s <= Fr(125, 10000):
        up = k
    else:
        break
pm = pmf(n, 0.575)
P("  reject at wins >= %d or <= %d; power at win probability 0.575: %.6f"
  % (up, n - up, sum(pm[up:]) + sum(pm[:n - up + 1])))
pm = pmf(40, 0.30)
P("  P(Bin(40, 0.30) >= 6) = %.6f; P(Bin(40, 0.30) >= 10) = %.6f" % (sum(pm[6:]), sum(pm[10:])))
```
