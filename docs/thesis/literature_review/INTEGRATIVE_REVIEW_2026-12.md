# Integrative literature review: MA-AOS against work from December 2024 to December 2026

Date: 2026-12-04. Review form: integrative (chosen by the author), `lit-review` mode. Scope, queries,
counts and screening rules: `SEARCH_PROTOCOL.md`. What MA-AOS implements versus plans:
`MAAOS_CAPABILITY_BASELINE.md`. Full per-paper analyses: `PAPER_ANALYSES_2026-12.md`. Verified
references: `references_2026-12.bib`.

**Basis of the analysis.** 38 papers were shortlisted from 675 arXiv records, 352 peer-reviewed
OpenAlex records and 3 web searches. All 38 were read in full by AI reviewers (for a few, long
appendices were skimmed; each analysis says which sections were read). 19 are peer-reviewed and 19 are
preprints; the matrix below marks which. The claims that carry this review's conclusions were
spot-checked against the paper texts. Five closely related papers already in the thesis bibliography
(Curtis et al. 2025, Six et al. 2026, Tang et al. 2026 "PO-PDDL", PIANIST, Code World Models) were not
re-read in this round; where they appear below, the analysis rests on their abstracts and the earlier
design document, and says so.

**A caution that runs through this review.** Most of what would make MA-AOS distinctive is still
planned (phases T3 onward). Today MA-AOS has a deterministic executive with typed evidence and an
experimental study of language-model structure generation. Every comparison below separates the two.

---

## 1. Has similar research already been done?

**Yes, for most of the individual components; no, for their combination.** Each strand of MA-AOS
already exists somewhere in 2025-2026 work:

| MA-AOS component | Already done by | Their setting |
|---|---|---|
| A language model writes a multi-agent, partially observable, stochastic formal model | Evaluating LLM-Generated World Models (2611.14419, preprint) | multi-player POSGs as JSON or Python; generation and static evaluation only |
| A language model writes multi-player imperfect-information models that a planner then uses | When a Verified World Model Still Loses (2607.14169, preprint); GameCWM distillation (2605.24375, AAMAS 2026); Code World Models and PIANIST (in the bibliography) | adversarial games, code models, MCTS |
| A language model induces a POMDP model and a solver plans with it | Curtis et al. 2025, Six et al. 2026, PO-PDDL (in the bibliography; abstract-level here) | single-agent |
| A language model plus a principled POMDP planner with Bayesian belief | Tru-POMDP (2506.02860, NeurIPS 2025) | single-agent; the language model supplies belief particles, not the model |
| Language-model formalization under partial observability | PDDLego+ (2505.13126, Findings ACL 2026); MemPlan (2610.30379, NeurIPS 2026); PSALM-V (2506.20097, preprint) | deterministic PDDL; single-agent (PSALM-V also has a two-agent domain) |
| One validator-feedback round makes generated models valid | MemPlan (5/7 valid, then 7/7 after one round); 2611.14419 (124/135, then 135/135); PIP-LLM; LLM+MAP; Agent2World | various |
| Valid is not the same as correct | 2611.14419 (134/135 valid, mean structural F1 0.366); 2607.14169 (the "verified-vs-correct gap", with theory); Grounded Evaluation and Repair (2609.09898); Solver-Feedback RL (2608.21897, 20.8% semantic drift) | various |
| Closing the loop: execute, compare predicted with actual, let the language model revise the model | TheoryCoder (2503.20124, TMLR 2025); WALL-E 2.0 (2504.15785, NeurIPS 2025); PSALM-V; KGLAMP (2602.04129, preprint) | deterministic, mostly single-agent |
| Language-model structure plus statistically fitted stochastic parameters | CASSANDRA (2601.18620, preprint) | single-agent business simulator, no observation model |
| Replanning when an observation's likelihood under an exact Bayes belief drops | BayesBeliefAgent (2608.18490, preprint) | belief over a partner's skill; the language model plans |
| Learning multi-agent action models from execution traces | MA-SAM (JAIR 2026, BGU) | deterministic, fully observed traces, no language model |
| Small models fine-tuned to write formal models: structure improves, semantics lag | GameCWM distillation (3B: semantics 8.5% to 14.4% vs 33.8% for GPT-4o); Agent2World; NL-PDDL-Bench (ISI 2026); Solver-Feedback RL | various |

**No paper combines all of the following:** cooperative multi-agent execution; a language model writing
a declarative, probabilistic POMDP model with observation channels and an initial belief; offline exact
solving; exact belief tracking; execution against an authoritative environment with typed evidence; and
statistically gated repair of the model from that evidence. This was checked against every analysis;
each paper lacks at least two of these. The closest single papers are 2611.14419 (has the model class,
lacks everything downstream), 2607.14169 (has multi-player imperfect information and planning, but
adversarial games, code models and no runtime repair) and KGLAMP (has multi-robot execution and repair,
but deterministic problem files).

## 2. Is the MA-AOS approach still relevant and novel?

**Relevant: yes.** At least eight 2026 papers move toward the same goal from different sides, and two
state the missing piece as their own future work: 2611.14419 lists "evaluate the policies planned on
generated world models", and MA-SAM lists Dec-POMDPs. The direction is active, not settled.

**Novel: only as the integration, and only once it is built.** Five claims that the earlier design
document leans on can no longer be made as novel:

1. "Language models can write multi-agent partially observable stochastic models" (2611.14419 does it).
2. "Valid is not correct" as a finding (2611.14419, 2607.14169, 2609.09898, 2608.21897 all report it).
3. "One validator-feedback round is enough" as a protocol (MemPlan, PIP-LLM, LLM+MAP, Agent2World).
4. "Combining language models with principled POMDP planning" (Tru-POMDP, NeurIPS 2025).
5. "A likelihood-based discrepancy monitor" on its own (BayesBeliefAgent).

The small-model result (gemma4:e4b fails, nearly succeeds only after fine-tuning) is **consistent with**
prior evidence (GameCWM distillation, AAMAS 2026), not a new negative finding. It remains a useful
replication in a new formalism.

**The risk is timing.** The distinctive part of MA-AOS (solving and executing language-model-written
probabilistic models, and repairing them from typed runtime evidence) is planned for phases T3 to weeks
6-13. Two groups name the adjacent step as future work. The thesis contribution depends on implementing
it, not on the design.

## 3. What differentiates MA-AOS

| Differentiator | Status in MA-AOS | Closest prior work and what it lacks |
|---|---|---|
| Authoritative backend with three separate typed evidence channels (execution discrepancy, track divergence, infrastructure fault) and fail-closed routing | **Implemented** | PDDLego+ separates solver errors from simulation errors (two channels); KGLAMP and TAPAS (2506.19592) handle failures through a language model with no typed contract |
| A symbolic-primary executive where the language model authors or advises and never executes | **Implemented** | The harness study (2604.07236) supports this split empirically: declarative planning over an explicit posterior gave +24.1 points with zero language-model calls |
| A declarative, factored, typed IR with a deterministic validator and rubric, instead of arbitrary code | **Implemented** (deterministic V1 IR) and **designed** (probabilistic IR, ADR T1) | 2611.14419 and the code-world-model papers use flat JSON or arbitrary Python; RefineStat and Calibration-not-Compilation show the value of a constrained, checkable form |
| The probabilistic IR compiled to tables, solved exactly (SARSOP), with a slow reference evaluator and exact belief replay in default tests | **Planned** (T4) | Tru-POMDP uses DESPOT over language-model particles; no paper compiles a language-model-written factored POMDP to tables with a reference evaluator |
| Cooperative multi-agent execution with joint skills in sequential calls (a centralized MPOMDP) | **Implemented** (deterministic V1); **planned** (partially observable) | 2607.14169 and the game papers are adversarial; LLM+MAP uses single-agent-initiated joint actions, a precedent for this modelling choice |
| Repair accepted only when held-out likelihood improves, with rollback, from typed runtime evidence | **Planned** (weeks 6-13) | TheoryCoder and WALL-E 2.0 let the language model edit the model with no statistical gate; WALL-E cannot handle stochastic outcomes; CASSANDRA fits parameters but has no observations or runtime |
| Measured comparison of prompt optimization (DSPy, GEPA), LoRA fine-tuning and a strong model on the same IR | **Implemented** (T2-T2e) | GameCWM, Agent2World and Solver-Feedback RL cover fine-tuning; none compares against DSPy/GEPA prompt optimization on a probabilistic POMDP IR |

## 4. Research gaps that remain unresolved

- **G1. No one evaluates policies planned on language-model-written multi-agent partially observable
  models against the true environment.** 2611.14419 stops at static evaluation; the game papers play
  against fixed agents but in adversarial code models. A value-gap measurement (true-model policy vs
  generated-model policy, both evaluated in the real environment) on cooperative domains is open.
- **G2. No one repairs a language-model-written probabilistic model from multi-agent execution evidence
  with a statistical acceptance test.** Repair exists only for deterministic models and with language-model
  self-acceptance.
- **G3. Observation-function faithfulness is not measured.** 2611.14419 generates observation functions
  but reports no metric for them; the partially observable part of generated models is effectively
  unevaluated in the literature.
- **G4. Typed runtime evidence as the input to model repair under partial observability is untested.**
  The closest uses (PDDLego+, KGLAMP) route errors but in deterministic settings.
- **G5. Likelihood-gated acceptance of language-model output needs a guarantee.** Likelihood Hacking (UAI
  2026) shows that language-model-written probabilistic programs can inflate likelihood when
  normalisation is not enforced. MA-AOS's IR is normalised by construction (Deterministic and Bernoulli
  forms), which should protect the planned gate; this needs to be stated and tested, not assumed.
- **G6. Cooperative rather than adversarial multi-agent model generation** is barely studied; the
  multi-agent model-generation papers are almost all two-player games.

## 5. Recommendations to strengthen the contribution

1. **State the novelty claim precisely, and cite the precedents.** Claim the integration (G1, G2, G4) on
   cooperative domains, not "first to generate" or "first to combine language models and POMDPs". Cite
   2611.14419, 2607.14169, Tru-POMDP, MemPlan, PDDLego+, TheoryCoder, WALL-E 2.0, CASSANDRA,
   BayesBeliefAgent and MA-SAM explicitly.
2. **Build the runtime half before anything else.** The defensible contribution lives in T3-T5 and
   weeks 4-13. Further work on structure generation adds little that 2026 papers have not shown.
3. **Add faithfulness metrics next to validity.** Adopt a permutation-invariant structural F1 (as in
   2611.14419) or reference matching (as in 2609.09898) in addition to the 12-point rubric, add an explicit
   observation-model faithfulness check (G3), and, once T4 exists, the value gap (G1).
4. **Make the likelihood gate safe and say so (G5).** Document that the IR forms are normalised by
   construction, and add a test that a patch cannot raise likelihood by breaking normalisation.
5. **Report the model sizes precisely and the sample sizes honestly.** gemma4:e4b is "E4B": Ollama
   reports 8.0B raw parameters including per-layer embeddings, about 4B effective; one reviewed paper calls
   it a 9B model. With 10-20 samples per condition, present the result as these two models under this
   protocol, not as a size law (2604.07236 and 2609.18731 show parameter count is a weak predictor).
6. **Optional, for the small model:** the two papers that make small models write better formal models
   use the validator as a reward (GRPO after SFT in GameCWM distillation; PPO with Judge and Editor roles in
   Solver-Feedback RL), and RefineStat uses constrained decoding. MA-AOS already has a deterministic
   validator, so an SFT-then-GRPO run or schema-constrained decoding for gemma4:e4b is the natural next
   experiment, if the owner wants the small-model line.
7. **Engage the BGU work.** MA-SAM (Stern's group, JAIR 2026) learns multi-agent models with safety
   guarantees; MA-AOS's optimistic twin and probabilistic fitting are the deliberate opposite stance. With
   the Brafman-group papers already in the bibliography, the related-work chapter should place MA-AOS
   relative to both.
8. **Read the five closest bibliography papers in full** (Curtis et al. 2025, Six et al. 2026, PO-PDDL,
   PIANIST, Code World Models), which this round covered only at abstract level.

## 6. Candidate experimental baselines

| Baseline | For which MA-AOS claim | Paper (status) | Code |
|---|---|---|---|
| Zero-shot POSG generation and its three-lane evaluation | Structure generation (G0) and faithfulness metrics | 2611.14419 (preprint) | github.com/GaganaMD/world-model-suite |
| Best-of-N plus iterative critique (BoN+iVML) | Training-free generation baseline | 2502.04728 (TMLR 2025) | github.com/VMLPDDL/VML_PDDL |
| Generate-test-repair with LLM testers, plus SFT | Generation pipeline | Agent2World 2512.22336 (preprint) | github.com/DeepExperience/agent2world |
| SFT then GRPO with a tiered verifier | Small-model generation | 2605.24375 (AAMAS 2026) | not linked in the paper |
| Gate-based verification and play-adequacy evaluation | Valid vs correct; planning on generated models | 2607.14169 (preprint) | github.com/JaviMaligno/code-world-models |
| Execution-driven model revision (deterministic) | Planned repair loop | TheoryCoder 2503.20124 (TMLR 2025) | github.com/ZerghamAhmed/TheoryCoder |
| Rule learning from predicted-vs-real mismatches | Planned repair loop | WALL-E 2.0 2504.15785 (NeurIPS 2025) | github.com/elated-sawyer/WALL-E |
| LLM-only repair prompts | Ablation for gated repair | 2608.17341 (preprint) | no code; benchmark on Zenodo |
| Language-model PDDL formalization under partial observability | Partially observable formalization | PDDLego+ 2505.13126 (Findings ACL 2026) | github.com/zharry29/pddlego-plus |
| Multi-agent action-model learning from traces | Planned model learning | MA-SAM (JAIR 2026) | github.com/SPL-BGU/ma-sam |
| Likelihood-triggered replanning (trigger comparison protocol) | Planned likelihood-based monitor | BayesBeliefAgent 2608.18490 (preprint) | not linked |
| Multi-robot language-model PDDL with monitored repair | Architectural comparison | KGLAMP 2602.04129 (preprint) | not linked |
| Language model per step (no model) | Planning-benefit claim | already in the bibliography: LLaMAR, Chen et al. | as in the design document |

## 7. Comparison matrix

Legend: ✓ yes; ◐ partly or weakly; ✗ no; ? not established in this round; **P** planned in MA-AOS, not implemented. "Model" means an
explicit, inspectable environment or decision model. Status: PR = peer-reviewed, PP = preprint.

| System | Status | Multi-agent | Partial obs. | Stochastic | LM writes the model | Formal solver | Belief | Runtime vs real env | Typed discrepancy evidence | Model repair from execution | Statistical gate | Small-model study |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MA-AOS today** | — | ✓ cooperative, joint skills | ✗ (hidden jam only as a designed failure) | ✗ | ◐ experiments only (T2-T2e) | ✓ classical BFS | ✗ | ✓ authoritative backend | ✓ three channels | ✗ (recovery calls only) | ✗ | ✓ (DSPy, GEPA, LoRA) |
| **MA-AOS planned** | — | ✓ centralized MPOMDP | **P** | **P** | **P** (probabilistic IR) | **P** SARSOP | **P** exact | ✓ | **P** + likelihood | **P** typed patches | **P** held-out likelihood + rollback | ✓ |
| Evaluating LLM-Generated World Models 2611.14419 | PP | ✓ POSG | ✓ | ✓ | ✓ JSON/Python | ✗ | ✗ | ✗ | ✗ | ◐ validity repair only | ✗ | ✗ (frontier models) |
| When a Verified World Model Still Loses 2607.14169 | PP | ✓ two-player, adversarial | ✓ imperfect info | ◐ | ✓ code | ✓ MCTS | ◐ consistent-state sets | ◐ vs fixed agents | ✗ | ◐ refine to a gate | ✗ | ✗ |
| GameCWM distillation 2605.24375 | PR (AAMAS 2026, footer only) | ✓ multi-player | ✓ | ◐ | ✓ code | ✗ | ◐ resample history | ✗ | ✗ | ✗ | ✗ | ✓ 3B SFT+GRPO |
| Tru-POMDP 2506.02860 | PR (NeurIPS 2025) | ✗ | ✓ | ✗ | ✗ (LM gives particles) | ✓ DESPOT | ✓ Bayes + particles | ✓ simulation | ✗ | ✗ | ✗ | ✗ |
| PSALM-V 2506.20097 | PP | ◐ two-agent domain | ◐ partly observed domain | ✗ | ✓ PDDL | ✓ | ◐ over action semantics | ✓ | ✗ | ✓ | ✗ | ✗ |
| PDDLego+ 2505.13126 | PR (Findings ACL 2026) | ✗ | ✓ | ✗ | ✓ PDDL problem | ✓ | ✗ | ✓ | ◐ solver vs simulation errors | ✓ iterative | ✗ | ✗ (frontier models only) |
| MemPlan 2610.30379 | PR (NeurIPS 2026) | ✗ | ✓ | ✗ | ✓ domain drafted offline | ✓ | ◐ memory | ✓ | ✗ | ◐ | ✗ | ✗ |
| CASSANDRA 2601.18620 | PP | ✗ | ✗ | ✓ | ✓ structure (LM prior in structure search) | ◐ | ✗ | ◐ simulator | ✗ | ✓ refinement by error type | ✓ parameters fitted from data | ✗ |
| TheoryCoder 2503.20124 | PR (TMLR 2025) | ✗ | ✗ | ✗ | ✓ Python | ✓ FD + BFS | ✗ | ✓ | ◐ predicted vs actual | ✓ | ✗ | ✗ |
| WALL-E 2.0 2504.15785 | PR (NeurIPS 2025) | ✗ | ◐ | ✗ | ✓ code rules | ✗ (MPC with LM) | ✗ | ✓ | ◐ misprediction classes | ✓ rule learning | ◐ coverage pruning | ✗ |
| KGLAMP 2602.04129 | PP | ✓ multi-robot | ◐ object discovery | ✗ | ◐ PDDL problems | ✓ FD | ✗ | ✓ | ◐ | ✓ LM corrections | ◐ LM-scored | ✗ |
| BayesBeliefAgent 2608.18490 | PP | ✓ partner | ✓ partner skill | ◐ | ✗ (LM plans) | ✗ | ✓ exact Bayes | ✓ | ✓ likelihood threshold | ✗ | ✗ | ✗ |
| Structured LLM Reasoning, hidden goals 2608.04309 | PP | ✓ human-robot | ✓ | ✗ | ✗ (hand-written Dec-POMDP) | ◐ LM surrogates | ✓ | ✓ | ✓ verifier feedback | ✗ | ✗ | ✗ |
| MA-SAM (JAIR 2026) | PR | ✓ joint actions | ✗ | ✗ | ✗ (learned from traces) | ✓ | ✗ | ✗ | ✗ | ✓ safe learning | ✓ safety guarantee | ✗ |
| Agent2World 2512.22336 | PP | ✗ (LM roles only) | ✗ | ✗ | ✓ PDDL/Python | ◐ | ✗ | ✗ | ✗ | ✓ test-driven | ✗ | ✓ SFT 8B |
| Curtis et al. 2025; Six et al. 2026 (bibliography, abstract-level) | PP | ✗ | ✓ | ✓ | ✓ POMDP programs | ✓ belief-space planning | ✓ particles | ◐ | ✗ | ✓ coverage / likelihood | ? (not re-read) | ✗ |

## 8. Thematic synthesis by research thread

**Automatic generation of symbolic models (threads 2 and 7).** The field moved from one-shot PDDL
generation to generate-validate-repair pipelines with external checkers (BoN+iVML, Agent2World, LLM-DMGR,
TAPAS, PIP-LLM), and in 2026 to fine-tuning small models on verified outputs (Agent2World SFT, NL-PDDL-Bench
QLoRA+DPO, Solver-Feedback RL). The ACL Findings survey (2503.18971) records that, as of October 2025, no
surveyed formalizer produced probabilistic or partially observable models.

**Probabilistic and partially observable models (threads 1 and 5).** Three 2026 lines extend generation to
uncertainty: probabilistic programs (RefineStat, Calibration-not-Compilation, Likelihood Hacking,
CASSANDRA), partially observable formalization in deterministic PDDL (PDDLego+, MemPlan, PSALM-V), and code
world models for imperfect-information games (2607.14169, GameCWM distillation). 2611.14419 is the only
paper that generates multi-agent POSGs, and it stops at static evaluation.

**Multi-agent planning with language models (thread 4).** Most multi-agent work keeps the language model
in the decision loop (MACRO-LLM, MAGRPO, CoMAP) or generates deterministic problem files (KGLAMP, PIP-LLM,
LLM+MAP). Belief appears as language-model surrogates (2608.04309) or exact partner models
(BayesBeliefAgent), not as solver-ready models.

**Runtime adaptation and discrepancy detection (thread 6).** Execution-driven model revision is established
for deterministic models (TheoryCoder, WALL-E 2.0, PSALM-V); likelihood-triggered replanning exists for
partner models (BayesBeliefAgent). Statistically gated repair of probabilistic models from typed evidence is
not present.

**Model and prompt improvement (thread 8).** Prompt-level optimization (GEPA, DSPy) for formal models is
rarely evaluated against fine-tuning on the same task; the reviewed papers that improve small models use
verifier rewards (GRPO, PPO) or constrained decoding rather than prompt search, consistent with MA-AOS's
finding that DSPy and GEPA did not rescue gemma4:e4b.

## 9. Limitations of this review

- Single-reviewer screening of titles and abstracts; borderline exclusions were not double-checked.
- arXiv relevance ranking caps each query at 60 results; OpenAlex covers peer-reviewed venues unevenly;
  no citation chasing was done; work not on arXiv and not indexed by OpenAlex can be missed.
- The full-text analyses were written by AI reviewers. Their key claims were spot-checked, not all claims.
- Venue checks were partly blocked (OpenAlex daily quota, DBLP bot check); two venues rest on one piece of
  evidence (AAMAS 2026 on the PDF footer, IAS 2025 on the arXiv comment).
- Five closely related papers already in the thesis bibliography were not re-read in this round.

AI disclosure: the search, screening, full-text analyses and this synthesis were produced with an AI
assistant (Claude) under the author's direction; the author reviews and owns the conclusions.
