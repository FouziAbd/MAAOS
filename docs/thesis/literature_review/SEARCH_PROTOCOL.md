# Search protocol — integrative literature review, December 2026

Review form: **integrative review** (chosen by the author), run with the academic-research-skills
`deep-research` skill in `lit-review` mode. Window: papers first published **2024-12-01 to
2026-12-31**. Search date: 2026-12-04. Searcher: AI assistant (Claude), under the author's direction.

## Before searching

The repository was inspected first; the result is `MAAOS_CAPABILITY_BASELINE.md`, which separates
implemented capabilities, thesis experiments and planned work. All comparisons use it.

## Sources and queries

1. **arXiv API** (`export.arxiv.org/api/query`), field `abs:` (title and abstract), restricted with
   `submittedDate:[202412010000 TO 202612312359]`, 60 results per query by relevance. With
   `LLM` = `("large language model" OR "language model" OR LLM OR LLMs)`, the 24 queries were:

   | Key | Query (abstract field) | Hits |
   |---|---|---|
   | t1_pomdp_gen | POMDP AND LLM | 53 |
   | t1_prob_model | ("probabilistic program" OR PPDDL OR RDDL OR "stochastic planning") AND LLM | 24 |
   | t1_world_model_po | "world model" AND ("partially observable" OR "partial observability") AND LLM | 32 |
   | t2_pddl_gen | PDDL AND LLM AND (generat OR construct OR induc OR learn) | 42 |
   | t2_pddl_repair | PDDL AND LLM AND (repair OR refine OR correct OR feedback OR validat) | 48 |
   | t2_action_model | ("action model" OR "domain model" OR "planning domain") AND LLM AND (learn OR acqui) | 60 |
   | t3_symbolic_wm | ("symbolic world model" OR "code world model" OR "program synthesis") AND "world model" AND LLM | 33 |
   | t4_dec_pomdp | "Dec-POMDP" OR "decentralized POMDP" OR "multi-agent POMDP" OR MPOMDP | 55 |
   | t4_ma_plan_llm | ("multi-agent" OR multiagent) AND planning AND LLM AND ("partial observ" OR uncertain OR belief) | 40 |
   | t4_ma_coord | ("multi-agent" OR multi-robot) AND coordination AND LLM AND (PDDL OR symbolic OR formal) | 60 |
   | t5_llm_solver | LLM AND ("belief state" OR "belief tracking" OR "Bayesian filter") AND (planning OR POMDP) | 21 |
   | t5_llm_mcts | LLM AND (MCTS OR POMCP OR DESPOT OR "Monte Carlo tree search") AND "partially observable" | 5 |
   | t6_failure_repair | LLM AND ("execution failure" OR "plan failure" OR "failure recovery") AND (replan OR "model update" OR "world model") | 15 |
   | t6_discrepancy | ("model discrepancy" OR "model mismatch" OR "execution monitoring" OR "anomaly detection") AND planning AND LLM | 29 |
   | t7_neurosym | (neurosymbolic OR neuro-symbolic) AND planning AND LLM | 60 |
   | t7_llm_classical | LLM AND ("classical planner" OR "Fast Downward" OR "symbolic planner") AND (robot OR agent) | 42 |
   | t8_prompt_opt | (DSPy OR GEPA OR "prompt optimization") AND (planning OR PDDL OR formal) | 58 |
   | t8_finetune_pddl | ("fine-tun" OR finetun OR LoRA) AND (PDDL OR "planning domain" OR "world model") AND LLM | 10 |
   | t8_small_models | ("small language model" OR "small models") AND (planning OR PDDL) | 60 |
   | x_textworld_bench | benchmark AND ("world model" OR PDDL) AND ("partially observable" OR stochastic) AND LLM | 17 |
   | x_active_learning | ("active learning" OR "experiment design" OR exploration) AND ("world model" OR "domain model") AND LLM AND symbolic | 13 |
   | x_theory_mind | LLM AND "multi-agent" AND ("theory of mind" OR "belief modeling") AND planning | 5 |
   | x_executive | (executive OR "task-level" OR "behavior tree") AND LLM AND (POMDP OR "partially observable" OR "symbolic planning") | 60 |
   | x_hierarchical | (hierarchical OR "macro-action" OR skill) AND POMDP AND LLM | 12 |

   675 unique records; 11 were already in the thesis bibliography, leaving 664
   (`screened_candidates_arxiv.csv`).
2. **OpenAlex** (`api.openalex.org/works`), 11 free-text queries restricted to type `article` with a
   named non-arXiv venue and publication dates in the window: 352 records; 55 after a title filter on
   core terms (PDDL, POMDP, world model, planning/domain/action model, symbolic or neuro-symbolic
   planning, multi-agent or multi-robot planning, belief, partial observability, formalization).
3. **Web search** (3 extended searches, phrased without the review's own vocabulary, to find work on
   the same problem under other names): LLM-written multi-agent POMDP specifications for solvers;
   LLM learning of stochastic planning models from traces under partial observability with repair;
   LLM-generated world models with Dec-POMDP solvers at ICAPS/AAMAS.
4. **Citation chasing**: none in this round (recorded as a limitation).

## Screening

Title and abstract screening by the assistant, first with a theme-overlap score (language model,
formal or symbolic model, partial observability or uncertainty, multi-agent, model generation, repair
or feedback), then by reading the top-ranked titles and every title naming a core formal term.
Inclusion: the paper (a) uses or produces an explicit, inspectable model of an environment, plan
space or decision process together with a language model, or (b) studies multi-agent decision
making under partial observability with language models or with learned models, or (c) studies
model repair, discrepancy detection, model-size effects or prompt optimization for formal model
generation. Exclusion: pure deep-RL without an explicit model; vision-language-action models;
applications where "planning" means workflow or business-process orchestration without a
decision-theoretic or symbolic model; surveys outside planning (one planning-formalization survey kept).

38 papers were shortlisted (37 arXiv + 1 JAIR). Single-reviewer screening: borderline exclusions
were not double-checked by a second reviewer (limitation).

## Full-text reading

Each shortlisted paper was read by an AI reviewer from its PDF (arXiv or the publisher), in four
thematic batches, with a fixed template; each analysis states whether it rests on the full text or
only the abstract, cites the location of every number it reports, and checks peer-review status
(arXiv comment or journal reference, first-page footer, OpenAlex). Findings and the comparison
matrix are in `INTEGRATIVE_REVIEW_2026-12.md`; the verified references in `references_2026-12.bib`.

Outcome: all 38 papers were read in full (a few long appendices skimmed, as each analysis records);
19 are peer-reviewed and 19 are preprints. Venue checks used the arXiv comment and journal reference,
the PDF footer, Crossref, Semantic Scholar and OpenAlex; OpenAlex's daily quota ran out during the
reading and DBLP served a bot check, so two venues rest on a single piece of evidence (AAMAS 2026 for
2605.24375 on the PDF footer; IAS 2025 for 2505.08492 on the arXiv comment). The lead reviewer
spot-checked the claims behind the conclusions against the paper texts.
