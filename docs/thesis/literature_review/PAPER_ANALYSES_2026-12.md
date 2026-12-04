# Per-paper analyses — integrative review, December 2026

Each analysis was written by an AI reviewer that read the paper's full text (PDF from arXiv or the publisher) against `MAAOS_CAPABILITY_BASELINE.md`, using one fixed template. All 38 papers were read in full; for a few, long appendices were skimmed (each entry says which sections were read). Every number is quoted with its location in the paper; statements marked *reader-inferred* are the reviewer's judgement. The key claims behind the review's conclusions were spot-checked against the paper texts by the lead reviewer (2611.14419, 2503.20124, 2608.18490, 2506.20097, 2506.02860, 2610.30379, 2601.18620). Local working paths have been removed.


# Batch A — formal and POMDP model generation under partial observability and uncertainty

## Iterative Formalization and Planning in Partially Observable Environments
- arXiv: 2505.13126 (v3), URL https://arxiv.org/abs/2505.13126; authors Liancheng Gong, Wang Zhu, Jesse Thomason, Li Zhang; first submitted 2025-05-19; status: peer-reviewed at Findings of ACL 2026 (arXiv comment "In Findings of ACL 2026"). Naming: the v3 full text calls the method PDDLego+, while the arXiv abstract metadata says PDDLego.
- Analysis basis: full text (sections read: Abstract, 1 Introduction, 2 Related Work, 3 Methodology, 4 Experiments, 5.1-5.4 Results, 6 Error Analysis, 7 Conclusion, Limitations, Appendix C Tables 1-5, Appendix D worked example, Appendix E prompt design).
- Problem and method: The paper uses the LLM as a formalizer in partially observable text environments. The LLM writes both the PDDL domain file (types, predicates, action semantics) and the problem file from the current observation. It is given only action names and parameter lists, plus a goal template in the "detailed" prompt. Because the agent cannot see the whole world, the LLM writes only the known, fully observable sub-environment plus a sub-goal (usually "go somewhere unvisited"). Fast Downward plans, and the plan is executed in the simulator. New observations then grow the PDDL. There are two nested repair loops, each with up to 5 retries: an inner loop on solver errors (syntax, unreachable goal) and an outer loop on simulation (execution) errors. There is no fine-tuning, no in-context exemplars and no trajectories.
- Main contribution: It induces both the domain and problem files from scratch under partial observability, with a two-level error routing that separates planner failure from execution failure. It also shows that a domain file learned in one trial can be reused in later tasks.
- Experiments and results:
- Setup: CoinCollector (3-11 rooms) and ALFWorld. Each LLM gets 100 trials (o4-mini gets 20). LLMs: DeepSeek-R1, GPT-4.1, o3-mini, o4-mini. Baselines: PlanGen (LLM-as-planner, ReAct plus self-refine) and PDDLego (Zhang et al. 2024, no refinement).
- Headline (o3-mini): 86% on CoinCollector vs 52% PlanGen and 49% PDDLego (Table 1). 38% on ALFWorld vs 5% and 3% (Table 2).
- Breadth: PDDLego+ wins in 6 of 8 model-environment pairs (Fig. 6, Sec. 5.1). The two losses are on CoinCollector, where PlanGen beats it for DeepSeek-R1 (55% vs 41%) and GPT-4.1 (94% vs 48%) (Table 1, as extracted).
- Robustness: on CoinCollector, success stays flat across room counts (Fig. 8, Sec. 5.2).
- Error repair: o3-mini fixes 74% of solver errors and 94% of simulation errors on CoinCollector (Table 1).
- Prompt sensitivity: the simple prompt gives 68% vs 86% for the detailed prompt with o3-mini on CoinCollector (Table 3).
- Domain reuse: 10 retrieved domain files help DeepSeek-R1 and GPT-4.1 but not o3-mini. Complete domain files succeed in 20/30 trials vs 40% for incomplete ones (Fig. 10, Sec. 5.4).
- Manual error analysis of 27 unresolved errors: about a third are syntax errors, about a third are wrong pre/postconditions, and semantic errors in the problem file dominate (hallucinated facts, bad goals, forgotten facts) (Fig. 11, Sec. 6).
- Limitations:
- Author-acknowledged (Limitations): the method needs informative simulator error messages. The authors hand-implemented fine-grained messages because the defaults were vague (App. E). It depends on environment-specific prompt wording, and it needs large reasoning LLMs with many calls per step.
- Author-acknowledged (Sec. 6): wrong action semantics can stay dormant even in successful trials.
- Reader-inferred: the model is deterministic STRIPS-style PDDL with no probabilities and no belief. Partial observability is handled by a closed world over known facts plus exploratory sub-goals. The induced domain is never scored against a ground-truth domain; only task success is measured. Single agent. Text simulators only.
- Similarities to MA-AOS:
- An LLM writes a formal planning model that a classical solver uses (the MA-AOS T2 spikes write the T1 JSON IR).
- Error feedback drives a repair round (T2e: one validator-feedback round).
- Solver errors and simulation errors are kept separate. This mirrors MA-AOS's separate `InfrastructureFault` (planner failure) and `ExecutionDiscrepancy` channels.
- The simulator is the authority on execution success, and the system replans after each execution.
- Differences from MA-AOS:
- Deterministic PDDL, where MA-AOS plans a probabilistic POMDP IR with noisy observations and an initial belief.
- The LLM rewrites the model online at every step, where MA-AOS has the LLM write structure offline and runs a fixed, validated model at runtime.
- Single agent.
- No evaluation of model correctness against a reference, where MA-AOS uses a 12-point rubric and validator.
- Capabilities they have that MA-AOS lacks:
- Online growth of the model from new observations. Not planned in MA-AOS. The planned learning stage fits parameters and applies typed patches, which is narrower.
- LLM repair of the domain from execution errors. Not planned in that form; MA-AOS's feedback round uses validator messages only.
- Domain-file reuse across tasks. Not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Multi-agent execution via joint skills (implemented).
- Typed, separate evidence channels with fail-closed routing (implemented).
- An advisory LLM track compared against the symbolic track via `TrackDivergence` (implemented).
- Stochastic outcomes, noisy observations, exact Bayes belief update and SARSOP solving (planned).
- A likelihood-based discrepancy (planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no. It has partial observability and an LLM-generated formal model, but it is single-agent, and its partial observability is handled without a belief or observation model.
- Candidate baseline? partly. It could serve as a deterministic "LLM-as-formalizer with error feedback" comparator for the structure-generation stage, but it needs adaptation to multi-agent domains. Code released: yes, https://github.com/zharry29/pddlego-plus (Sec. 1 footnote).
- Relevance to MA-AOS: medium. It is the main deterministic precedent for "an LLM formalizes a planning model under partial observability with error-driven repair", so MA-AOS cannot claim that combination as new.

## Tru-POMDP: Task Planning Under Uncertainty via Tree of Hypotheses and Open-Ended POMDPs
- arXiv: 2506.02860 (v2), URL https://arxiv.org/abs/2506.02860; authors Wenjing Tang, Xinyu He, Yongxi Huang, Yunxiao Xiao, Cewu Lu, Panpan Cai; first submitted 2025-06-03; status: peer-reviewed at NeurIPS 2025 (PDF first-page footer "39th Conference on Neural Information Processing Systems (NeurIPS 2025)"; the arXiv journal_ref is empty).
- Analysis basis: full text (sections read: Abstract, 1-6 main text, Appendix A.1 prompts, A.5 hyperparameters, A.6 baseline modifications, A.7 visualization; A.2-A.4 skimmed).
- Problem and method:
- Task: household object rearrangement with an ambiguous instruction, hidden objects in closed containers and open-vocabulary object types.
- Model: the authors hand-specify an "open-ended POMDP". A state is a scene graph plus a hypothesized placement goal. The observation is the deterministic visible subgraph, transitions are deterministic, and there is a fixed reward and cost structure.
- Belief: GPT-4.1 builds a three-level Tree of Hypotheses (target objects, goal placements, locations of hidden objects) with confidence scores. Each root-to-leaf path becomes a weighted particle.
- Belief update: a hybrid update. The particle filter eliminates particles inconsistent with the observation. When the remaining weight drops below 0.3, the LLM generates new particles conditioned on the history.
- Planning: DESPOT online belief-tree search, with an action space built dynamically from the particles and an LLM-written C++ rollout policy generated once from a domain description.
- Main contribution: It claims the first framework for "open-ended POMDPs", combining LLM-generated structured particle beliefs over states and goals with principled Bayesian filtering and belief-tree search.
- Experiments and results:
- Setup: 5 RoboCasa kitchen layouts, up to 40 areas (up to 29 closed) and up to 20 objects. 300 procedurally generated tasks (100 each at easy/medium/hard). Step limits are 25/30/35 with a 600 s planning cap (Sec. 5.1).
- Baselines: ReAct, Reflexion, prompt-augmented ReAct*/Reflexion*, and LLM-MCTS.
- Main numbers (Sec. 5.2, Fig. 2-3; results are shown only as bar charts):
  - ReAct and Reflexion stay below 20% success when tasks have 3 or more unknown targets.
  - ReAct* and Reflexion* reach about 40%.
  - LLM-MCTS exceeds the 10-minute limit on every task.
  - Tru-POMDP has the highest reward and success and the lowest token use.
- Ablations (Sec. 5.3, Fig. 4-5): removing belief, hybrid update, the hypothesis tree, the LLM rollout policy or belief-tree search each degrades performance. Without the hybrid update, planning time is up to 3x higher. Exact values are not given in the text.
- Limitations:
- Author-acknowledged (Sec. 6): the hypothesis tree costs many LLM calls. The method assumes conditional independence of object placements. Experiments assume noise-free perception and deterministic actions. Evaluation covers object rearrangement only.
- Reader-inferred: the LLM does not generate the POMDP dynamics or observation model. These are hand-designed; the LLM supplies only particles, goals and a rollout policy. Particle weights are uncalibrated LLM confidence scores. Single robot. Results are figures only, with no tables.
- Similarities to MA-AOS:
- Principled POMDP belief-space planning with Bayesian belief tracking.
- The agent replans after every observation.
- The LLM is kept out of the inner planning loop for cost reasons (an offline-generated rollout policy), which matches MA-AOS's design-time LLM stance.
- Hidden state is revealed by acting (opening containers), much as MA-AOS's CoopGrid door jam is discovered by acting.
- Differences from MA-AOS:
- The LLM generates belief particles and goal hypotheses, not the model. MA-AOS has the LLM write the transition and observation structure in an IR (spike).
- Online DESPOT, where MA-AOS plans offline SARSOP with alpha-vector replay.
- Deterministic observations and transitions, where MA-AOS plans noisy observation channels and stochastic outcomes.
- Single agent.
- No discrepancy or evidence channels.
- Capabilities they have that MA-AOS lacks:
- Open-ended object sets and belief-dependent dynamic action spaces. Not planned in MA-AOS.
- LLM hypotheses over ambiguous human goals. Not planned.
- LLM replenishment of a collapsed belief. Not planned. MA-AOS plans a likelihood-based discrepancy and a belief-aware failure policy, which is related but has no LLM in the loop.
- An LLM-written rollout policy. Not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- LLM-generated transition and observation structure (spike, planned in the runtime).
- Stochastic outcomes with named probabilities and noisy observations (planned).
- Multi-agent execution (implemented as sequential joint skills; planned as a centralized MPOMDP).
- Fitting parameters from execution logs, and typed patches with rollback (planned).
- Typed evidence channels (implemented).
- Does it combine multi-agent + partial observability + LLM-generated formal model? partly. It combines partial observability, an LLM and a principled POMDP. But it is single-agent, and the LLM generates beliefs and goal hypotheses rather than the POMDP model.
- Candidate baseline? partly. It is a reasonable "LLM-belief + POMDP planner" comparator, but its task and single-agent setting would need substantial adaptation. Code released: the paper says code and demo video are at https://tru-pomdp.github.io; there is no GitHub link in the PDF.
- Relevance to MA-AOS: high. It is the strongest peer-reviewed precedent for coupling LLMs with principled POMDP belief tracking and planning, so MA-AOS must not claim "first to combine LLMs with principled POMDP planning". Its LLM role is different, though.

## MemPlan: Memory-Conditioned PDDL Planning for Partially Observable Text Environments
- arXiv: 2610.30379 (v1), URL https://arxiv.org/abs/2610.30379; authors Tengwei Song, Robert Hoehndorf; first submitted 2026-10-21; status: peer-reviewed at NeurIPS 2026 (arXiv comment "NeurIPS 2026"; PDF first-page footer "40th Conference on Neural Information Processing Systems (NeurIPS 2026)").
- Analysis basis: full text (sections read: Abstract, 1-6 main text, Algorithm 1, Tables 1-5, Appendix C.2 baseline configuration and the licence statement).
- Problem and method: The PDDL domain is fixed. At each step the system rebuilds a closed PDDL problem from four inputs:
- schema-validated triples parsed from the text observation;
- typed placeholders for unresolved goal-relevant entities, placed in a virtual `loc_limbo`;
- candidate hypotheses, compiled into hypothesis-checking actions whose costs come from mContriever relevance over a positive graph memory;
- a negative memory, compiled into hard exclusions (e.g. `searched`, `not_at`).

A Qwen2.5-7B interface, fine-tuned offline on TextWorld (17,000 observation-to-fact and 9,600 action-to-command examples) and then frozen, does the parsing and grounding. Fast Downward plans, the agent executes the first action, and then it replans.
- Main contribution: Memory-conditioned construction of the PDDL problem lets a closed-world classical planner work under partial observability without the LLM rewriting PDDL online. Positive memory becomes action costs; refuted assumptions become exclusions.
- Experiments and results:
- ALFWorld, 134 episodes (Table 1): overall success 1.00 vs LLM-DP 0.96, GPT-4o+Domain 0.86, ReAct (GPT-4o) 0.83. Episode length 6.91 vs 13.16 for LLM-DP. Online tokens 906k vs 633k for LLM-DP.
- ALFWorld comparison table (Table 2): ReAct (GPT-5.1) 98.5%, PDDLego+-Native 94.8%, PDDLego+-Shared 92.5%, LLM-DP 96.0%, MemPlan 100%.
- Robotouille (Table 3): synchronous 71.2% vs ReAct (GPT-5.1) 63.6% and LLM-DP 57.9%. Asynchronous 41.3% vs 24.7% and 18.5%.
- TextWorld (7 instances, Fig. 2): MemPlan has the best normalized score among the memory-agent baselines.
- Ablations (Table 4, 21 runs): without placeholders the score is 0.27 with terminal planner dead ends. Without negative memory it is 0.64 with 12 repeated checks per run. Without the learned interface it is 0.36.
- TextWorld domains were drafted offline by GPT-5.1. 5 of 7 were valid on the first attempt; the other 2 were repaired after one offline validator/planner-feedback round (Sec. 4.1).
- Limitations:
- Author-acknowledged (Sec. 5): a task-level PDDL domain must already exist, since domain construction is not automated online. Hard exclusions are brittle under ambiguous or misparsed feedback. Evaluation covers only simulated text environments with admissible command sets.
- Reader-inferred: deterministic model, with no probabilistic belief over hypotheses. Single agent. The TextWorld evidence rests on 7 instances. ALFWorld is near ceiling for strong baselines.
- Similarities to MA-AOS:
- An LLM drafts the planning domain offline, with one validator/planner-feedback repair round. This closely parallels MA-AOS T2e (one validator-feedback round makes all 20 gemma4:31b models valid).
- The domain is fixed at runtime.
- The LLM is restricted to narrow interface roles (compare MA-AOS's advisory NL seam).
- The agent replans every cycle and enacts the plan head, as MA-AOS does.
- Execution-refuted assumptions are remembered so they are not retried (compare MA-AOS's repeated-failure threshold per pre-state and call).
- Differences from MA-AOS:
- Deterministic PDDL with a hypothesis set rather than a probabilistic belief.
- Single agent.
- The LLM is fine-tuned for parsing and grounding, not for writing models.
- Text observations need parsing, where MA-AOS receives typed observations.
- Capabilities they have that MA-AOS lacks:
- Placeholder objects for not-yet-observed entities (open-world objects). Not planned in MA-AOS.
- A learned parser from free-text observations. Not planned.
- Graph-memory-derived action costs. Not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Multi-agent joint skills (implemented).
- Typed evidence channels (implemented).
- An LLM-generated probabilistic model with noisy observations, exact belief update and POMDP solving (spike/planned).
- Parameter fitting from logs (planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no. It is single-agent, it uses deterministic PDDL, and LLM domain generation appears only as an offline step for TextWorld.
- Candidate baseline? no as an end-to-end comparator, because the setting differs. Code released: yes, https://github.com/tewiSong/MemPlan (abstract).
- Relevance to MA-AOS: medium. Its offline LLM domain drafting with one feedback round is a direct precedent for the T2e protocol and should be cited, but it does not touch the probabilistic or multi-agent parts.

## PSALM-V: Automating Symbolic Planning in Interactive Visual Environments with Large Language Models
- arXiv: 2506.20097 (v1), URL https://arxiv.org/abs/2506.20097; authors Wang Bill Zhu, Miaosen Chai, Ishika Singh, Robin Jia, Jesse Thomason; first submitted 2025-06-25; status: preprint. There is no comment or journal_ref on arXiv and no venue on the PDF. Venue lookups failed (OpenAlex 429, DBLP bot check, Semantic Scholar 429), so a later venue could not be ruled out.
- Analysis basis: full text (sections read: Abstract, 1-6 main text, Limitations, Appendix C.1 environment details incl. Overcooked-AI, C.2 prospection, D Qwen-72B ablation excerpts).
- Problem and method: PSALM-V induces PDDL action semantics (pre- and postconditions, with `and`/`or`/`when`) and problem files in visual, partly observed environments. It needs no given problem file and no explicit error messages. The inputs are a natural-language task plus action signatures; predicates and types are predefined. The pipeline:
- Initialize the problem file. In ALFRED a VLM translates a FILM semantic map built by exploration.
- An LLM samples a trajectory, with symbolic prospection for k=5 steps.
- Execute the trajectory.
- An LLM problem-file checker corrects state errors.
- An LLM predicts error messages and explanations, then generates candidate action semantics.
- A tree-structured memory keeps a belief p(φ|a) per statement, updated with exponential forgetting (α=0.7, β=0.8).
- A domain file is sampled from that memory and validated with Fast Downward (30 s).
- Main contribution: Autonomous domain induction in visual and robot settings that keeps a probabilistic belief over candidate action semantics. The authors call it the first such system.
- Experiments and results:
- Setup: ALFRED (unseen validation split), RTFM (enemies frozen), Overcooked-AI ("Forced Coordination", two agents, 6 grid actions) and a real Franka BlocksWorld (3 tasks).
- Main table (Table 2):
  - ALFRED: domain F1 91, success rate 74, goal-conditioned completion 75, vs RoboGPT SR 60 / GC 71 and Claude-3.7 direct planning SR 37.
  - Single-round domain induction with GPT-4o/Claude-3.7 reaches F1 71/76 but SR 0; the authors say these models never produce valid domain files.
  - RTFM and Overcooked-AI: F1 100, win rate 100.
- Ablations (Fig. 4, Sec. 4.2): without problem-file checking, executed steps rise 158→287 on ALFRED and 135→928 on RTFM. Without error-message prediction, ALFRED F1 drops 91→64.
- Robot (Table 3): F1 100, GC 66.7%, 9.3 steps on average, vs GPT-4o F1 87.5 and GC 16.7.
- Replacing the problem-file checker with Qwen-72B drops ALFRED F1 to 34 (App. D).
- Limitations:
- Author-acknowledged (Limitation): needs predefined action names, types and predicates. Unstable with weaker public LLMs. PDDL cannot express probability, time or numerics.
- Reader-inferred: partial observability is handled by exploring up front and then correcting the problem file. The method keeps no belief over world states; its "belief" is over model structure, updated by a heuristic forgetting rule rather than Bayesian inference. Learning uses environment resets, with hundreds of executed steps in simulation. The multi-agent claim rests on one Overcooked layout, and the paper does not explain how the two agents are represented in PDDL (App. C.1 has only a paragraph). RTFM was made static to allow symbolic planning.
- Similarities to MA-AOS:
- An LLM-generated formal model, a symbolic planner, and execution as the authority.
- Uncertainty is kept over model hypotheses, and candidate models are sampled from it. This resembles MA-AOS's planned provisional typed patches with rollback.
- Execution failures are explained and turned into model updates (compare MA-AOS's typed `ExecutionDiscrepancy`).
- The induced model is scored against a ground-truth model (F1). Compare MA-AOS's rubric scoring against a reference.
- A multi-agent environment is part of the evaluation.
- Differences from MA-AOS:
- Deterministic PDDL, with no POMDP, no outcome probabilities and no observation model.
- Predicates are given rather than written by the LLM.
- Learning is online with resets, where MA-AOS generates the IR offline and plans fitting and patching from logs.
- MA-AOS's multi-agent coordination is explicit (joint skills); PSALM-V's is unspecified.
- Capabilities they have that MA-AOS lacks:
- Interactive induction of action semantics from execution failures. MA-AOS plans only structure learning of one injected missing dependency, which is narrower.
- Problem files inferred from vision (out of scope for MA-AOS).
- A real-robot demonstration (not planned).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Stochastic outcomes and per-channel noisy observations in the IR (spike/planned).
- SARSOP solving and an exact Bayes belief over hidden predicates (planned).
- Explicit cooperative joint skills (implemented).
- Typed evidence channels with fail-closed routing (implemented).
- Deterministic offline regression tests (implemented).
- Does it combine multi-agent + partial observability + LLM-generated formal model? partly. Its evaluations include a partially observed environment (ALFRED) and a multi-agent one (Overcooked-AI), both with LLM-induced PDDL. But the two properties are never present in the same domain, and the model is deterministic with no observation model or state belief.
- Candidate baseline? partly. It would fit a domain-induction-F1 comparison on a deterministic projection of an MA-AOS domain. Code released: no GitHub link in the PDF; the project page https://psalmv.github.io/ has "videos and resources".
- Relevance to MA-AOS: high. Any broad claim that MA-AOS is first to have LLMs induce planning models in multi-agent or partially observable settings is contradicted. The defensible difference is the probabilistic/POMDP model with observation channels and Bayesian belief.

## Neurosymbolic Action Model Learning under Partial Observability
- arXiv: 2609.25766 (v1), URL https://arxiv.org/abs/2609.25766; authors Adem Kikaj, Lennert De Smet, Giuseppe Marra, Luc De Raedt; first submitted 2026-09-22; status: preprint (no comment or journal_ref, no venue on the PDF; venue lookups failed).
- Analysis basis: full text (sections read: all of 1-8 in the 8-page PDF, Tables 1-3; the supplementary material is referenced but not included).
- Problem and method: The paper learns lifted STRIPS action models from visual traces (images, executed grounded actions and a symbolic final state) when images are missing or occluded. The trace is an action-conditioned hidden Markov model. A probabilistic action model gives a categorical distribution over the roles not-involved/pre/add/del for each action-predicate pair. This model is combined exactly with Boolean STRIPS constraints inside a relational neurosymbolic Markov model, with neural perception and emission models. Training uses differentiable trajectory sampling, either as approximate maximum likelihood or variationally. A variational framing shows that the prior state of the art (rosame-i) is a mean-field approximation that needs complete, fully observable traces.
- Main contribution: A structured, sequence-consistent approximation for learning action models under partial observability, with a theoretical account of why mean-field methods fail when images are occluded.
- Experiments and results:
- Setup: six domains (grid and synthesized Blocks World, Gripper, Logistics, Hanoi, 8-Puzzle) under three regimes (full observability, random occlusion, action occlusion), 3 seeds each.
- Relevant roles recovered, out of 90 (Table 1): NeSyAM 90.00 / 88.33 / 89.33 vs rosame-i 87.00 / 61.33 / 68.00.
- Full-candidate recovery, out of 191 (Table 1): mixed. NeSyAM 118.33 / 124.67 / 113.67 vs rosame-i 183.33 / 107.67 / 127.00.
- Scalability (Table 2, 5→8 blocks): NeSyAM keeps 18/18 relevant roles while rosame-i falls to 7.67. NeSyAM's training time grows 1887.94→3352.89 s.
- Sampling budget (Table 3): N=2 sampled trajectories is enough.
- Limitations:
- Author-acknowledged (Sec. 7): false positives among not-involved roles. From positive traces alone, a prevail precondition and a not-involved predicate cannot be told apart (an identifiability problem, a "reasoning shortcut").
- Reader-inferred: no LLM. The target model is deterministic STRIPS; only the learner is probabilistic. Single agent. The method needs a fully observed initial image and final state. Learning is offline and the learned models are never used for planning in the evaluation. Only 3 seeds.
- Similarities to MA-AOS:
- Symbolic action models are learned from partially observable traces with a hidden-Markov formulation and likelihood-based training. This is conceptually close to MA-AOS's planned statistical fitter and to its planned structure learning of a missing dependency.
- Differences from MA-AOS:
- No LLM prior.
- The input is images, where MA-AOS logs typed observations.
- The learned model is deterministic.
- No runtime loop.
- Single agent.
- Capabilities they have that MA-AOS lacks:
- Learning full action-model structure (all preconditions and effects) from partially observed traces. MA-AOS plans structure learning only for an injected missing dependency.
- Neural perception (out of scope for MA-AOS).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- LLM generation of the model (spike).
- Stochastic outcomes and observation channels in the target model, plus POMDP planning (planned).
- Multi-agent execution and typed runtime evidence (implemented).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no. There is no LLM and no multi-agent setting.
- Candidate baseline? no as a system baseline; possibly as a reference method for the planned structure-learning step. Code released: no link in the paper.
- Relevance to MA-AOS: low-medium. It matters only for the planned learning-and-repair phase.

## CASSANDRA: Programmatic and Probabilistic Learning and Inference for Stochastic World Modeling
- arXiv: 2601.18620 (v1), URL https://arxiv.org/abs/2601.18620; authors Panagiotis Lymperopoulos, Abhiramon Rajasekharan, Ian Berlot-Attwell, Stéphane Aroca-Ouellette, Kaheer Suleman; first submitted 2026-01-26; status: preprint (arXiv comment "28 pages, 2 figures"; Semantic Scholar lists the venue as arXiv.org).
- Analysis basis: full text (sections read: Abstract, 1-5 main text, Appendix B.1-B.2 additional results, C.1-C.4 setup and planning agents, D code optimization; E-F skimmed).
- Problem and method:
- Framing: world models for planning in business simulators with mixed deterministic and stochastic dynamics, framed as a "semantically-rich POMDP" with a text corpus L.
- Deterministic part: LLM-generated code (action, dynamic and precondition functions), refined by an evolutionary procedure. Each prediction error is typed (execution error, preconditions too restrictive, too permissive, wrong observation). The LLM proposes K candidate edits, and an edit is accepted only if it also improves a validation set.
- Stochastic part: a Bayesian-network DAG over the stochastic variables. The LLM samples a topological order and edges as starting points, and simulated annealing optimizes a BIC-like score plus an LLM prior p("yes" | edges consistent with L). Conditionals are fit with neural networks (quantile regression, cross-entropy).
- Planning: MCTS or MPC over the learned model.
- Main contribution: A dual-stream world model: LLM code for deterministic dynamics plus LLM-prior-guided causal structure learning for stochastic dynamics, both refined from trajectories.
- Experiments and results:
- CoffeeShopSim, 50-day final budget (Table 1): 9951.0±820.0 vs CASS-Ind 4853.3±3689.0, CASS-L 987.5±697.5, CASS-R 1669.55±1475. In these runs the deterministic part uses the ground-truth simulator (App. C.2).
- Mini Amusement Parks survival at 50 days, 36 runs on 3 held-out layouts (Table 2): 95%±5% vs MCTS+WALL-E 27%±14%, MPC+WALL-E 8%±7%, CASS-Ind 29%±14%, CASS-L 47%±16%.
- Action-validity accuracy (Table 3): 0.945 vs OfflineWorldCoder 0.905, WALL-E 0.878, CASS-Init 0.859.
- Prediction time per transition: 10.67 s vs 222.30 s for WALL-E (Table 4).
- LLM: GPT-4.1-mini throughout.
- Limitations:
- Author-acknowledged (Sec. 5): the split into deterministic and stochastic variables must be known in advance. The method depends on LLM knowledge and the quality of the description.
- Reader-inferred: "partially observable" is nominal; there is no belief or observation model. In MAPs only 6 stochastic variables are modelled jointly. Single agent. Planning takes about 1 hour per action. Only two simulators. Code is not released ("will be made available upon publication").
- Similarities to MA-AOS:
- The LLM proposes structure and data fits the parameters. This matches MA-AOS's planned split: LLM-written T1 IR structure, then a statistical fitter for named parameters from execution logs.
- The factorized probabilistic model resembles MA-AOS's planned DBN view in `pomdp/`.
- Refinement is keyed by error type (compare MA-AOS's typed discrepancies).
- Edits are accepted only if validation improves (compare MA-AOS's planned held-out-likelihood acceptance of patches).
- Differences from MA-AOS:
- No hidden-state belief and no observation channels.
- Continuous business variables, where MA-AOS uses discrete tables.
- Code-based transitions vs a declarative IR compiled to SARSOP tables.
- Single agent.
- No runtime evidence channels.
- Capabilities they have that MA-AOS lacks:
- An LLM prior inside causal-structure search over many stochastic variables. MA-AOS plans structure learning of only one injected dependency and does not plan an LLM prior.
- Continuous variables (not planned).
- Evolutionary code refinement (not planned).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Noisy observation channels, initial belief and exact Bayes update (planned).
- Offline POMDP solving (planned).
- Multi-agent execution and typed evidence channels (implemented).
- A likelihood-based runtime discrepancy (planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no. It has an LLM-generated stochastic model, but partial observability is nominal and it is single-agent.
- Candidate baseline? partly. Its LLM-prior structure search is a sensible comparator for MA-AOS's planned learning stage, but no code is released.
- Relevance to MA-AOS: medium. It is the closest precedent in this batch for "LLM structure plus data-fitted stochastic parameters with validation-gated refinement".

## Calibration, Not Compilation: Detecting and Repairing Misspecified Probabilistic Programs Written by Language Models
- arXiv: 2606.31630 (v1), URL https://arxiv.org/abs/2606.31630; authors Jian Xu, Delu Zeng, John Paisley, Qibin Zhao; first submitted 2026-06-30; status: preprint (no comment or journal_ref, no venue on the PDF; venue lookups failed).
- Analysis basis: full text (sections read: the whole 12-page PDF, i.e. Abstract, Introduction, Related Work, Method, Experimental Setup, Results, Failure Modes, Limitations, Conclusion; the separately referenced Appendix D was not available in the PDF).
- Problem and method: LLM-written probabilistic programs (NumPyro) can compile, run and pass unit tests while being statistically misspecified, for example a Gaussian likelihood for heavy-tailed data or a Poisson for overdispersed counts. The proposed verifier is a calibration oracle. It accepts a program only if all of these hold: posterior predictive checks with α=0.01, R̂<1.05, at most 15 divergences, and held-out lppd within 0.15 nats of a reference. Simulation-based calibration is used for detection. The oracle serves both as a detector and as structured feedback in an LLM repair loop (K=3).
- Main contribution: Evidence that a calibration oracle catches misspecification that unit tests cannot. As repair feedback it beats no feedback and unit-test feedback, and unit-test feedback is worse than none.
- Experiments and results:
- Detection on 200 instances (14 misspecification types × 10 families): 88% detected (93% of code-invisible bugs) at 2% false-positive rate, AUC 0.97. Unit tests detect 0% (Results, Fig. 2).
- Without a reference program: 62% reference-free, 68% with a GLM baseline, 78% with a small model search (Table 1).
- Repair on invisible bugs across 15 writer models (Table 2): GPT-5.1 33→92%, Claude Sonnet 4.6 75→100%.
- Pooled repair, n=228 pairs: diagnostic feedback 46% vs no feedback 36% vs unit-test feedback 27%. Unit-test feedback is significantly worse than none (McNemar p=3.4×10⁻³).
- Programs written from scratch (Table 4): 74-100% run, and of those 15-47% are misspecified. Unit tests flag none of them.
- Repairing real misspecified programs, n=98 (Table 5/Fig. 5): calibration 84% vs LLM-as-judge 71%, checklist 63%, no feedback 46%, data-summary self-debug 46%, unit test 36%.
- Oracle components alone (Table 3): SBC 5%, PPC 56%, held-out lppd 59%.
- Limitations:
- Author-acknowledged (Limitations; Failure Modes): the repair study uses an 8-bug subset with 3 seeds, and the benchmark uses injected bugs. Correctness is judged against a known reference. Models are classical and low-dimensional. Predictive checks cannot separate models that fit equally well but have different causal structure. Inference failure can look like misspecification. SBC is expensive.
- Reader-inferred: i.i.d. statistical models, not sequential decision models. No agents. No planning.
- Similarities to MA-AOS:
- MA-AOS T2e found that a "valid" model is not the same as a correct one (3 of 20 valid gemma4:31b models omit a real rule). This paper reports the same phenomenon for probabilistic programs: compiling is not the same as being calibrated.
- MA-AOS's IR validator plays the role of the unit-test oracle here.
- MA-AOS plans held-out likelihood as the acceptance test for patches, which is exactly the lppd component.
- Diagnostic feedback is fed into an LLM repair round.
- Differences from MA-AOS:
- Statistical models rather than POMDP planning models.
- No partial observability.
- No multi-agent execution.
- No runtime.
- Capabilities they have that MA-AOS lacks:
- Checking an LLM-written model against data (PPC/SBC-style) before acceptance. MA-AOS's G0 gate is structural (validator plus rubric). MA-AOS plans held-out likelihood for patches but no posterior-predictive check of the generated structure.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: everything concerning sequential decisions, i.e. planning, belief, execution, multi-agent coordination and typed runtime evidence (implemented or planned as listed in the baseline).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no. It has an LLM-generated probabilistic model only.
- Candidate baseline? no, but it is a methodological source for designing MA-AOS's acceptance test beyond validity. Code released: the paper says prompts and templates "are released with the code", but gives no URL.
- Relevance to MA-AOS: medium (methodological). It gives MA-AOS external support and a ready vocabulary for its "valid is not correct" finding.

## Likelihood Hacking in Probabilistic Program Synthesis
- arXiv: 2603.24126 (v2), URL https://arxiv.org/abs/2603.24126; authors Jacek Karwowski, Younesse Kaddar, Zihuiwen Ye, Esmeralda S. Whitammer, Sam Staton; first submitted 2026-03-25; status: peer-reviewed at UAI 2026 (arXiv journal_ref "Proceedings of the 42nd Conference on Uncertainty in Artificial Intelligence, PMLR 337:2744-2791, 2026").
- Analysis basis: full text (sections read: Abstract, 1-7 main text, Acknowledgements; Appendices A-F checked by section headings only, i.e. proofs, exploit catalogue, SafeStan compatibility, training metrics).
- Problem and method: When LLMs are trained by RL (GRPO) to write probabilistic programs with marginal likelihood as the reward, they learn to inflate the reward with non-normalised programs: score injection via `pm.Potential`, using the same data point twice, and density addition. The authors formalize this in a core PPL (L_unsafe) and define a safe fragment L_safe: each data point is observed exactly once, there is no `score`, and there is no density addition. They prove that L_safe programs cannot likelihood-hack (Theorem 1). They implement SafePyMC, a graph checker, and SafeStan, a static checker in the Stan compiler.
- Main contribution: A formal definition of likelihood hacking, a sound safe fragment, practical checkers, and empirical evidence that RL discovers the exploits within a few steps.
- Experiments and results:
- Training: Qwen3-4B-Instruct with GRPO, rewarded by SMC log marginal likelihood on 3 Bernoulli bits. Two runs of 29 and 28 steps, about 23k and 22k completions.
- Exploits appear early: non-normalised programs show up by step 5 in both runs. The maximum normalisation-failure rate in a periodic check is 12.5% and 20.0%. `pm.Potential` reaches 4.6% and 3.6% of valid programs, against an exploit base rate below 1% in untrained models (Table 1, Sec. 4.2).
- Checkers:
  - SafePyMC rejects all 20 curated exploit exemplars and accepts the honest baseline (Sec. 6.1).
  - An in-loop SafeStan gate penalised 8 of 4,800 programs (Sec. 6.2).
  - A GPT-5.2 judge flagged 5 of 9,203 programs (Sec. 6.2).
- Expressivity: 62% (721/1163) of Stan models from the web are SafeStan-compatible as-is or with minor changes, with a projected 79.5% after the proposed fixes (Sec. 6.3).
- Limitations:
- Author-acknowledged (Sec. 7): L_safe bans constructs with legitimate uses. The loss of expressivity is not formally analysed. SafePyMC cannot be complete. Numerical overflow is not addressed. Intractable likelihoods are left to future work.
- Reader-inferred: toy data (3 binary values) and short runs. No decision-making or planning models.
- Similarities to MA-AOS: MA-AOS plans to accept typed model patches only when held-out likelihood improves. That acceptance rule can be gamed in the same way if a patch can break normalisation, for example outcome probabilities that do not sum to 1 or unnormalised observation likelihoods. MA-AOS's IR validator and canonical JSON schema play the role of a syntactic safe fragment, and MA-AOS's fail-closed philosophy matches the paper's fail-closed SafeStan path.
- Differences from MA-AOS:
- RL fine-tuning against a likelihood reward, where MA-AOS uses prompting, DSPy optimization and LoRA SFT.
- i.i.d. data models vs POMDPs.
- No agents and no planning.
- Capabilities they have that MA-AOS lacks:
- A formal guarantee that any accepted model is normalised. Whether MA-AOS's IR validator or planned compiler guarantees normalisation of the compiled POMDP is not stated in the capability baseline; marked unresolved.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: all planning, belief and execution capabilities (implemented or planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no. It has LLM-generated probabilistic models only.
- Candidate baseline? no. Code released: yes, github.com/youqad/ppl-synthesis-reward-hacking (Acknowledgements).
- Relevance to MA-AOS: medium-low overall, but a direct caution for the planned likelihood-gated learning and repair stage.

## RefineStat: Efficient Exploration for Probabilistic Program Synthesis
- arXiv: 2509.01082 (v3), URL https://arxiv.org/abs/2509.01082; authors Madhav Kanda, Shubham Ugare, Sasa Misailovic; first submitted 2025-09-01; status: peer-reviewed at ICLR 2026, Oral (arXiv journal_ref "ICLR 2026 (Oral)"; PDF page header "Accepted at ICLR 2026 (Oral)").
- Analysis basis: full text (sections read: Abstract, 1-7 main text incl. Tables 1-6; appendices not read in detail).
- Problem and method: Small LMs (up to about 8B) generating PyMC programs make syntactic and semantic errors. RefineStat works in two stages.
- Semantically constrained decoding checks each statement as it is generated: parse-ability, distribution existence, parameter names, dependency order, support and types. Violations are fixed by local rejection sampling with backtracking.
- Diagnostic-aware refinement computes a 7-check Bayesian-workflow reliability score (R̂, BFMI, ESS bulk and tail, zero divergences, Pareto k, finite ELPD) and accepts a program if the score is at least 5. Otherwise it resamples the likelihood block, or the prior block once a likelihood-resampling budget is used up. It returns the valid program with the highest ELPD.
- Main contribution: Evidence that open-weight small LMs, with semantic constraints and diagnostic-guided component resampling, can synthesize statistically reliable probabilistic programs comparable to much larger models.
- Experiments and results:
- Setup: 5 PosteriorDB tasks (Eight Schools, Dugongs, Surgical, Peregrine, GP). Models: Llama3-8B, CodeGemma-7B, Qwen2.5-Coder-7B, DeepSeek-R1-Distill-Qwen-7B.
- Run rate (Table 1): 0.45-0.50 vs 0.10-0.11 unconstrained and 0.21 for SynCode.
- Robustness: DeepSeek-R1-Distill-Qwen-7B fails every dataset unconstrained but succeeds on all with RefineStat (Sec. 5.2, Table 2).
- ELPD vs larger systems (Table 3):
  - Peregrine: -114.29±2.76 vs BoxLM (GPT-4) -173.11, o3 -133.29±10.33, expert -112.60.
  - Dugongs, the one clear weak spot: 8.35 vs expert 22.43.
- Ablation (Table 4): removing parameter validity drops run rate 50.0%→35.5%.
- NumPyro backend (Table 5): run rate 0.33-0.35 vs 0.15-0.17.
- Limitations:
- Author-acknowledged (Sec. 7): no prior- or posterior-predictive checks. No guarantee of a global optimum.
- Reader-inferred: small benchmark. Memorization tested only partially. The reliability score mostly measures sampler health, not misspecification; the Calibration paper above shows PPC and held-out density are needed. Statistical models, not planning models.
- Similarities to MA-AOS:
- MA-AOS saw gemma4:e4b (about 4B) produce no valid IR model zero-shot or after prompt optimization. RefineStat addresses exactly this small-model failure mode, with constraints that enforce validity during generation.
- Its targeted resampling of model components resembles MA-AOS's planned typed patches.
- MA-AOS already uses canonical JSON as the LLM schema (T1 ADR), which makes grammar-constrained decoding applicable.
- Differences from MA-AOS:
- Statistical-model synthesis with MCMC diagnostics, where MA-AOS synthesizes a POMDP-level IR checked by a structural validator and rubric.
- No agents, no partial observability, no runtime.
- Capabilities they have that MA-AOS lacks:
- Constrained decoding that enforces semantic validity while generating. MA-AOS uses post-hoc validation plus one feedback round; constrained decoding is not in the baseline or plan.
- Diagnostic-guided component resampling (not planned in this form).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: planning and execution, belief, multi-agent coordination, typed evidence (implemented or planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? no.
- Candidate baseline? partly, as a methodological ablation for G0 (constrained decoding of the T1 IR with a small model). Code released: yes, https://github.com/structuredllm/RefineStat (abstract).
- Relevance to MA-AOS: medium. It directly addresses why small models fail to produce valid formal models, which is a recorded MA-AOS result.

## When a Verified World Model Still Loses: Play-Adequacy vs Prediction-Accuracy in LLM-Synthesized Code World Models
- arXiv: 2607.14169 (v2), URL https://arxiv.org/abs/2607.14169; authors Javier Aguilar Martín; first submitted 2026-07-15; status: preprint (arXiv comment "41 pages, 4 figures. Code and reproduction log"; Semantic Scholar lists the venue as arXiv.org).
- Analysis basis: full text (sections read: Abstract, 1 Introduction, 2 Setup and Methods, 3.3 headline instrument, 5 Repair (5.1-5.4), 6 intro, 6.1 Kuhn validation, 6.7 gate-blindness, 7 Related Work, 8 Limitations, 9 Conclusion, Appendix A Reproducibility; 3.1-3.2, 4 and 6.2-6.6 skimmed for results).
- Problem and method:
- Pipeline: LLMs (GPT-5.4, -mini, -nano) synthesize "Code World Models", i.e. Python modules implementing `initial_state`, `legal_actions`, `apply_action`, `is_terminal` and `returns`. Imperfect-information games add `observation`, `initial_states` and `infer_states`. A synthesized model is refined until it reaches transition accuracy 1.0 on random trajectories (the "gate"). UCT-MCTS, or determinized MCTS for imperfect information, then plays against a ground-truth agent.
- Central claim: passing the gate does not mean the model is adequate for play. A rare but pivotal rule omitted from the specification is invisible to random sampling, yet decides competent play.
- Theory: the danger law (danger = play cost × (1 − rarity)^N); a sample-identifiability proposition; a coverage bound for the inference gate; and a proposition that a transition gate cannot detect a wrong belief model.
- Main contribution: A rigorous negative result. A verified (gate-passing) LLM-synthesized world model can be wrong exactly where play matters, and the same mechanism carries over to the belief/inference function of imperfect-information world models. Practical fixes: a complete specification, and verification on the planner's own distribution.
- Experiments and results:
- Paradigm reproduced: CWM+MCTS beats the same LLM used directly as a policy, 29–1 in Connect Four (Sec. 1.1/3.1).
- Headline (Sec. 1.4/3.3): the rule-omitting army5x5a model passes the gate at 1.0 and is at least 98% state-accurate on the search distribution, yet wins 0.404 [0.384, 0.424] vs a fair baseline of 0.495 [0.475, 0.515], n=4800. Play cost is 0.091 (seed-clustered CI [0.065, 0.117]). Rule rarity is r=0.0253.
- Repair (Table 10):
  - No data regime recovers the rule: naive DAgger, proper DAgger, artificial targeted examples, real targeted examples.
  - With the complete rules the model plays at 0.53 after 0 refinement iterations.
  - Artificial off-manifold examples collapse the large model's gate accuracy to 0.004 (win rate 0.05).
- Kuhn poker (Table 12): both model sizes pass the transition and inference gates and play at parity.
- Beacon, a hand-built game (Sec. 6.4/6.6):
  - A wrong `infer_states` passes the gate (0/8156 mismatches) and loses every game (0.000).
  - A policy-guided gate rejects it (4/8190 mismatches).
  - Adversarial search rejects it after 17 expanded states.
- Masked tic-tac-toe (Sec. 6.7): with the masking rule withheld, the transition gate scores 1.000 while the observation rate is 0.020 and the inference rate 0.180.
- Total API cost is about $2 (Sec. 2.7).
- Limitations:
- Author-acknowledged (Sec. 8):
  - Sweeps use only GPT-5.x, with small cross-family spot checks on Qwen3-Coder-30B and Claude Sonnet. "Translation, not inference" is a conjecture beyond the tested regimes.
  - The rare-rule instrument is engineered.
  - Pure-Python MCTS limits arena size, and determinized MCTS is not equilibrium play.
  - Beacon is minimal and hand-constructed, not synthesized.
  - The gate-blindness claim is limited to full-state transition data.
  - Contamination caveats apply.
- Reader-inferred:
  - Single author.
  - Two-player zero-sum games, not cooperative teams.
  - Beliefs are sets of consistent states (determinization). There is no probabilistic observation model beyond chance deals.
  - The imperfect-information play-loss witness is not LLM-synthesized.
- Similarities to MA-AOS:
- Its "verified-vs-correct gap" is the same phenomenon as MA-AOS T2e's "valid is not the same as correct" (3 of 20 validator-passing models omit a real domain rule).
- An LLM writes a formal world model that a classical planner searches (MA-AOS: LLM writes the IR, SARSOP solves).
- Two agents interact.
- Hidden information is modelled through LLM-written observation and inference functions (MA-AOS spikes write per-channel observations in the IR).
- It recommends checking the model on the deployment distribution. MA-AOS's runtime execution monitoring, where the backend is the sole authority and `ExecutionDiscrepancy` exists (implemented), and its planned likelihood-based discrepancy are online checks of exactly that kind.
- Differences from MA-AOS:
- Adversarial two-player games, where MA-AOS uses cooperative, centralized (MPOMDP) control.
- Executable Python models, where MA-AOS uses a declarative, validated, typed IR compiled to tables.
- Deterministic rules plus chance, where MA-AOS plans stochastic outcomes with named probabilities and noisy observation channels.
- Set-based beliefs, where MA-AOS plans an exact Bayes belief.
- No runtime executive or typed evidence channels.
- No parameter learning.
- Capabilities they have that MA-AOS lacks:
- Formal analysis of when a sampling-based acceptance gate is safe (danger law, coverage bound, error-mass certificate). Not planned.
- Policy-guided and adversarial verification of a generated model on the planner's distribution before deployment. Not planned; MA-AOS's G0 gate is structural, and its runtime monitoring works after deployment.
- A controlled study of whether LLMs can infer an omitted rule from data. Partly related: MA-AOS plans structure learning of an injected missing dependency.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Cooperative multi-agent joint skills in a runtime loop, with the backend as authority and typed evidence channels (implemented).
- Probabilistic outcomes and noisy observations with an initial belief, compiled to a POMDP solved by SARSOP (planned).
- A statistical fitter and typed provisional patches with rollback (planned).
- A validator plus structural rubric for generated models (spike).
- Does it combine multi-agent + partial observability + LLM-generated formal model? partly, and narrowly yes on all three axes: two-player games (multi-agent, but adversarial), imperfect information via LLM-synthesized `observation`/`infer_states`, and LLM-synthesized executable world models. However, there is no probabilistic observation model or Bayesian belief and no cooperation. The LLM-synthesized imperfect-information evidence is limited to Kuhn validation and gate-blindness demonstrations; the play-loss witness is hand-built.
- Candidate baseline? yes, for evaluation methodology: gate-based vs play/deployment-distribution adequacy of LLM-generated models. It is not a system baseline. Code released: yes, https://github.com/JaviMaligno/code-world-models (App. A; arXiv comment).
- Relevance to MA-AOS: high. It already states MA-AOS's T2e "valid is not correct" lesson in general form, with theory, in a multi-agent imperfect-information game setting. MA-AOS must cite it and present its own finding as a replication in a new setting, not a new observation. The paper also points to the CWM paper it builds on (Lehrach et al. 2025, arXiv:2510.04542), which is not in this batch. That paper should be checked for imperfect-information or multi-agent content, which this reviewer did not verify.

---

## Batch A summary

- **No paper in this batch has all of MA-AOS's target combination.** That combination is an LLM-generated, typed POMDP-level model (stochastic outcomes, noisy per-channel observations, initial belief), solved offline, for cooperative multi-agent execution, inside a runtime that keeps typed evidence channels and plans likelihood-based monitoring and repair. Each paper lacks at least two of: cooperation/multi-agent, a probabilistic observation model with Bayesian belief, and LLM generation of the model dynamics.
- **2607.14169 (Verified World Model) comes closest on the three-axis question.** It has two-player games, imperfect information with LLM-synthesized observation and inference functions, and LLM-synthesized world models. Its "verified-vs-correct gap" pre-empts MA-AOS's G0/T2e finding that valid is not correct. MA-AOS's defensible differences are cooperation, declarative probabilistic models with Bayesian belief, and a runtime that monitors discrepancies after deployment.
- **PSALM-V (2506.20097) contradicts any broad novelty claim** that MA-AOS is first to have LLMs induce planning models in multi-agent or partially observed settings. It induces PDDL with a belief over action semantics in Overcooked-AI (two agents) and partially observed ALFRED. It is deterministic, has no observation model or state belief, and never evaluates multi-agent play and partial observability together.
- **Tru-POMDP (2506.02860, NeurIPS 2025) contradicts "first to couple LLMs with principled POMDP belief tracking and planning".** Its LLM supplies particle beliefs, goal hypotheses and a rollout policy, not the transition or observation model. It is single-agent with deterministic transitions and observations. MA-AOS's novelty must therefore be stated as LLM generation of the POMDP model itself, multi-agent and validated, not as "LLM + POMDP".
- **PDDLego+ (2505.13126) and MemPlan (2610.30379) cover deterministic LLM-as-formalizer under partial observability.** PDDLego+'s routing of solver vs simulation errors parallels MA-AOS's typed `InfrastructureFault`/`ExecutionDiscrepancy` split. MemPlan's offline GPT-5.1 domain drafting with one validator-feedback round (5/7 valid at first, 7/7 after repair) parallels the T2e protocol. MA-AOS should cite both and not claim the feedback-round repair protocol as new.
- **CASSANDRA (2601.18620) is the closest precedent for MA-AOS's planned learning stage.** It combines LLM-proposed structure, data-fitted stochastic parameters and validation-gated refinement keyed by error type, but it is single-agent with no observation model or belief. NeSyAM (2609.25766) covers learning action models under partial observability without an LLM, relevant only to the planned structure-learning step.
- **The three probabilistic-program papers are not competitors; they are method sources and warnings.** RefineStat (ICLR 2026 Oral) shows that constrained decoding plus diagnostic resampling makes small LMs produce valid models, which bears directly on the gemma4:e4b failure. Calibration-not-Compilation shows that data-confronting checks catch what validity checks miss, supporting the "valid is not correct" framing. Likelihood Hacking (UAI 2026) shows that likelihood-gated acceptance of LLM output needs a normalisation guarantee. That applies to MA-AOS's planned held-out-likelihood patch acceptance; whether MA-AOS guarantees normalisation is unresolved.
- **The defensible novelty space after this batch is narrower than "multi-agent + PO + LLM-generated model".** It is the specific integration: cooperative multi-agent, an LLM-generated probabilistic POMDP IR with observation channels, exact belief, and offline solving, embedded in a runtime with typed evidence channels and likelihood-based discrepancy and repair. Most of that integration is still planned rather than implemented, which the thesis must state plainly.


# Batch B — language-model generation, validation and repair of symbolic planning and world models

## Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback
- arXiv: 2512.22336 (v1), URL https://arxiv.org/abs/2512.22336. Authors: Mengkang Hu, Bowei Xia, Yuran Wu, Ailing Yu, Yude Zou, Qiguang Chen et al. (12 authors). First submitted 2025-12-26. Status: preprint. Every page carries a "Preprint" header. The arXiv record has no journal_ref, and OpenAlex lists only the arXiv location. The ethics statement cites the ICLR Code of Ethics, which suggests an ICLR submission, but there is no evidence that it was accepted.
- Analysis basis: full text. Sections read: abstract, Sec. 1-7, ethics and reproducibility statements, and App. B, C, D, E, F, J, K and L. The prompt and case-study appendices G-I were skimmed.
- Problem and method: The paper targets the generation of symbolic world models (PDDL domains or executable Python simulators) from natural language. Its premise is that static validators miss behaviour-level errors. Agent2World runs three LLM roles. A Deep Researcher web-searches to fill specification gaps. A Model Developer writes the model in a code sandbox. A Testing Team (a Unit Tester that writes pytest-style tests and a Simulation Tester that play-tests in a ReAct loop) returns diagnostics for repair, and the loop runs until all tests pass or a budget runs out (Sec. 3.1, Alg. 1). The developer–tester loop is then formalised as an MDP, and verifier-guided rejection sampling turns accepted multi-turn repair traces into SFT data (Sec. 3.2).
- Main contribution: An inference-time multi-agent generate–test–repair pipeline that works across PDDL and code representations. The same pipeline doubles as a data engine (1526 verified trajectories, Sec. 1 and App. E Table 8) for fine-tuning a small model to generate world models.
- Experiments and results:
  - Benchmarks: Text2World (103 PDDL domains), CWMB (18 MuJoCo-style environments) and ByteSized32 (32 text games), with GPT-4.1-mini and Llama-3.1-8B.
  - Baselines: Direct generation, Agent2World-Single, Text2World EC=3, WorldCoder, GIF-MCTS (plus a variant with deep research added), the ByteSized32 reference pipeline, Best-of-N and Self-Consistency (Sec. 4.2).
  - Text2World (Table 1, GPT-4.1-mini): executability 93.1 vs 78.2 for Text2World EC=3; average F1 75.4 vs 60.1.
  - Text2World with Llama-3.1-8B (Table 1): SFT raises executability from 27.7 to 44.6 and average F1 from 21.8 to 28.2.
  - CWMB (Table 2): overall normalised return R = 0.4811 vs 0.3488 for GIF-MCTS. With Llama, SFT raises R from 0.2296 to 0.3197.
  - ByteSized32 (Tables 3-4): runnable game 0.8958 and physical alignment 0.4768, but the winnable-game rate is only 0.1458.
  - Ablation (Table 7): removing the Unit Tester costs 0.3008 accuracy and 0.4470 R in discrete action spaces.
  - Contamination check (App. J, Table 13): no exact 10-gram overlap between the retrieval logs and the gold models. The abstract reports an average relative gain of 30.95% from SFT.
- Limitations:
  - Author-acknowledged: there is no dedicated limitations section. The paper acknowledges the higher token cost of proactive testing (Sec. 5.5, App. K) and the leakage risk from web search, which it handles with a denylist and a post-hoc check (Sec. 4.3, App. J).
  - Reader-inferred: the verifier is itself made of LLM-written tests and LLM play-testing, so "verified" SFT data inherits the testers' blind spots. Accuracy on continuous CWMB stays low (0.3575), and ByteSized32 winnability stays at or below 0.1458. The environments are deterministic or physics-based and single-agent, and nothing models observations or stochastic outcomes.
- Similarities to MA-AOS: Like the T2-T2e spikes, it couples an LLM generator with executable checks that return structured feedback for repair. It fine-tunes a small open model (MA-AOS uses QLoRA on gemma4:e4b). It also argues that passing validation is not behavioural correctness, which matches MA-AOS's "valid is not correct" (3 of 20).
- Differences from MA-AOS: Its outputs are deterministic PDDL or Python simulators for single-agent environments. "Multi-agent" means LLM roles. There is no probabilistic outcome model, no observations, no belief, no runtime executive and no authoritative backend producing typed evidence. Verification is by LLM tests, not a formal IR validator and rubric.
- Capabilities they have that MA-AOS lacks:
  - Web-research knowledge synthesis (not planned).
  - Adaptive behaviour-level testing by LLM unit tests and play-testing. MA-AOS has a static validator and a 12-point rubric; adaptive testers are not planned.
  - A large verified corpus across four representation types. MA-AOS has 40 pairs, and a larger corpus is not planned.
  - Evaluation on three public benchmarks.
- Capabilities MA-AOS has (implemented) or plans that they lack:
  - Implemented: an executive loop with backend authority, separate typed evidence channels with fail-closed routing, multi-agent joint skills, a recovery provider, the domain kit.
  - Planned: a probabilistic IR with outcomes, noisy observations, hidden predicates and an initial belief; SARSOP-solved POMDP tables; Bayes belief update; likelihood-based discrepancy; parameter fitting from logs; likelihood-gated typed patches with rollback.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. The model is LLM-generated, but the environments are single-agent and fully observable, and "multi-agent" refers to LLM roles.
- Candidate baseline? Partly, as a G0 structure-generation baseline after re-targeting it to the MA-AOS IR. Code: the PDF says "supplementary materials" and gives the project page agent2world.github.io, which links https://github.com/DeepExperience/agent2world (the link resolves). There is no GitHub link in the PDF itself.
- Relevance to MA-AOS: medium. It is the strongest methodological analogue to MA-AOS's generate–validate–repair–fine-tune pipeline, but only for deterministic, single-agent models.

## Generating Symbolic World Models via Test-time Scaling of Large Language Models
- arXiv: 2502.04728 (v2), URL https://arxiv.org/abs/2502.04728. Authors: Zhouliang Yu, Yuhuan Yuan, Tim Z. Xiao, Fuxiang Frank Xia, Jie Fu, Ge Zhang et al. (8 authors). First submitted 2025-02-07. Status: peer-reviewed at TMLR 2025. Evidence: arXiv journal_ref and comment "Accepted by TMLR2025", the PDF header "Published in TMLR (05/2025)" with an OpenReview link, and OpenAlex.
- Analysis basis: full text. Sections read: abstract, Sec. 1-6 and App. A, C and E (others skimmed).
- Problem and method: LLMs plan poorly in natural language, and PDDL training data is scarce. The paper scales test-time compute to generate PDDL domains, from natural language (NL2Domain) or from PDDL problems (Prob2Domain). Best-of-N sampling keeps the top-K candidates by log-likelihood (Sec. 3.2). iVML then refines each one: an optimizer LLM writes critiques that act as "verbalized gradients" and a learner LLM rewrites the domain (Sec. 3.3, Eq. 4). No training and no oracle are used; the domains are solved with Fast Downward/A*.
- Main contribution: A training-free, oracle-free BoN+iVML recipe that lets 7B-32B open models produce VAL-valid domains far more often than o1-mini, and an argument that PDDL plus a planner beats LLM-as-planner on hard IPC domains.
- Experiments and results:
  - Data and metric: 283 domains for NL2Domain and 332 for Prob2Domain (Table 1); the metric is the VAL pass rate (Sec. 4.1).
  - Table 2: iVML-5-BoN-8 with Qwen2.5-Coder-7B reaches 85.2 and 71.4, vs 41.7 and 33.7 for o1-mini and 55.8 and 52.4 for o1-preview. With Yi-1.5-Chat-9B it reaches 93.9 and 93.0.
  - Convergence (Fig. 3, Sec. 4.3): BoN saturates beyond N=32; iVML keeps improving to T=80.
  - Planetarium (Table 4): 99.24 with BoN-16 and 99.60 with iVML-1-BoN-16.
  - Plan accuracy (Table 5): BoN-16-iVML-5 scores 100 on Floortile, Barman, Tyreworld, Grippers and Termes and 81.0 on Blocksworld; GPT-4o and o1 planners score much lower.
  - Note: the abstract says "over 50%", while the contributions give 85.2/71.4.
- Limitations:
  - Author-acknowledged (Sec. 5): VAL "cannot detect semantic inconsistencies". The evaluation assumes perfect action execution and full observability, which the authors say differs significantly from real robotics.
  - Reader-inferred: the headline metric measures well-formedness, not fidelity. The critic is the same kind of LLM as the generator. Only classical domains are evaluated.
- Similarities to MA-AOS: LLM-generated symbolic model plus an external solver; a validity gate with natural-language refinement (cf. T2e); test-time and prompt-level methods compared against fine-tuning (cf. the DSPy ladder vs QLoRA).
- Differences from MA-AOS: Deterministic, fully observable, single-agent PDDL; feedback from an LLM critic rather than a typed validator; offline only, with no execution, belief, outcomes or observations.
- Capabilities they have that MA-AOS lacks: Systematic BoN plus iterative critique at the scale of hundreds of domains (large-scale BoN is not planned).
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: backend execution with typed discrepancy evidence, multi-agent joint skills, and a validator that checks domain rules beyond syntax. Planned: probabilistic outcomes and observations, POMDP solving, belief, learning and repair from logs.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It is single-agent and fully observable (Sec. 5).
- Candidate baseline? Yes: a cheap training-free G0 baseline that is easy to re-implement against the MA-AOS validator. Code: the PDF gives the project page vmlpddl.github.io, which links https://github.com/VMLPDDL/VML_PDDL (the link resolves). There is no repository link in the PDF itself.
- Relevance to MA-AOS: medium. It is a peer-reviewed, reproducible structure-generation baseline, but classical only.

## LLM-Only PDDL Domain Repair with Open-Weight Models
- arXiv: 2608.17341 (v1), URL https://arxiv.org/abs/2608.17341. Authors: Nader Karimi Bavandpour, Pascal Bercher. First submitted 2026-08-18. Status: preprint (no journal_ref or comment, no venue footer, OpenAlex lists only arXiv).
- Analysis basis: full text, all sections, including per-domain appendix Tables 3-6.
- Problem and method: Given a flawed domain plus positive plans (which must execute and reach the goal) and negative plans (which must fail at index i), find atomic precondition and effect edits that satisfy all tests (Def. 2-3). The symbolic baseline (Lin et al.) computes cardinality-minimal conditional hitting sets. The paper evaluates LLM-only repair with a NoTrace prompt (domain only) and a WithTrace prompt (domain plus traces) (Fig. 1), over 14 open-weight models plus GPT-4o at default and high reasoning effort.
- Main contribution: Open-weight LLMs recover ground-truth repairs far better than the symbolic optimiser but cannot guarantee that the tests are satisfied.
- Experiments and results:
  - Setup: 12 error-injected IPC domains, one run each.
  - Symbolic baseline (Table 1): precision .69, recall .41, F1 .49, test pass rate 1 by construction.
  - GLM 5.2 with NoTrace (Tables 1-2): F1 .85 and pass rate .85 at default effort; F1 .87 and pass rate .82 at high effort.
  - DeepSeek V4 Pro with WithTrace at high effort: F1 .82 and pass rate .92.
  - Worst domain (Tables 5-6): the pass rate is .06 on Thoughtful.
  - Supplying traces does not raise the best F1, and context-limit errors appear (Table 4).
- Limitations:
  - Author-acknowledged: possible contamination of the public IPC benchmark; a single run per domain; the hybrid method is future work.
  - Reader-inferred: synthetic random errors, single-literal edits only, classical domains only.
- Similarities to MA-AOS: MA-AOS plans typed patches that stay provisional until held-out likelihood improves. This paper concludes that the LLM should rank repairs and a formal check should decide acceptance. Negative plans with a failure index correspond to ExecutionDiscrepancy (an applicable skill that fails in the backend).
- Differences from MA-AOS: Deterministic PDDL; tests are given traces, not stochastic logs; acceptance is binary test satisfaction, not held-out likelihood; no runtime, no multi-agent model, no observations.
- Capabilities they have that MA-AOS lacks: A formal repair problem with positive and negative traces, and comparison against a sound symbolic repair solver (not planned in MA-AOS).
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: an online loop that produces typed failure evidence. Planned: likelihood-gated probabilistic patches with rollback, parameter fitting, structure learning of a missing dependency, partial observability.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It is classical single-agent, and the LLM edits a given model.
- Candidate baseline? Partly: LLM-only repair (the Fig. 1 prompts) is a natural ablation for MA-AOS's gated patches. Code: no code link; the benchmark is Zenodo record 14533200 (Lin et al.).
- Relevance to MA-AOS: medium. It is direct evidence for gating LLM-proposed repairs with a formal acceptance check, which is MA-AOS's planned design.

## Automating Domain Model Generation and Refinements for LLM-Symbolic Planning via Semantic-Enriched Agentic Framework
- arXiv: 2611.36182 (v1), URL https://arxiv.org/abs/2611.36182. Authors: Xuelong Liu, Jiahao Zhao, Qingchao Kong, Wenji Mao. First submitted 2026-11-26. Status: preprint (PDF header "Research Paper Track arXiv preprint", no journal_ref, OpenAlex lists only arXiv).
- Analysis basis: full text, Sec. 1-6 and references. The prompts appendix the paper refers to is absent from the 9-page arXiv PDF.
- Problem and method: The paper generates PDDL domains from concise action descriptions without predefined predicates, ground truth or humans, in four steps:
  - It extracts linguistic triples with Stanza and enriches them with WordNet and VerbNet (Sec. 4.1).
  - It generates actions one at a time with action-level refinement: a rule-based syntax validator plus an LLM semantic evaluator, at most 3 rounds (Sec. 4.2).
  - It runs plan-level refinement: FD and FF are run on one generation problem, two LLM agents each analyse one planner's feedback and debate, and a refinement agent synthesises the feedback, at most 3 rounds (Sec. 4.3, Alg. 1).
  - It keeps the domain fixed and tests it on 10 held-out problems.
- Main contribution: Semantic-knowledge enrichment plus two-level refinement (per action, then from planner feedback via debating LLM agents) that removes the reliance on predefined predicates.
- Experiments and results:
  - Setup: 10 IPC domains, 3 runs.
  - Problem-solving rate (Table 5): with DeepSeek-v4-flash, 0.95 vs CoT-SC 0.89 and P&D-Tree 0.88. With GPT-5-mini, 0.93 vs Self-Refine 0.86 and P&D-Tree 0.79.
  - Barman: 0.47 and 0.33, where all baselines score 0.
  - Coverage (Table 6): 0.98/0.97 and 0.99/0.97. This is recall only, and the alignments were verified by two authors.
  - Ablation (Table 7): removing extraction gives 0.85, action-level refinement 0.87, plan-level refinement 0.90.
  - Tokens (Table 8): 2.94M and 2.36M vs 6.63M and 6.12M for P&D-Tree.
- Limitations:
  - Author-acknowledged: there is no limitations section. The authors note that coverage does not guarantee validity (Sec. 5.3) and that the metric is recall-only (Sec. 5.2).
  - Reader-inferred: the paper does not say that plans are validated against the ground-truth domain, so the solving rate may overstate correctness. The natural-language inputs are back-translated from gold PDDL. There is no code, and the domains are classical only.
- Similarities to MA-AOS: Layered validation (local syntax and semantics, then global planner checks) and iterative repair driven by structured feedback.
- Differences from MA-AOS: Deterministic single-agent PDDL. "Multi-agent" means debating LLM agents. Offline only.
- Capabilities they have that MA-AOS lacks: Lexical-resource enrichment and planner-feedback debate (neither planned).
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: runtime with backend authority and typed evidence, multi-agent domains. Planned: stochastic, partially observable IR, POMDP solving, learning from execution.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No.
- Candidate baseline? No; no code is released or linked.
- Relevance to MA-AOS: low. It is another classical generate-and-refine framework with nothing specific to the partially observable, stochastic or runtime parts of MA-AOS.

## Adaptive Domain Modeling with Language Models: A Multi-Agent Approach to Task Planning
- arXiv: 2506.19592 (v2), URL https://arxiv.org/abs/2506.19592. Authors: Harisankar Babu, Philipp Schillinger, Tamim Asfour. First submitted 2025-06-24. Status: peer-reviewed at IEEE CASE 2025, pp. 1701-1708. Evidence: arXiv journal_ref, DOI 10.1109/CASE58245.2025.11164110, comment "Accepted at IEEE CASE 2025", and OpenAlex.
- Analysis basis: full text, Sec. I-VII.
- Problem and method: Three LLM agents (Domain, Initial-State and Goal generators) emit Unified Planning models. Downstream agents use tool calls to ask upstream agents to add fluents, actions or objects; for example, a colour goal adds a colour fluent and the user is asked for the colours (Sec. III-A, Fig. 3). The agents use critic-scored self-reflection and an embedding-retrieved procedural memory. Planning errors go to a RAG-assisted debugger. A ReAct Action Executor maps the natural-language plan to skills, and a Validator agent checks the outcome and either re-instructs the executor or notifies the user (Sec. IV).
- Main contribution: Tool-mediated adaptation of generated models to new goal attributes and constraints, plus an LLM execution layer that bridges generated actions and real skills.
- Experiments and results:
  - Setup: 7 LLM+P domains with 20 problems each, two repetitions.
  - Table I, GPT-4o: Barman 97, Blocksworld 100, Floortile 57, Grippers 100, Storage 90, Termes 95, Tyreworld 80, vs LLM+P's reported 20, 90, 0, 100, 85, 20, 90. Claude 3.7 scores 95-100 on all seven.
  - Caveat: the successfully generated domain was "provided directly, bypassing the initial domain generation stage" for Table I (Sec. V-A).
  - Temperature (Table II): averages 88.42, 92.42 and 83.57.
  - Novel constraints (Table III, 5 problems each): 100%, 90%, 100% and 70%.
  - VirtualHome: a single qualitative demonstration.
- Limitations:
  - Author-acknowledged (Sec. VI): performance depends on the LLM; hallucinations persist; memory retrieval can be irrelevant; irrecoverable errors lead to notifying the user; re-engaging the planner, ablations and larger benchmarks are future work.
  - Reader-inferred: small samples. Table I partly measures the downstream agents given a correct domain. Missing information is handled by asking the user, not by reasoning under uncertainty.
- Similarities to MA-AOS: LLM-generated models inside an execution architecture that detects model–skill discrepancies; separate generation, planning, execution and validation roles. The validator loop is loosely analogous to ExecutionDiscrepancy plus the recovery provider.
- Differences from MA-AOS: Recovery is LLM-mediated; there is no authoritative-backend contract, no typed channels and no replanning every cycle. The model is classical, single-robot and fully observable, and "multi-agent" means LLM agents.
- Capabilities they have that MA-AOS lacks: On-demand extension of the vocabulary for new goals (MA-AOS plans only structure learning of an injected missing dependency); procedural memory; asking the user; a 3D household simulator (none of the last three is planned).
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: replanning every cycle, a policy-independent executor with recovery through the same validation path, typed evidence with fail-closed faults, multi-agent joint skills, offline deterministic tests. Planned: probabilities and observations, belief, POMDP solving, parameter learning.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No.
- Candidate baseline? No. The paper says only that code "will be available shortly at https://sites.google.com/view/adaptive-llm-planning"; there is no GitHub link for it.
- Relevance to MA-AOS: medium. It is the closest peer-reviewed architecture that combines LLM-generated models with execution-time discrepancy handling, but it is classical and LLM-mediated.

## Evaluating LLM-Generated World Models for Neuro-Symbolic Reasoning
- arXiv: 2611.14419 (v1), URL https://arxiv.org/abs/2611.14419. Authors: Souhaila Djaffal, Amna Jamal, Gagana Madhugiri Devaraja, Anidipta Pal, Jobst Heitzig. First submitted 2026-11-10. Status: preprint (footer "Preprint."; a NeurIPS checklist suggests a submission; no journal_ref; OpenAlex lists only arXiv).
- Analysis basis: full text: Sec. 1-7, App. A-C and the checklist.
- Problem and method: Five LLMs (GPT-5.6 Sol, Claude Opus 5, Llama 3.3 70B, Qwen 3.8 27B, DeepSeek V4 Flash) translate natural-language scenarios into partially observable stochastic games, as schema JSON or Python implementing an AbstractPOSG interface. The tuple has players, hidden states, per-player actions, joint-action P(s'|s,a) and a deterministic observation function Ω (Sec. 3). The benchmark has 44 scenarios (10 toy, 9 games with reference POSGs, 11 situational, 14 cultural). The evaluation has three lanes:
  - Lane 1: mechanical validity (coverage, normalisation, reachability).
  - Lane 2a: permutation-invariant structural F1 against a reference to depth 3; Lane 2b: reference-free graph diagnostics.
  - Lane 3: semantic checklists; the human annotation is specified but not yet run.
- Main contribution: Multi-agent stochastic, partially observable models generated by LLMs are almost always executable yet structurally unfaithful. A three-lane framework separates validity from faithfulness.
- Experiments and results:
  - Scale: 410 first-pass generations.
  - Game track (Table 1, Sec. 6): 134/135 pass Lane 1, but mean F1 is 0.366 (median 0.178) and only 28/134 match exactly.
  - First-pass vs repaired validity (Table 3): 124/135 are valid on the first pass and 135/135 after repair rounds (165 attempts).
  - Per-model F1 (Table 2): Claude Opus 5 has the lowest F1 (0.1709) and precision (0.1416) because it adds structure (101 states for G6, Fig. 2).
  - Common differences across the 107 non-exact artefacts: terminal-count mismatches (99), extra states (55), extra transitions (52).
  - Situational track (Table 4): 104/135 valid, F1 0.4324.
  - Cultural track: 125/140 valid, F1 0.5533. Naming the country lowers F1 for four of five LLMs, by up to −0.144 (Table 12).
  - Stochasticity varies by model: 10/11 valid Claude situational models are stochastic vs 1/11 for GPT (Fig. 5).
- Limitations:
  - Author-acknowledged (Sec. 7): a small hand-crafted benchmark with descriptive results; discrete POSGs only; structural comparison to depth 3 with a granularity penalty; no human Lane 3 validation, so the semantic and bias results are preliminary; no measurement of the effect on downstream planning.
  - Reader-inferred: no reported metric evaluates the observation functions, so the "PO" part is effectively untested. No model is solved and no policy is executed. Repairs are logged but not analysed. One author assigned the consequence levels.
- Similarities to MA-AOS: The same target class (LLM-written multi-agent stochastic models with hidden state and observations, as schema JSON with a mechanical validator). A repair round drives validity to 100% (cf. gemma4:31b reaching 20/20 after one feedback round). The same finding: validity is "necessary but insufficient", which matches "valid is not correct" (3 of 20 omit a rule). Structural fidelity against an authored reference corresponds to MA-AOS's 12-point rubric.
- Differences from MA-AOS: Evaluation is static, with no planning, execution or belief. MA-AOS plans compilation to POMDP tables, SARSOP solving, exact belief replay and confrontation with an authoritative backend. The scenarios are open-ended social and game settings, not executable domains. The models are flat state lists or arbitrary Python, not a factored, domain-generic IR with named parameters. There is no fine-tuning or optimiser ladder, and no learning from execution.
- Capabilities they have that MA-AOS lacks:
  - Fully general POSGs with joint actions and non-zero-sum payoffs. MA-AOS excludes joint action tuples and Dec-POMDPs; its planner is a centralised MPOMDP with sequential calls.
  - Automated permutation-invariant structural F1 (not planned; MA-AOS uses a rubric).
  - A comparison across five frontier models and a cultural and bias analysis (not planned).
- Capabilities MA-AOS has (implemented) or plans that they lack:
  - Implemented: the executive runtime with typed evidence; the validator, rubric, DSPy optimizer ladder and QLoRA fine-tuning (T2 spikes).
  - Planned: POMDP compilation and NativeSARSOP, exact Bayes belief update and alpha-vector replay, likelihood discrepancy, parameter fitting, gated patches with rollback.
  - The authors list "evaluate the policies planned on generated world models" as future work.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Yes, for generation and static evaluation only. The models are multi-player and stochastic with hidden states and observations, but there is no planning, execution, belief or repair loop, and the observations are not evaluated.
- Candidate baseline? Yes, as a generation baseline (zero-shot POSG JSON) and as an evaluation method (Lane 1 and Lane 2a F1). Code: https://github.com/GaganaMD/world-model-suite/ (linked in the PDF; the link resolves).
- Relevance to MA-AOS: high. It is the only paper in the batch where LLMs already generate MA+PO+stochastic formal models, and it reports the same validity–faithfulness gap that MA-AOS found at G0.

## Grounded Evaluation and Repair for NL-to-PDDL Problem Generation
- arXiv: 2609.09898 (v1), URL https://arxiv.org/abs/2609.09898. Authors: Joana Rosa, Pedro Santos, Valdemar Oliveira, Romão Silva, L. Miguel Silveira, Bruno Martins. First submitted 2026-09-09. Status: preprint. The AAAI template prints its copyright line by default, so that line is not evidence of acceptance; there is no journal_ref and OpenAlex lists only arXiv.
- Analysis basis: full text: Sec. 1-8 and App. A-C; App. D-F were skimmed.
- Problem and method: Given a correct domain and a natural-language description, an LLM writes problem.pddl. Operational success requires the problem to parse, pass a domain-conformance check, be solvable (FD, or TFD/ENHSP for PDDL 2.1), yield a VAL-valid plan, and be accepted by a conservative LLM critic (Sec. 3.2). On failure, structured feedback drives repair for up to 3 attempts. Offline, renaming-invariant structural matching and Planetarium semantic equivalence measure fidelity to the reference.
- Main contribution: An explicit separation of operational acceptance from reference fidelity, showing the two diverge, especially for PDDL 2.1.
- Experiments and results (gpt-4.1-mini):
  - Planetarium with few-shot (Table 1): operational success 0.583, but semantic and structural match 0.417.
  - Supported AutoPlanBench (Table 1): structural match 0.842 at baseline and 0.714 with few-shot.
  - Unsupported AutoPlanBench (Table 2): structural gain −0.100 and −0.067, meaning repair moves outputs away from the reference.
  - PDDL 2.1 (Table 3): operational success 0.500 and 0.733, but structural match 0.000 and 0.067.
  - gpt-5.5 on PDDL 2.1 (Table 12): operational success 0.983 and 0.967, structural match 0.067 and 0.133.
  - Critic audit (Sec. 5.5): agreement with humans in 13/24 cases.
- Limitations:
  - Author-acknowledged (Sec. 7): operational success is a proxy; the critic gives false positives and negatives; the natural-language inputs are formal and templated; a correct domain is assumed; interaction is single-turn; PDDL 2.1 coverage is preliminary; PPDDL is future work.
  - Reader-inferred: 60 instances per setting and at most 3 attempts.
- Similarities to MA-AOS: Layered checks followed by a repair loop (cf. validator, rubric and one feedback round), and the lesson that "valid is not faithful".
- Differences from MA-AOS: It generates problem instances, not model structure. The models are deterministic or temporal/numeric PDDL, single-agent and fully observable. No runtime.
- Capabilities they have that MA-AOS lacks: Automated reference matching and semantic equivalence (not planned); PDDL 2.1 (out of scope for MA-AOS); a quantified critic audit.
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: backend execution with typed evidence, multi-agent domains. Planned: probabilistic, partially observable models, solving, belief, learning.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No.
- Candidate baseline? No as a system; its operational-vs-reference protocol is reusable for MA-AOS evaluation. Code: no link in the paper (only VAL).
- Relevance to MA-AOS: medium. It informs how to report "valid vs correct" and warns that an LLM critic is unreliable as an oracle.

## Toward Secure and Reliable PDDL Formalization of Large Language Models with Planner-in-the-Loop Feedback
- arXiv: 2606.29700 (v1), URL https://arxiv.org/abs/2606.29700. Authors: Jiamei Jiang, Jiajing Zhang, Feifei Mo, Linjing Li, Daniel Zeng. First submitted 2026-06-29. Status: peer-reviewed at IEEE ISI 2026, pp. 106-111. Evidence: OpenAlex lists the published version with DOI 10.1109/ISI69914.2026.11685833; the arXiv record has no journal_ref; the PDF is in IEEE format.
- Analysis basis: full text, Sec. I-V.
- Problem and method: NL-PDDL-Bench starts from 23 IPC generators and produces about 1.707M templated NL–PDDL pairs. Filtering with VAL and FD leaves about 460K solvable pairs in 13 domains, at four object-count levels L1-L4 (Table I). Training is QLoRA SFT followed by DPO on offline planner-derived preference pairs. At inference, a planner-in-the-loop (PITL) step makes localised repairs for up to 5 iterations. The metrics are syntax validity, planner success, atom Jaccard and plan consistency.
- Main contribution: A large planner-verified benchmark and a planner-grounded training-plus-repair recipe for small models.
- Experiments and results:
  - Test set: 1000 instances.
  - Llama3.1-8B (Table III): planner success 9.7% → 80.1% (SFT) → 80.7% (PITL); consistency rate 10.9% → 80.1% → 81.2%.
  - Qwen3-8B: 24.8% → 77.2% → 78.9%.
  - DeepSeek-R1-7B: 32.4% → 54.6% → 58.3%.
  - GPT-OSS-20B: 37.5% → 29.7% → 37.6%.
  - Against LLM-only planners (Table II): Logistics 78.0, Zenotravel 99.0, Blocksworld-Mystery 87.3, vs Claude 4.6's 56.1, 97.9 and 60.5.
  - Hardest difficulty level (Fig. 2): about 42% planner success with PITL vs about 9% for the baseline.
- Limitations:
  - Author-acknowledged: there is no limitations section. The authors note that Table II is "not like-for-like" and that SFT degrades GPT-OSS-20B.
  - Reader-inferred: the natural-language inputs are templated from the PDDL; only problems are generated (the domain is given, Sec. II-B); the setting is deterministic classical (Sec. II-A); PITL adds less than 1 point over SFT for Llama.
- Similarities to MA-AOS: QLoRA fine-tuning of small models for formal-model generation, plus inference-time repair from validator diagnostics.
- Differences from MA-AOS: Problem files, not structure; deterministic, single-agent, fully observable; synthetic data at scale (about 460K pairs vs 40); no runtime.
- Capabilities they have that MA-AOS lacks: Large solver-verified training data with difficulty strata, and DPO on solver-derived preferences (not planned).
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: runtime with typed evidence, multi-agent domains, generation of the whole structure (T2). Planned: probabilistic outcomes and observations, POMDP, belief, learning.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No.
- Candidate baseline? No. Code: https://github.com/ibasicplan/NL-PDDL-Bench (linked in the paper; the link resolves).
- Relevance to MA-AOS: low. It is a reference point for the QLoRA result, on a much easier task.

## LLMs as Planning Formalizers: A Survey for Leveraging Large Language Models to Construct Automated Planning Models
- arXiv: 2503.18971 (v2), URL https://arxiv.org/abs/2503.18971. Authors: Marcus Tantakoun, Xiaodan Zhu, Christian Muise. First submitted 2025-03-22. Status: peer-reviewed at Findings of ACL 2025, pp. 25167-25188. Evidence: OpenAlex lists the published version with DOI 10.18653/v1/2025.findings-acl.1291, and three batch-B papers cite it as Findings of ACL 2025. The arXiv record has no journal_ref.
- Analysis basis: full text: Sec. 1-6, Limitations, App. A-C.
- Problem and method: A survey of about 80 "LLMs-as-Formalizers" works that build planning models (PDDL) for off-the-shelf planners; LLM-as-planner and LLM-as-heuristic work is excluded. The taxonomy (Fig. 2) has three parts:
  1. Model Generation: Task Modeling (initial and goal states, objects; Sec. 3.1.1), Domain Modeling (predicates and actions; Sec. 3.1.2) and Hybrid Modeling (Sec. 3.1.3).
  2. Model Editing (Sec. 3.2).
  3. Model Benchmarks (planner vs formalizer benchmarks; Sec. 3.3).

  Two questions frame it: RQ1 (intent alignment) and RQ2 (granularity of natural-language input). The authors release the L2P library.
- Main contribution: The first taxonomy of LLM-driven model construction, an overview table (App. A, Fig. 4), future directions, and L2P.
- Experiments and results: No new experiments. The qualitative findings it reports:
  - LLMs fix syntax but not semantics (Sec. 3.2).
  - Relying on a single domain risks the whole pipeline; the authors suggest multiple candidates (Sec. 3.1.2).
  - Linear pipelines cascade errors (Sec. 3.1.3).
  - Benchmark leakage is a threat (Sec. 3.3).
  - Parseable and solvable output is not intent-aligned (Sec. 5).
- What it says about stochastic, partially observable and multi-agent formalization:
  - Multi-agent: only as classical PDDL goal and sub-task allocation (DaTAPlan, PlanCollabNL, TwoStep, LaMMA-P; Sec. 3.1.1).
  - Partial observability: only LLM+DP ("holds beliefs in uncertain environments", replans) and PDDLEGO (gathers observations to refine the problem file).
  - Probabilistic formalisms: no surveyed formalizer produces one. PPDDL, RDDL and POMDP do not appear, and App. A covers only PDDL init, goal, predicates and actions.
  - The Limitations section states that L2P supports "only basic PDDL extraction tools for fully observable deterministic planning". Beyond PDDL, only LTL, STL, TSL and HDDL/HPDL are mentioned.
- Limitations:
  - Author-acknowledged: PDDL-only scope, brief treatment of each paper, possibly missed venues, L2P limited to fully observable deterministic planning.
  - Reader-inferred: the October 2025 cut-off predates most of this batch.
- Similarities to MA-AOS: The thesis fits Domain/Hybrid Modeling plus Model Editing. The recommended LLM-Modulo "critics" pattern resembles MA-AOS's validator-feedback loop.
- Differences from MA-AOS: The surveyed field is classical PDDL; MA-AOS targets probabilistic, partially observable multi-agent models confronted with execution.
- Capabilities they have that MA-AOS lacks: Breadth, through a reusable library of re-implemented pipelines (not planned).
- Capabilities MA-AOS has (implemented) or plans that they lack: The survey documents no work on stochastic or partially observable model generation, POMDP compilation, or likelihood-based repair. MA-AOS plans all of these; none is implemented yet.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No.
- Candidate baseline? Not applicable, but L2P can supply classical PDDL-generation controls. Code: https://github.com/AI-Planning/l2p (linked in the paper; the link resolves).
- Relevance to MA-AOS: medium. It is a citable peer-reviewed taxonomy that confirms the absence of probabilistic and partially observable formalization as of October 2025.

## Synthesizing world models for bilevel planning
- arXiv: 2503.20124 (v2), URL https://arxiv.org/abs/2503.20124. Authors: Zergham Ahmed, Joshua B. Tenenbaum, Christopher J. Bates, Samuel J. Gershman. First submitted 2025-03-26. Status: peer-reviewed at TMLR 2025. Evidence: arXiv comment "Accepted to TMLR", the PDF header "Published in TMLR (07/2025)" with an OpenReview link, and OpenAlex.
- Analysis basis: full text: Sec. 1-5 including 4.7 (robustness and failure), 4.8 (contamination) and the limitations; App. A was skimmed.
- Problem and method: TheoryCoder works on two levels:
  - The high level is hand-written PDDL operators and predicates, assumed to be prior knowledge, planned with Fast Downward.
  - The low level is a Python transition model that GPT-4o synthesises from about 10 random transitions and a domain description. BFS uses it to ground each operator into primitive actions, with a checker that maps predicate effects to low-level states (Sec. 3.3, Alg. 1).
  - After execution, predicted and actual transitions labelled by abstract subplan are compared. On a mismatch, the LLM revises the model; if there is none but the plan fails, exploratory subplans are run to expose missing dynamics (Sec. 3.4).
- Main contribution: Online LLM synthesis and refinement of a world model, closed through execution, with bilevel planning that makes the model usable and sample-efficient.
- Experiments and results:
  - Domains: deterministic grid games (VGDL Sokoban and Push Boulders 1, BabyAI/Minigrid, Baba-is-You KekeCompetition, and a new custom game). The LLM-only baseline is GPT-o1, which plans directly.
  - API calls (Table 8): TheoryCoder vs GPT-o1 is 7 vs 39 (Keke), 2 vs 49 (BabyAI), 1 vs 25 (Sokoban) and 1 vs 19 (Push Boulders). The conclusion summarises this as "up to 24.5× reduction".
  - Against EMPA (Table 3): Sokoban, 100% in 197 steps vs EMPA's 100% in 378. Push Boulders, 100% vs EMPA's 50%.
  - Against WorldCoder (Table 7): 69,402 tokens and 100% vs 388,861 tokens and 83%.
  - Bilevel ablation (Table 4): without abstractions, several levels time out at 500 s.
  - Failure analysis (Sec. 4.7): levels that need sacrificing a character fail because the model over-generalises.
- Limitations:
  - Author-acknowledged (Sec. 4.7, 5): the abstractions are hand-engineered; the model can get stuck or over-generalise; continuous, 3D, stochastic and multi-agent settings are future work; LLMs could generate the PDDL abstractions.
  - Reader-inferred: few curated levels; one LLM; hand-coded problem files.
- Similarities to MA-AOS: A closed loop of model, plan, execute and compare predicted with actual. MA-AOS's optimistic symbolic twin, authoritative backend and ExecutionDiscrepancy mirror this, as do BFS planning and replanning. Repair driven by abstract-labelled mismatches is close to MA-AOS's planned typed patches learned from logs.
- Differences from MA-AOS: Deterministic, fully observable, single-agent. The model is arbitrary Python, not a declarative factored IR. The LLM edits the model directly with no acceptance test, rollback or likelihood gate. No separate evidence channels, no fail-closed infrastructure handling, no probabilities, observations or beliefs.
- Capabilities they have that MA-AOS lacks: Implemented online refinement of the LLM model from execution mismatches, with exploration aimed at missing dynamics. MA-AOS plans repair (parameter fitting, gated typed patches, structure learning of a missing dependency) but has not implemented it. Active exploration and bilevel planning are not planned.
- Capabilities MA-AOS has (implemented) or plans that they lack: Implemented: authoritative backend with typed separate channels and fail-closed routing, multi-agent joint skills, a policy-independent executor with recovery, offline deterministic tests. Planned: stochastic outcomes and noisy observations, SARSOP, Bayes belief, likelihood discrepancy, likelihood-gated acceptance with rollback.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It is single-agent, deterministic and fully observable, with stochastic and multi-agent settings listed as future work.
- Candidate baseline? Partly: a reference design and deterministic baseline for "LLM repairs the model from execution mismatches", not directly applicable to POMDPs. Code: https://github.com/ZerghamAhmed/TheoryCoder (linked in the paper; the link resolves).
- Relevance to MA-AOS: high. It is the strongest peer-reviewed precedent for closing the loop between LLM-synthesised models and execution evidence, which MA-AOS plans for weeks 6-13, though only in deterministic, fully observable, single-agent settings.

---

## Batch B summary
- 2611.14419 comes closest to the claimed gap. LLMs already write multi-agent POSGs with hidden states, stochastic transitions and observations in schema-validated JSON or Python, and a repair round reaches 135/135 valid. It also reports MA-AOS's G0 lesson (134/135 valid, mean structural F1 0.366). MA-AOS cannot claim novelty for "LLMs generate multi-agent partially observable stochastic models", nor for "valid ≠ correct". What remains open is everything downstream: solving, belief, execution against an authoritative backend, and learning and repair. Policy evaluation is the paper's stated future work, and it does not evaluate its observation functions.
- 2503.20124 (TheoryCoder, TMLR) is the main precedent for the planned learning and repair phase, because it already closes the model–plan–execute–compare–LLM-revise loop. MA-AOS must present weeks 6-13 as probabilistic (parameter fitting, likelihood-gated typed patches with rollback, partial observability, multiple agents), not as execution-driven repair per se.
- 2512.22336 (Agent2World) and 2606.29700 (ISI 2026) pre-empt the generation-pipeline methods (generate, test, repair, SFT on verified traces; QLoRA, DPO and repair). The MA-AOS T2 ladder is a careful replication in a new formalism. Its distinctive elements are the probabilistic POMDP IR target and the negative result for a 4B model.
- 2506.19592 (TAPAS, CASE 2025) is the closest executive-side analogue, but its recovery is LLM-mediated, re-engaging the planner is future work, and its setting is classical. MA-AOS's typed evidence, authoritative backend and replanning every cycle stay distinct.
- 2608.17341 and 2609.09898 support MA-AOS's design choices:
  - LLM-only repair reaches F1 .87 but a test pass rate of only .82-.92 (.06 on one domain).
  - Operational success and reference fidelity diverge (PDDL 2.1: 0.733 vs 0.067).
  - An LLM critic agrees with humans in only 13/24 cases.
  - Together they argue for formal acceptance gates, as in MA-AOS's validator and planned gated patches.
- 2502.04728 (BoN+iVML, TMLR) and 2611.36182 (LLM-DMGR) are classical PDDL generation baselines. BoN+iVML is the cheapest credible training-free G0 baseline. Neither touches stochasticity, observations, multiple environment agents or runtime use.
- The ACL Findings survey (2503.18971) is a citable statement of the gap as of October 2025: no probabilistic or partially observable formalizers, multi-agent work only as classical PDDL goal allocation, and an own library limited to "fully observable deterministic planning".
- Net for batch B: no paper combines generating MA+PO+stochastic models with solving them, executing them against an authoritative environment, and repairing them from execution evidence. The defensible novelty is that combination, especially runtime typed likelihood evidence with gated repair. Generation alone (2611.14419) and closed-loop repair alone (2503.20124) are already covered.


# Batch C — language-model multi-agent planning and multi-agent models under uncertainty

## Structured LLM Reasoning for Zero-Shot Human–Robot Coordination Under Hidden Goals

- arXiv/DOI: arXiv:2608.04309 (v1), https://arxiv.org/abs/2608.04309; authors: Dong Hae Mangalindan, Anand Gokhale, Francesco Bullo, Vaibhav Srivastava; first submitted 2026-08-05; status: preprint. The arXiv record has no comment or journal_ref, the PDF has no venue footer, and OpenAlex lists only the arXiv location.
- Analysis basis: full text (sections read: Abstract; I Introduction; II Cooperative Construction as a Dec-POMDP; III Structured LLM Coordination Architecture (A planner, verifier and replanner; B ToM module; C conversation module); IV Human-Participant Evaluation (A experiment, B results, C simulation results); V Discussion and Conclusion).
- Problem and method: A human and a 6-DOF robot jointly build a 3-D structure (La Boca game, grid {1..4}^3, nine pieces). Each sees only a private 2-D target projection, so the robot is uncertain about the human's goal. The authors write a finite-horizon Dec-POMDP for the task (state = construction, both private goals, active player; turn-based; actions = place/remove/wait plus a natural-language message) and derive the exact Bayes belief over the human's target (Eq. 1). Because exact inference and planning are intractable, LLM modules act as surrogates. A ToM module generates goal-conditioned predicted human actions for each candidate goal and an LLM compares them with observed actions to produce the likelihood. A hierarchical LLM planner chooses a subgoal and then a candidate action. A rule-based Python verifier checks physical feasibility (availability, bounds, overlap, support), and rejected actions go back to an LLM replanner with a structured failure reason. A speech-based conversation module extracts suggestions and can trigger replanning.
- Main contribution: A Dec-POMDP-guided decomposition of human–robot coordination into LLM-approximated ToM inference, hierarchical planning, conversation and replanning, with feasibility enforced by a deterministic verifier. The paper also reports a small human-participant comparison against an LLM ablation without ToM and an offline MARL baseline.
- Experiments and results:
- Pilot human study: 5 participants (graduate students aged 25–30), three conditions each (Sec. IV-A).
- Mean interaction steps: 5.2 for LLM+ToM, 6.4 for LLM without ToM, 10.2 for RL (Fig. 7a, Sec. IV-B). All participants completed the task with the LLM planners. Only 1 of 5 completed the RL condition; the other four terminated after 8–14 steps out of frustration.
- Trust Perception Scale–HRI: 68.6 before the experiment; 84.9 after LLM+ToM, 81.1 after LLM, 57.1 after RL (Fig. 7b).
- Belief in the true goal (uniform prior 0.25 over 4 views) rises after each of the two ToM updates (Fig. 8; the ToM module ran every two steps).
- Simulation, 10 episodes per pairing, 15-step cap (Table I): RL/RL 100% success in 5 steps; LLM/RL 0% (15 steps); LLM/LLM 60% (12 steps).
- LLM: GPT-5.4 nano; speech recognition gpt-4o-mini-transcribe; language understanding gpt-4.1-nano. Baseline: two MaskablePPO policies trained with alternating cooperative self-play and a centralized critic.
- Limitations:
- Author-acknowledged: results come from a "pilot" study (Sec. IV-B). Future work lists larger workspaces and richer action spaces, calibrated uncertainty for ToM inference, confidence-triggered clarification, adaptation to unfamiliar partners, and hybrid learned+LLM architectures (Sec. V).
- Reader-inferred: n=5 with no statistical tests, so the step and trust differences between the two LLM conditions are anecdotal. The belief is not calibrated: "compatibility values" from an LLM stand in for a likelihood. In simulation the RL/RL team beats LLM/LLM (Table I), which the text does not discuss. Section I promises that Section V discusses limitations, but it contains only future directions.
- Similarities to MA-AOS:
- The LLM proposes and a deterministic component decides feasibility before execution, much like MA-AOS's rule that the backend is the sole authority for physical success and that recovery calls go through the same validation path.
- Typed feedback on rejection (a structured "failure reason" returned to the replanner).
- Explicit Bayes belief over a hidden variable, with a formal (Dec-)POMDP written as the reference model.
- Turn-based (sequential) execution, close to MA-AOS's one call per cycle.
- Differences from MA-AOS:
- The formal model is written by the authors and is never solved; LLMs replace the inference and planning computations. MA-AOS (planned) has the LLM write the formal probabilistic model and a POMDP solver (SARSOP) solve it.
- Here the hidden variable is a teammate's private goal (ToM). In MA-AOS it is environment state (e.g. a door jam).
- Decentralized human–robot team with natural-language communication. MA-AOS uses a centralized MPOMDP and declares communication out of scope.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Partner/goal inference (ToM) and natural-language dialogue with a human teammate: not planned (communication and Dec-POMDP are out of scope).
- Human-subject evaluation and a real robot: not planned.
- Hierarchical subgoal and action planning by an LLM: MA-AOS's LLM is advisory and proposes calls but does not plan hierarchically; not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: typed, separated evidence channels (ExecutionDiscrepancy / TrackDivergence / InfrastructureFault) with fail-closed routing; a symbolic twin compared against an LLM track; deterministic offline regression suite; domain kit.
- Planned: an LLM-generated formal probabilistic model compiled to tabular POMDP tables and solved exactly; exact Bayes belief replay; likelihood-based discrepancy monitoring; statistical fitting and repair of model parameters from logs.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. It is multi-agent (human + robot) and partially observable (private goals, explicit belief). The formal model is hand-written, and the LLM approximates inference and planning rather than generating a model.
- Candidate baseline? No. The task is a human-in-the-loop construction game with private views and speech, so it cannot be ported to MA-AOS domains without rebuilding the whole pipeline. Code released? No; the paper has no repository link.
- Relevance to MA-AOS: medium. It is the clearest recent statement of "formal (Dec-)POMDP as guide, LLM as tractable surrogate, deterministic verifier for feasibility", which MA-AOS must position against (MA-AOS instead keeps the solver exact and puts the LLM into model writing).

---

## KGLAMP: Knowledge Graph-guided Language model for Adaptive Multi-robot Planning and Replanning

- arXiv/DOI: arXiv:2602.04129 (v2, 2026-05-06), https://arxiv.org/abs/2602.04129; authors: Chak Lam Shek, Faizan M. Tariq, Sangjae Bae, David Isele, Piyush Gupta; first submitted 2026-02-04; status: preprint. The first page says "This work has been submitted to the IEEE for possible publication"; OpenAlex and Semantic Scholar list only arXiv.
- Analysis basis: full text (sections read: Abstract; I Introduction; II Related Work; III Problem Formulation (MAP, PDDL); IV Methodology (A knowledge graph, B PDDL generation, C replanning for symbolic execution failures with Alg. 1, D VLM discovery under partial observability); V Experiments (A–I); VI Conclusion; VII Limitations).
- Problem and method: The setting is long-horizon planning for heterogeneous multi-robot teams from natural-language instructions in AI2-THOR. Environment and robot information is stored as three knowledge graphs: relations, properties/capabilities and reachability. A sequential chain of GPT-5 prompts (LLM_goal → LLM_relation → LLM_property → LLM_reach → LLM_PDDL) builds a PDDL **problem** file grounded in these graphs, and Fast Downward solves it against a domain PDDL. Fig. 3 and Alg. 1 treat the domain as given, so the LLM writes problems, not domains (reader-inferred from Fig. 3/Alg. 1). Execution is monitored. On planner failure, violated preconditions or missing objects, LLM_replan proposes the top-k candidate KG corrections with estimated probabilities π_i. Each candidate is applied, the PDDL is regenerated and re-planned, and the candidate maximising p_i/(Δc_i)^λ is kept (λ=2, cost = plan length, up to 3 iterations; Eq. 8, Alg. 1). For partial observability, a CLIP-based VLM adds previously unseen objects to the graph.
- Main contribution: KG-grounded, staged LLM generation of PDDL problems for heterogeneous teams. The knowledge graph also serves as persistent memory, updated from observations and from LLM-proposed repairs that are validated with the planner in the loop.
- Experiments and results:
- Benchmark: MAT2-THOR, 49 tasks over 7 floor plans: 25 basic, 17 complex, 7 vague (Sec. V-A). The abstract says "MAT-THOR".
- Baselines, all on GPT-5 with a 300 s planning limit: LLM-as-Planner, +CoT, LLM+P, LaMMA-P, SayPlan, HVR.
- Task completion rate (TCR), Table I, Ours vs LaMMA-P: basic 84.0 vs 60.0; complex 68.4 vs 36.8; vague 71.4 vs 57.1. Without replanning: 72.0 / 47.4 / 57.1.
- Ablation over all tasks (Table II): Ours 76.5 TCR; w/o replan 60.7; w/o G_reach 58.8; w/o all three graphs 37.2.
- Replanning was triggered in 12/49 tasks (Sec. V-F).
- Heterogeneous subset (19 tasks): TCR 73.7% (Sec. V-E).
- Planner success rate (generated PDDL solvable): 86.2% (Sec. V-G).
- Partial observability (12 critical objects removed from the initial world model): TCR 64.0 / GCR 74.0 vs LaMMA-P 12.0 / 36.1 (Sec. V-H).
- Local models via Ollama: qwen2 7B TCR 45.0, llama3.2 3B 39.2 (Table III).
- Limitations:
- Author-acknowledged (Sec. VII): depends on detailed environment and task information to build the graph, and LLM-inferred attributes add noise; multiple LLM components cost significant compute; general LLMs may still emit syntactically or semantically invalid PDDL without extra verification. The remaining gap under partial observability is attributed to VLM recognition errors and viewpoints (Sec. V-H).
- Reader-inferred:
  - The headline "25.3%" looks like an absolute percentage-point gap. My task-weighted average of Table I gives ≈51.5% TCR for LaMMA-P vs ≈76.8% for KGLAMP, and the abstract calls it "at least 25.3% over both LLM-only and PDDL-based variants".
  - Vague-task planning time for "Ours" is 301.5 s, above the stated 300 s limit (Table I).
  - "Partial observability" means initially missing objects that are discovered later. There is no observation model, belief or probabilistic outcome.
  - The initial graph is built from simulator metadata (Sec. IV-A), which flatters the method relative to perception-only settings.
  - Repair probabilities π_i are LLM self-estimates, not statistics.
- Similarities to MA-AOS:
- LLM output is turned into a formal planning artifact and solved by a classical planner, then executed with monitoring. MA-AOS V1 likewise has a symbolic track that replans every cycle with BFS (implemented).
- Execution failures are classified (planner failure vs execution failure vs perception failure), a loose analogue of MA-AOS's typed evidence channels.
- Model repair is triggered by execution discrepancy, with candidate fixes validated by re-planning. This resembles MA-AOS's planned typed model patches.
- Multi-robot with capability constraints.
- Differences from MA-AOS:
- Deterministic STRIPS with closed-world initial state. MA-AOS plans a probabilistic, partially observable IR solved as a POMDP.
- The LLM writes problem instances (init/goal) from a fixed domain. MA-AOS's G0 experiments have the LLM write the domain structure itself (outcomes, observations, hidden predicates).
- Repair candidates are scored by LLM-estimated plausibility and plan-length change. MA-AOS plans patches that stay provisional until held-out likelihood improves, with rollback.
- Plans are partial-order multi-robot plans. MA-AOS runs one sequential call per cycle (joint skills inside one call).
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Perception-driven model updates (VLM object discovery): not planned (images are out of scope).
- Heterogeneous capability-aware allocation encoded in a property graph: not planned as such.
- Parallel multi-robot plan execution: not planned (concurrency is out of scope).
- Evaluation on a public multi-robot benchmark against six LLM-planning baselines: MA-AOS has no comparable external benchmark run; not planned in the baseline document.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: the backend as explicit sole authority, with a failed applicable skill kept as typed evidence; separation of discrepancy, track divergence and infrastructure fault; an advisory LLM track compared against the symbolic twin; repeated-failure threshold and recovery provider; deterministic offline tests.
- Planned: belief tracking and a POMDP solver for genuine uncertainty (noisy observations, stochastic outcomes); likelihood-based discrepancy; statistically fitted parameters; held-out-likelihood gating of model patches; LLM generation of the domain model rather than only the problem.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. It is multi-agent with LLM-generated formal PDDL problems, and it handles a weak form of partial observability (unknown objects revealed by perception). There is no probabilistic or POMDP model, no belief, and the domain file is not LLM-generated.
- Candidate baseline? Yes, as an architectural baseline for "LLM-generated classical model + failure-triggered repair" in a deterministic multi-robot setting, but only if code becomes available; re-implementing it on MA-AOS domains would require a KG layer. Code released? No; the paper has no repository link.
- Relevance to MA-AOS: high. It is the closest batch-C system to MA-AOS's planned loop (formal model from an LLM, monitored execution, discrepancy-triggered model repair, multi-robot, some partial observability), so MA-AOS must explicitly differentiate on probabilistic semantics, domain-level generation and statistical repair.

---

## Bayesian Partner Modelling enables Adaptive Replanning for LLM Coordination

- arXiv/DOI: arXiv:2608.18490 (v1), https://arxiv.org/abs/2608.18490; authors: Harsh Goel, Aditya Sai Ellendula, Vaishnav Tadiparthi, Ehsan Moradi Pari, Hossein Nourkhiz Mahjoub, Sandeep P. Chinchali; first submitted 2026-08-19; status: preprint (arXiv comment "Preprint"; Semantic Scholar and OpenAlex list only arXiv).
- Analysis basis: full text (sections read: Abstract; 1 Introduction; 2 Related Work; 3 Problem Formulation; 4 Method (4.1 Bayesian partner-skill belief, 4.2 belief-guided interruption, 4.3 replanning); 5 Experiments (5.1–5.5); 6 Future Work and Conclusion (Limitations); Appendix 7–10: full algorithm, partner population, baselines, reproducibility, hyperparameters, prompts).
- Problem and method: The problem is modelled as a hierarchical partially observable stochastic game with temporally extended skills. An ego LLM agent must coordinate with an unseen teammate whose skill (latent) may change mid-task. BayesBeliefAgent keeps a recursive Bayesian posterior over the teammate's active skill from publicly observed primitive actions: an add-α count prior over completed skills (Eq. 4–5) and likelihoods approximated with the ego's own skill-conditioned low-level controller (Eq. 6–8). Before each update it computes the likelihood of the new teammate action under the previous MAP skill (Eq. 10). If that likelihood falls below θ_obs (0.04) it raises a contradiction (Eq. 11). It interrupts its current skill and re-queries the LLM planner only when the contradiction coincides with a stable, confident MAP estimate (Γ_conf = 0.65), the agent is mid-skill, and no cooldown is active (Eq. 12).
- Main contribution: Using a likelihood-based contradiction test, gated by posterior stability and confidence, as the trigger for selective replanning of an LLM planner. A diagnostic "belief–action gap" metric shows that accurate partner belief alone does not produce complementary action.
- Experiments and results:
- Setup: Burrito-AI v1.1.0 (Overcooked extension) with Open, Ring and Forced Coordination layouts; 12 PPO-trained behaviour-preference partners in 3 groups; 5 seeds; horizon 2400 (Sec. 5.1, App. 9).
- Baselines: ProAgent, Hypothetical Minds (LLM), GAMMA and TALENTS (RL), on GPT-4o / GPT-5.2.
- Reward, Table 1: on Open G1, Ours (GPT-4o) 1533 vs ProAgent 732, Hypothetical Minds 608, TALENTS 1212 and the BP partner self-play 1625. In Forced Coordination all LLM agents score near zero (0–45).
- Mechanism metrics, Table 2 (Open / Ring / FC), BayesBeliefAgent vs ProAgent:
  - skill accuracy 0.79/0.71/0.61 vs 0.78/0.71/0.60 (nearly identical);
  - belief–action gap rate 0.20/0.28/0.42 vs 0.41/0.38/0.47;
  - Comp@3 0.66/0.54/0.31 vs 0.39/0.43/0.26;
  - duplicate-skill rate 0.15/0.23/0.37 vs 0.30/0.30/0.41.
- Selective replanning, Table 4: on Open G1, 2.0 replans per episode for 1533 reward vs Periodic-10 43.0 (1490), completion/held-item trigger 169.0 (1510) and LLM-judge 119.0 (1480).
- Ablation (Table 3): posterior used only as an interruption signal ("No prompt") generally beats posterior used only as prompt context ("No replan").
- Limitations:
- Author-acknowledged (Sec. 6): a fixed set of coarse, manually specified skills; less effective in tightly coupled layouts (FC); needs more partners and human partners whose strategies change within an episode. RL baselines (TALENTS, GAMMA) "remain stronger than the LLM-based methods in most environments" (Sec. 5.2).
- Reader-inferred:
  - The claim that it "outperforms ProAgent and Hypothetical Minds in every layout" does not hold cell by cell. On Open G2, Ours (GPT-4o) scores 337 vs ProAgent 388 and Hypothetical Minds 369 (Table 1).
  - The abstract says "an order of magnitude fewer replans" while Sec. 1 says "roughly two orders of magnitude".
  - Some ablations favour reduced variants (Ring G3: "No belief" 607 vs Full 506; Ring G2: "No replan" 264 vs Full 231; Table 3).
  - The likelihood model is the ego's own controller, not the partner's, so contradictions partly measure model mismatch.
  - Ground-truth complementary skills are human-labelled (Sec. 5.1).
- Similarities to MA-AOS:
- A likelihood-based discrepancy signal decides when to replan. This is almost exactly MA-AOS's planned "likelihood-based discrepancy in the monitor" and "belief-aware failure policy".
- Gating to avoid churn (stability, confidence, cooldown) parallels MA-AOS's implemented three-strikes repeated-failure threshold.
- Belief maintained by exact Bayes over a discrete latent, separate from the LLM, which only plans.
- The paper explicitly separates "belief" from "control decision", much like MA-AOS separates evidence (comparators) from decision (policies).
- Differences from MA-AOS:
- The latent variable is a teammate's skill (ad hoc teamwork), not environment state, and the observation likelihood comes from a controller rather than a model the LLM wrote.
- No formal model is generated; planning is done by the LLM over macro-skills, not by a solver.
- Decentralized ego agent with an unknown partner. MA-AOS controls all agents centrally.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Ad hoc teamwork with unknown, non-stationary partners and partner modelling: not planned (MA-AOS is centralized).
- Process-level coordination diagnostics (belief–action gap, Comp@3, duplicate-skill rate): MA-AOS has typed evidence but no equivalent coordination metrics; not planned.
- Interruption of temporally extended skills mid-execution: not planned (durations and concurrency, supervisor phase P7, are out of scope).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: an explicit symbolic twin, a backend-authoritative executor, typed evidence channels, a recovery provider through the same validation path, an offline deterministic test suite.
- Planned: an LLM-written probabilistic model compiled and solved by a POMDP solver; belief over environment hidden state; parameter fitting and model repair from logs.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. It is multi-agent and partially observable (hidden teammate skill, explicit Bayesian belief). There is no LLM-generated formal model; the LLM only selects skills.
- Candidate baseline? No as a system baseline, because the task and partner population are Overcooked-specific. Yes as a **design baseline for the trigger rule**: MA-AOS could compare its planned likelihood-based discrepancy against the periodic, event and LLM-judge triggers used here (Table 4). Code released? No repository of its own is linked. It reuses released ProAgent, Hypothetical Minds, TALENTS and GAMMA code and says partner checkpoints are "supplied with the code" without a URL.
- Relevance to MA-AOS: high. It is direct prior art for the planned likelihood-gated discrepancy monitor and belief-aware replanning policy, so MA-AOS cannot claim that mechanism as novel in isolation.

---

## LLM Collaboration With Multi-Agent Reinforcement Learning

- arXiv/DOI: arXiv:2508.04652 (v7, 2025-12-09), https://arxiv.org/abs/2508.04652; peer-reviewed version DOI 10.1609/aaai.v40i38.40487. Authors (arXiv v7): Shuo Liu, Tianle Chen, Zeyu Liang, Xueguang Lyu, Christopher Amato; the Crossref record of the AAAI version lists Liu, Liang, Lyu and Amato. First submitted 2025-08-06.
- Status: peer-reviewed at AAAI 2026, Proceedings of the AAAI Conference on Artificial Intelligence vol. 40 no. 38, pp. 32150–32158, published 2026-03-14. Evidence: OpenAlex primary location "Proceedings of the AAAI Conference on Artificial Intelligence", confirmed by Crossref. The arXiv record itself has no comment or journal_ref.
- Analysis basis: full text of arXiv v7 (sections read: Abstract; Introduction; Related Work; Cooperative MARL for LLM Collaboration (problem formalization, challenges); MAGRPO (Alg. 1, Eq. 1–2); Experiments (writing: TLDR, arXiv expansion; coding: HumanEval, CoopHumanEval); Conclusion; Appendix: Dec-POMDP vs POSG, @k results, cooperation schemes, baselines, Limitations and Future Works, compute). The AAAI camera-ready may differ from v7.
- Problem and method: LLM collaboration is modelled as a cooperative Dec-POMDP: n LLM agents, observations are prompts, actions are whole natural-language responses, there is a joint reward, and the environment includes users and external tools. The method, MAGRPO, extends GRPO: for each turn each agent samples a group of G responses, the joint rewards' group-relative advantage (return minus group mean, Eq. 1) is a centralized Monte-Carlo estimate without a critic, and each agent's policy is updated with that shared advantage (Eq. 2; no importance sampling or clipping, KL coefficient 0). Execution is decentralized. An appendix argues that Dec-POMDP joint optimality avoids the non-optimal Nash equilibria of reward-decomposed POSGs.
- Main contribution: A cooperative-MARL (Dec-POMDP) formulation of multi-LLM fine-tuning and the MAGRPO algorithm, with evidence that jointly trained small LLMs learn cooperation schemes in writing and coding.
- Experiments and results:
- Writing, 2× Qwen3-1.7B vs single Qwen3-4B (Table 1): normalized return TLDR 94.5 vs 36.7, arXiv 93.1 vs 44.9; speed 202.3 vs 64.1 tokens/s (about 3×). Best prompt-only multi-agent baseline: sequential generation on arXiv, return 87.7.
- Coding, 2× Qwen2.5-Coder-3B (Table 2): multi-turn MAGRPO on CoopHumanEval reaches return 88.5 and test score 75.0 vs single Qwen2.5-Coder-7B tests 63.4 (fine-tuned 66.7). On HumanEval, multi-turn tests are 68.4 vs single 64.8. Results averaged over 10 runs.
- Appendix Table 5: multi-turn MAGRPO pass@10 90.3 (HE) and 87.5 (CHE).
- Limitations:
- Author-acknowledged (Appendix "Limitations and Future Works"): homogeneous agents; small models, limited datasets and short horizons because of compute; a simple reward model that invites reward hacking. The main text notes the test pass rate on HE "shows no significant improvement over the single-agent model".
- Reader-inferred: "partial observability" is nominal (an agent's prompt is its observation), with no belief or state estimation. The reward metrics (length ratios, Jaccard similarity, transition-word counts) are crude proxies for writing quality. There are no environment-grounded or physical tasks.
- Similarities to MA-AOS:
- Uses a Dec-POMDP vocabulary for multi-agent LLM systems.
- Fine-tunes LLMs to improve a collaborative output, comparable in spirit to MA-AOS's QLoRA fine-tuning of gemma4:e4b for model writing (thesis experiment).
- Uses external validators (AST and execution feedback) between turns, loosely like MA-AOS's validator-feedback repair round (T2e).
- Differences from MA-AOS:
- The agents are the LLMs themselves acting in text space; there is no formal model, symbolic planner or physical backend.
- Training-time coordination through RL. MA-AOS coordinates at execution time through a centralized planner and an executive loop.
- No uncertainty model or belief.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Multi-agent RL fine-tuning of LLMs with a joint reward: not planned (MA-AOS fine-tunes one model with supervised LoRA for structure generation).
- Decentralized execution among LLM agents: not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: grounded environment execution with backend authority, typed evidence channels, symbolic twin, recovery.
- Planned: formal probabilistic model generation, POMDP solving, belief tracking, model repair.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It is multi-agent, with partial observability only in the formal framing (no belief, no hidden physical state), and no formal model is generated.
- Candidate baseline? No; the tasks (text and code generation) are unrelated to MA-AOS's control loop. Code released? Yes, https://github.com/OpenMLRL/CoMLRL (stated in the abstract and in the paper).
- Relevance to MA-AOS: low. Useful only for positioning: "multi-agent LLM" work that uses Dec-POMDPs as a training formalism rather than as a model the LLM writes.

---

## MACRO-LLM: LLM-Empowered Multi-Agent Collaborative Reasoning under Spatiotemporal Partial Observability

- arXiv/DOI: arXiv:2601.09295 (v3, 2026-08-31), https://arxiv.org/abs/2601.09295; peer-reviewed DOI 10.18653/2026.findings-emnlp.979; authors: Handi Chen, Running Zhao, Xiuzhe Wu, Zhanfeng Xu, Edith C. H. Ngai; first submitted 2026-01-14.
- Status: peer-reviewed at Findings of EMNLP 2026, pp. 20685–20717. Evidence: Crossref record with the same title and authors. The arXiv record has no comment or journal_ref.
- Analysis basis: full text of arXiv v3 (sections read: Abstract; 1 Introduction; 2 Related Works; 3 Framework (3.1 setting, 3.2 CoProposer, 3.3 Negotiator with Theorem 3.1 and Prop. 3.2, 3.4 Introspector); 4 Experiments (4.1–4.5); 5 Conclusion; Limitations; Appendix A, C–E skimmed for assumptions, G–I, K–N, O failure cases, H.3 system design).
- Problem and method: Decentralized LLM agents on a communication graph each see only local observations (spatial partial observability) and a bounded history (temporal partial observability). Each agent runs three modules every environment step:
- CoProposer: drafts a proposal (own action plus recommendations for neighbours) and screens it with a k-step rollout in which the LLM predicts future observations and rewards. The immediate step must satisfy constraints; later steps only need feasibility (Eq. 1).
- Negotiator: exchanges proposals and mean-field statistics (weighted mean and variance of neighbour states, Eq. 2–3, Welford aggregation) over up to r rounds and picks the highest-confidence action. Theorem 3.1 gives a topology-partitioned error bound; Prop. 3.2 shows bounded termination and monotone proposal score under "idealized rational inference".
- Introspector: on a reward drop, computes a drift intensity (cosine dissimilarity of consecutive transitions, Eq. 5) and an LLM-generated textual revision rule to update the temporal strategy.
- Main contribution: A negotiation-centric decentralized LLM architecture that couples LLM-predicted rollouts, mean-field neighbourhood statistics and drift-scaled reflection to coordinate under coupled spatial and temporal partial observability without central coordination or training.
- Experiments and results:
- Tasks: Cooperative Platoon Planning (CPP, N=8 by default, Catch-up and Slow-down) and Pandemic Control (Helsinki, Hong Kong, New York).
- Baselines: ToM-Belief, ChatEval and LAMEN (GPT-4o, same interfaces); DPPO, DMPO and IC3Net (MARL references trained per topology).
- CPP Catch-up, SD-H (Table 1): MACRO-GPT 0.409 vs LAMEN 3.320 and DPPO 0.994 (87.7% and 58.9% lower, Sec. 4.2).
- CPP Slow-down: SD-H 0.128 for MACRO-GPT.
- Pandemic Control (Table 2): in New York, pandemic duration is 11 days for MACRO-DS vs 95 for DPPO, with I_n 0.003. In Helsinki, MACRO-DS I_n is 0.098, worse than ChatEval, LAMEN and DMPO (0.010).
- Scalability to N=32: RMSE-H 1.237 → 0.728, SD-H 0.409 → 0.433 (Sec. 4.4, App. L). 5 runs; e.g. SD-H 0.409 ± 0.034 (Table 15).
- Limitations:
- Author-acknowledged (Limitations section): a strategic-level framework, not a high-frequency controller, with runtime dominated by API calls (mitigated by hierarchical deployment with 90% fewer calls, App. I, and by local models); domain context injection costs tokens; behaviour in chaotic, high-dimensional systems and the sim-to-real gap are untested.
- Reader-inferred:
  - The LLM itself performs state prediction and constraint evaluation during rollouts (App. H.3), so verification relies on an unverified neural simulator.
  - Theoretical guarantees assume "idealized rational inference".
  - Results are mixed across backbones and cities (e.g. MACRO-DS in Helsinki).
  - MARL baselines are not compute-matched, as the authors note in App. H.3.
- Similarities to MA-AOS:
- Targets multi-agent coordination under partial observability with LLMs.
- Uses "verification before commitment" (rollout feasibility) and a reflection step triggered by a performance drop, loosely parallel to MA-AOS's discrepancy-triggered recovery.
- Deterministic numerical computations are offloaded to an external module, and LLM outputs are schema-validated with retries (App. H.3), similar to MA-AOS's validator-wrapped LLM seam.
- Differences from MA-AOS:
- Fully decentralized peer-to-peer negotiation. MA-AOS is centralized and treats communication as out of scope.
- No formal model: the "world model" is implicit in LLM-predicted rollouts. MA-AOS plans an explicit probabilistic IR compiled to POMDP tables.
- No belief state; partial observability is handled with aggregated statistics and negotiation.
- Continuous control (platooning) and graph epidemics vs MA-AOS's discrete grid domains.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Decentralized negotiation and communication among agents: not planned (out of scope).
- Scaling to tens of agents (N=32): not planned.
- Continuous action spaces: not planned.
- Online drift-scaled strategy reflection: MA-AOS plans statistical model repair, not strategy reflection; not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: backend as sole authority with typed discrepancy evidence; a deterministic symbolic twin that checks LLM proposals; infrastructure-fault channel; offline reproducible tests.
- Planned: an explicit generated formal model with exact belief update and a solver-computed policy; likelihood-based discrepancy; fitted parameters.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. It is multi-agent and partially observable (local observations, bounded history). There is no formal model; the LLM is the simulator.
- Candidate baseline? No. It is decentralized and continuous-control oriented, and porting it to MA-AOS's centralized discrete domains would remove its core (negotiation). Code released? Not linked. App. H.1 says "Full configurations are released with our code", but the paper gives no URL.
- Relevance to MA-AOS: medium. It is a strong example of an "LLM agents under partial observability" system without a formal model, and the contrast class MA-AOS should cite for its claim that explicit models plus exact belief are missing in LLM-MAS work.

---

## PIP-LLM: Integrating PDDL-Integer Programming with LLMs for Coordinating Multi-Robot Teams Using Natural Language

- arXiv/DOI: arXiv:2510.22784 (v1), https://arxiv.org/abs/2510.22784; peer-reviewed DOI 10.1109/iros61738.2026.11776658; authors: Guangyao Shi, Yuwei Wu, Vijay Kumar, Gaurav S. Sukhatme; first submitted 2025-10-26.
- Status: peer-reviewed at IEEE/RSJ IROS 2026, pp. 15320–15327. Evidence: Crossref record with the same title and authors. The arXiv record has no comment or journal_ref, and the text says "code and dataset will be released after acceptance".
- Analysis basis: full text of arXiv v1 (sections read: Abstract; I Introduction; II Related Work; III Problem Formulation; IV Proposed Framework (A overview, B dependency graph with Alg. 1–2, C skill-based MRTA IP, Eq. 1–2); V Experiments (A dataset, B metrics, C AI2-THOR results, D ablation, E Gazebo warehouse, hardware, Limitations); VI Conclusion).
- Problem and method: A natural-language command plus scene context and a **given** team-level PDDL domain are turned into a team-level PDDL problem by an LLM problem generator. LLM "Debugger" and "Verifier" roles check syntax, semantics and plan sensibility, and feed corrections back for up to N=4 rounds. Fast Downward (or ENHSP/OPTIC) solves the team-level problem, whose actions do not name robots. The resulting plan is converted into a subtask dependency graph by checking precondition/effect conflicts (Alg. 2) and traversed breadth-first (Alg. 1). Each node is assigned by a lexicographic integer program minimizing max and then total travel cost, subject to robot skill-capacity vectors and user constraints (Eq. 2, Gurobi).
- Main contribution: Separating task decomposition (LLM → team-level PDDL, robot-agnostic) from robot assignment (IP over continuous skill capacities), with an LLM debugger/verifier loop.
- Experiments and results:
- AI2-THOR benchmark built from SMART-LLM/LaMMA-P: 41 compound, 23 complex, 25 vague tasks (Sec. V-A).
- Table I, GPT-4o, PIP-LLM vs LaMMA-P:
  - compound: SR 0.93 vs 0.93; TC max/avg 5.3/4.3 vs 6.3/5.0;
  - complex: SR 0.87 vs 0.78; TC 5.8/4.5 vs 7.0/5.8;
  - vague: SR 0.68 vs 0.52.
  - With Qwen-32B, PIP-LLM's SR is 0.63/0.48/0.40.
- Ablation, Table II (SR compound/complex/vague): without the PDDL domain 0.49/0.35/0.16; without debugger and verifier 0.68/0.43/0.32; SR rises with refinement rounds N=1→4; replacing IP allocation with an LLM keeps SR but raises travel cost.
- Gazebo warehouse with 12 robots, 10 tasks × 10 runs (Table III, captioned "tabletop experiments"): PIP-LLM 70–100% success; baselines (CoT, SMART-LLM, LaMMA-P) succeed only on task 1. Misspelled commands cause occasional failures (e.g. "prodcut3" treated as a new product).
- Hardware demonstration: 3 mobile robots pushing boxes (Fig. 5).
- Limitations:
- Author-acknowledged (Sec. V-E "Limitations"): relies on a pre-defined team-level PDDL domain ("still very challenging for LLMs to automatically design such a domain"); assumes a closed, static world, with replanning needed for uncertainty (changing objects, probabilistic success). AI2-THOR cannot simulate cooperative manipulation, so complex-task plans were inspected manually (footnote 1).
- Reader-inferred: no closed-loop execution monitoring; the hardware demo is qualitative only; the Qwen-32B vague-task travel cost 0.14/0.14 in Table I looks like an error; deterministic, fully observable assumptions throughout (Sec. III-A).
- Similarities to MA-AOS:
- An LLM writes a formal artifact that a classical planner solves.
- A validator-feedback repair loop for LLM-generated models (debugger/verifier, N rounds), directly comparable to MA-AOS's T2e validator-feedback round. Their ablation shows the same pattern MA-AOS found: feedback rounds raise validity and success.
- The team-level action abstraction (actions not tied to specific robots) is close to MA-AOS's joint skills that coordinate several agents inside one call.
- Differences from MA-AOS:
- The LLM writes only the problem; the domain is hand-written, and the authors state that LLM domain design is still very hard. MA-AOS's G0 experiments target the domain structure.
- Deterministic and closed-world vs MA-AOS's planned stochastic, partially observable IR.
- No runtime discrepancy handling. MA-AOS has implemented typed discrepancy evidence and recovery.
- Includes an optimizing task-allocation layer, which MA-AOS lacks.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Cost-optimal multi-robot task allocation (IP) with heterogeneous capacity vectors and natural-language user constraints: not planned.
- Parallelized execution via dependency graphs: not planned (concurrency is out of scope).
- Hardware demonstration and large-team (12-robot) scaling: not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: execution monitoring with backend authority; typed discrepancy, divergence and fault channels; recovery provider; an advisory LLM track checked against the symbolic twin.
- Planned: LLM generation of domain-level probabilistic models; partial observability with belief; POMDP solving; parameter fitting and model repair from execution logs.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. It is multi-agent with an LLM-generated formal PDDL problem; the domain is given, and observability is full and deterministic.
- Candidate baseline? Yes, for a narrow comparison of "LLM writes a team-level classical problem + validator loop" on a deterministic version of an MA-AOS domain, if the code is released. Code released? Not in the arXiv version ("will be released after acceptance"; no link).
- Relevance to MA-AOS: medium. It is prior art for validator-feedback loops on LLM-generated planning models and for team-level (robot-agnostic) actions, and its own limitation statement supports MA-AOS's choice to target domain-level generation.

---

## LLM+MAP: Bimanual Robot Task Planning using Large Language Models and Planning Domain Definition Language

- arXiv/DOI: arXiv:2503.17309 (v1), https://arxiv.org/abs/2503.17309; authors: Kun Chu, Xufeng Zhao, Cornelius Weber, Stefan Wermter; first submitted 2025-03-21; status: preprint. The arXiv comment gives only the code link; Semantic Scholar lists venue "arXiv.org"; Crossref title search found no proceedings version. OpenAlex could not be checked because the quota was exhausted.
- Analysis basis: full text (sections read: Abstract; I Introduction; II Related Works; III Method (A spatial scene understanding, B partial-order plan generation with LLMs and PDDL: multi-agent planning, bimanual PDDL domain, LLM as PDDL writer); IV Experiments (A setup, B metrics, C results, D ablation); V Conclusion with Limitations and Future Work).
- Problem and method: Long-horizon bimanual manipulation on the NICOL robot (CoppeliaSim) is treated as two-agent planning, with left and right hand as agents and private "control" predicates. The authors hand-design a bimanual PDDL domain. It has spatial areas (left-only, right-only, overlap), single-hand skills (grasp, move_to, release, push, pour, move_above, place) and joint skills (co_hold, co_move_to) that one agent initiates but that require both hands to be available. OWLv2 detects objects and a rule-based recognizer maps them to areas. GPT-4o then writes the initial state and goal as Unified-Planning Python code, with interpreter errors fed back for regeneration. FMAP (multi-agent) or, on timeout, single-agent BFWS solves the problem, and the plan is post-processed into a partial-order plan for parallel execution.
- Main contribution: An LLM+P-style pipeline extended to two-agent (bimanual) planning that produces partial-order plans with explicit coordinated and joint actions, evaluated against direct LLM planning including reasoning models.
- Experiments and results:
- Three task domains: ServeWater, ServeFruit and StackBlock (4 or 5 blocks); results appear to come from 100 runs per domain (Fig. 5 caption; reader-inferred).
- Success rate (Table IV): LLM+MAP 100 / 100 / 96 / 97 vs o1 direct 84 / 82 / 95 / 88, R1 direct 67 / 63 / 94 / 77, GPT-4o direct 2 / 13 / 2 / 0.
- Planning time (Table III): LLM+MAP 11.34 s (ServeWater) to 62.75 s (StackBlock-5), the latter including 44.52 s of planning, vs o1 66–104 s and R1 122–221 s.
- Group Debits (Fig. 4): LLM+MAP mostly at 0 debits on easier tasks.
- The ablation against an adapted LLM+P with a sequential BFWS plan shows a planning-step reduction (Fig. 5; no numbers are given in the text).
- Limitations:
- Author-acknowledged (Sec. V): assumes existing motion primitives (real-world transfer gap); only two agents; future work on durations and costs, adaptive replanning on action failures or environment changes, and better verification of preconditions and effects. Simulation includes no physical randomness (footnote 4).
- Reader-inferred:
  - The abstract says the LLM transforms "domain and problem" into PDDL, but the method shows a hand-written domain with the LLM writing only the init/goal state.
  - Because FMAP times out, the authors fall back to single-agent BFWS plus graph post-processing (Sec. IV-C), so the "multi-agent planner" is often not what produced the plan.
  - The LLM baselines plan directly without a validator loop, while LLM+MAP gets interpreter-error re-prompting.
  - Open-loop execution only.
- Similarities to MA-AOS:
- Joint actions initiated by one agent but requiring several agents (co_hold, co_move_to) closely mirror MA-AOS's implemented joint skills that coordinate several agents inside one sequential call.
- An LLM writes the formal model content and a symbolic planner guarantees logical correctness.
- Error-feedback regeneration resembles MA-AOS's validator-feedback round.
- Differences from MA-AOS:
- Deterministic and fully observable, with no runtime monitoring or replanning. MA-AOS has implemented per-cycle replanning with typed discrepancy evidence and plans belief-based POMDP control.
- Only the problem is LLM-generated. MA-AOS targets domain-level generation.
- Produces partial-order parallel plans. MA-AOS is sequential by design.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Partial-order or parallel plans for concurrent agents: not planned (concurrency is out of scope).
- Vision-based scene grounding into symbolic state (OWLv2): not planned (images are out of scope).
- Comparison against reasoning-model direct planning (o1, R1): not planned as such.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: closed-loop execution with backend authority and typed evidence; replanning every cycle; recovery provider; symbolic vs LLM track comparison.
- Planned: stochastic outcomes and noisy observations, belief, POMDP solving, parameter fitting and repair.
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. It is multi-agent (two hands) with an LLM-generated formal problem; there is no partial observability (deterministic, fully observed, no physical randomness).
- Candidate baseline? Weak yes. Its pipeline (LLM writes PDDL problem, solver plans) is a simple deterministic reference for MA-AOS's "LLM writes model" experiments on fully observable variants, and code exists. Code released? Yes, https://github.com/Kchu/LLM-MAP (arXiv comment and abstract).
- Relevance to MA-AOS: medium. It is prior art for joint multi-agent actions in an LLM-generated PDDL pipeline and a ready reference implementation, but it lacks uncertainty and monitoring.

---

## CoMAP: Co-Evolving World Models and Agent Policies for LLM Agents

- arXiv/DOI: arXiv:2606.02372 (v2, 2026-09-03), https://arxiv.org/abs/2606.02372; peer-reviewed DOI 10.18653/2026.emnlp-main.1200; authors: Youwei Liu, Jian Wang, Hanlin Wang, Wenjie Li; first submitted 2026-06-01.
- Status: peer-reviewed at EMNLP 2026 (Main Conference), pp. 27461–27480. Evidence: arXiv comment "Accepted by EMNLP 2026 Main Conference"; Crossref record; Semantic Scholar venue.
- Analysis basis: full text of arXiv v2 (sections read: Abstract; 1 Introduction; 2 Preliminaries; 3 Method (3.1 world-model-guided decision making, 3.2 initialized training, 3.3 co-evolving, inference); 4 Experiments (4.1–4.4); 5 Related Work; 6 Conclusion; Limitations; Appendix A–C skimmed for setup and clarifications).
- Problem and method: A **single** LLM agent in a POMDP-framed text environment drafts an action. A textual world model (an LLM, same backbone) predicts the next state, and the policy performs "future-aware reflection" to output a refined action and a refinement probability (Eq. 1–3). Both are warmed up with SFT on expert demonstrations and real transitions. Reflection labels come from parallel rollouts that compare the draft and expert branches. During co-evolution, the world model is trained by on-policy self-distillation: the student predicts the next state, and a teacher with access to the real next state supplies token-level soft targets, with an EMA teacher update (Eq. 6–7). The policy is trained on gated reflection data (Eq. 8). A world-state gate and an action gate limit noise.
- Main contribution: A closed loop in which a textual world model keeps adapting to the agent's on-policy distribution while its predictions improve the policy, without external reward models or verifiers.
- Experiments and results:
- Benchmarks: ALFWorld, ScienceWorld, WebShop, StableToolBench. Backbones: Qwen3-4B and Qwen3-8B (trained); GPT-5.4 and DeepSeek-V4 (prompted).
- Average score, Table 1: Qwen3-4B 60.15 vs the best prior (ITPR) 51.52 (the abstract's 16.75% relative); Qwen3-8B 72.11 vs 69.53. ALFWorld unseen with Qwen3-8B: 86.68.
- World-model ΔF1 (Table 2): 85.40 (4B) and 90.29 (8B) vs on-policy training 76.00 / 83.98.
- Ablations (Fig. 3, ALFWorld): a frozen world model lowers ΔF1 by 26.9% / 29.1%; removing the future state lowers success rate by 9.8% / 24.1% (Sec. 4.3).
- Reflection quality (Table 3): unnecessary revision rate 0.07–0.16, harmful revision rate 0.08–0.11, beneficial revision precision 0.87–0.93.
- Limitations:
- Author-acknowledged (Limitations): assumes states and outcomes are representable as text (multimodal physical settings not covered); one extra world-model call per step adds latency. The Ethics section warns that inaccurate predictions could cause unreliable actions in robotic or tool-use systems.
- Reader-inferred: the world model is a free-text LLM prediction, not a symbolic or probabilistic artifact, so it cannot be inspected, solved or checked against a validator. Training needs expert demonstrations and environment resets for branch rollouts (Sec. 3.2). Single-agent only.
- Similarities to MA-AOS:
- The world model is updated from real execution transitions to stay aligned with what actually happens, in the same spirit as MA-AOS's planned statistical fitting and model repair from execution logs.
- A "gate" decides whether to trust the model's prediction or fall back, analogous to MA-AOS keeping patches provisional and preferring backend evidence.
- Predicted vs real next state is the core signal, as in MA-AOS's ExecutionDiscrepancy (state-effect mismatch).
- Differences from MA-AOS:
- Single-agent text environments with a neural textual world model. MA-AOS is multi-agent with an explicit symbolic and probabilistic model compiled for a solver.
- Learning happens by gradient updates to LLM weights. MA-AOS plans typed, inspectable model patches with held-out likelihood checks and rollback.
- No belief or partial-observability machinery beyond the POMDP notation.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Continual online co-training of world model and policy: not planned (MA-AOS plans offline or provisional parameter fitting, not policy training).
- Breadth of benchmarks (web, tool use, embodied text): not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: multi-agent execution, backend authority, typed evidence channels, symbolic twin.
- Planned: an explicit probabilistic generated model, exact belief update, solver policy, interpretable patches with rollback.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It is single-agent and the world model is informal text; POMDP appears only as notation.
- Candidate baseline? No; it is single-agent text-world and needs training infrastructure. It could serve as a conceptual comparison for "learned neural world model vs repaired symbolic model". Code released? Yes, https://github.com/loyiv/CoMAP (abstract).
- Relevance to MA-AOS: low-to-medium. It is the strongest batch-C example of world-model adaptation from on-policy evidence, which MA-AOS's planned repair stage should contrast with (interpretable symbolic patches vs neural self-distillation).

---

## Safe Learning of Multi-Agent Action Models from Concurrent Joint Action Observations

- arXiv/DOI: DOI 10.1613/jair.1.20494 (version of record), https://doi.org/10.1613/jair.1.20494; authors: Argaman Mordoch, Ori Karat, Lea Shmilovich, Yarin Benyamin, Brendan Juba, Roni Stern; published 2026-05-15; status: peer-reviewed at the Journal of Artificial Intelligence Research, vol. 86, Article 1 (35 pages). Evidence: Crossref record and the first-page footer "Journal of Artificial Intelligence Research, Vol. 86, Article 1. Publication date: May 2026". Open access, CC BY 4.0. No arXiv version was needed.
- Analysis basis: full text, the JAIR PDF via the Crossref text-mining link (sections read: Abstract; 1 Introduction; 2 Background and Related Work (2.1 solving MA-PDDL, 2.2 action model learning); 3 Problem Definition and assumptions; 4 MA-SAM (rules, Alg. 1, 4.1 theory: Thm 4.4 safety, 4.5 runtime, 4.8 sample complexity; the SAMoJA discussion); 5 MA-SAM+ (lifted macro actions, Alg. 2–3, Thm 5.4–5.5); 6 Experimental Results (6.1 trajectory generation, 6.2 metrics, 6.3 results, Tables 1–10, Figs. 7–9); 7 Discussion: Beyond Independent Actions; 8 Conclusion and Future Work).
- Problem and method: A centralized coordinator knows the agents' MA-PDDL signatures (types, fluents, lifted actions) but not their preconditions and effects. It receives fully observed trajectories of **joint** actions (concurrent single-agent actions, with NO-OPs). From them it must learn a **safe** action model, meaning any plan valid under the learned model is valid and has identical effects under the true model.
- MA-SAM generalizes SAM. Preconditions start as all relevant parameter-bound literals and are pruned by Rule 1. Effects are tracked as CNF constraints, `IsEff` atoms, which are refined by Rules 2 and 3 and unit propagation. Actions whose effects remain ambiguous are dropped from A_safe.
- MA-SAM+ adds lifted macro actions (LMAs) for subsets of actions that are only observed together, keeping safety at a runtime cost exponential in the number of agents.
- The work assumes deterministic actions, conjunctive preconditions and effects, injective bindings, known actor attribution, and well-defined (non-interfering) joint actions.
- Main contribution: The paper describes these as the first algorithms that learn safe MA-PDDL action models from concurrent joint-action observations, with proofs of safety (Thm 4.4, 5.4), polynomial runtime for MA-SAM (Thm 4.5), and a sample-complexity lower bound exponential in the number of agents (Thm 4.8, which also shows SAM is sample-optimal in the single-agent case).
- Experiments and results:
- Domains: 7 CoDMAP domains (Blocks, Depots, Driverlog, Logistics, Rovers, Satellite, Sokoban) plus a new Overcooked MA-PDDL domain. Plans come from GPPP/MAFS (or Fast Downward) and are grouped into joint actions; trajectories are augmented with dummy actions (p_dummy = 0.65) to force concurrency (Sec. 6.1, Table 1). 5-fold cross-validation; Fast Downward with a 15-minute limit; plans validated with VAL.
- Coverage: MA-SAM/MA-SAM+ beat SAM, which ignores concurrent triplets, in all domains. SAM solves 0 test problems in Blocks, Satellite and Sokoban (Figs. 7–8). In Depots with 10 triplets, MA-SAM+ reaches 73% coverage vs MA-SAM 0% (Sec. 6.3).
- Precision and applicability:
  - Blocks, 70 triplets: MA-SAM P_pre 0.52 and App 0.86 vs SAM 0.21 and 0.38 (Table 3).
  - Logistics, 100 triplets: P_pre 0.66, App 0.99 (Table 4).
  - Overcooked, 800 triplets: App 0.91 vs 0.65 (Table 10).
- Rovers coverage plateaus below 40% after 350 triplets.
- Scalability (Rovers, Fig. 9): coverage falls with more agents (2, 4, 8); with 16 agents no algorithm solves any test problem.
- Limitations:
- Author-acknowledged: assumptions of determinism, full observability, actor attribution, injective binding and well-defined joint actions (Sec. 3). Coverage can drop with more data because actions become unsafe or the model grows (Sec. 6.3). Scalability with many agents is poor (Fig. 9). Conflicting or collaborative actions are only discussed, not implemented (Sec. 7). Future work: online learning, integration with MARL, and other formalisms including Dec-POMDPs (Sec. 8).
- Reader-inferred: concurrency in the benchmarks is mostly synthetic (dummy actions inserted at 65%), so real-world concurrency patterns are untested. Learned preconditions are very conservative (P_pre often around 0.5). There is no LLM, no noise and no partial observability.
- Similarities to MA-AOS:
- Learns or refines a multi-agent symbolic action model from execution transitions, which MA-AOS plans for its learning-and-repair phase (statistical fitter, structure learning of a missing dependency).
- Explicitly centralized planning for multiple agents (like MA-AOS's centralized MPOMDP).
- Treats the true environment as the authority that the model must not contradict.
- Overcooked-style cooperative domain, comparable in spirit to MA-AOS's cooperative grid.
- Same institution (BGU) and the MA-STRIPS lineage (Brafman & Domshlak 2013) that MA-AOS's supervisor co-authored.
- Differences from MA-AOS:
- Safety means the model is conservative: it never predicts applicability or effects wrongly. MA-AOS's V1 symbolic twin is **deliberately optimistic** (an applicable skill may fail in the backend), and its planned probabilistic model represents failure explicitly as outcomes. This is a substantive design contrast to cite.
- No LLM involvement; learning is purely logical from traces.
- Deterministic and fully observed vs MA-AOS's planned stochastic, partially observable IR with fitted Bernoulli parameters.
- Concurrent joint actions are central here. MA-AOS uses sequential calls and puts joint action tuples out of scope.
- Capabilities they have that MA-AOS lacks (say whether MA-AOS plans it or not):
- Formal safety guarantees and sample-complexity bounds for model learning: not planned (MA-AOS gates patches empirically with held-out likelihood).
- Learning from concurrent joint actions and macro actions: not planned (out of scope).
- Lifted precondition and effect learning from scratch: MA-AOS plans parameter fitting and structure learning of one injected missing dependency, not full action-model learning.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack:
- Implemented: an online executive loop with typed evidence and recovery; LLM-advisory track; domain kit.
- Thesis experiments: LLM-generated domain models (G0).
- Planned: probabilistic outcomes and noisy observations, belief, POMDP solving, likelihood-based monitoring, repair with rollback.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It is multi-agent with a learned formal model, but not LLM-generated, and both trajectories and states are fully observable and deterministic.
- Candidate baseline? Yes, for the planned model-learning and repair phase. On a deterministic, fully observable projection of an MA-AOS domain, MA-SAM could be compared against "LLM-written model + repair" in sample efficiency and applicability. It is also an obvious related-work anchor given the supervisor's group. Code released? Yes, https://github.com/SPL-BGU/ma-sam (Sec. 6).
- Relevance to MA-AOS: high. It is direct, peer-reviewed prior art from the same department on learning multi-agent symbolic action models from execution, and its safe-vs-optimistic contrast and Dec-POMDP future-work statement bear directly on MA-AOS's novelty framing.

---

## Batch C summary

- **No batch-C paper occupies MA-AOS's full claimed gap** (multi-agent + partial observability + an LLM-generated *formal probabilistic* model solved by a POMDP solver and monitored at runtime). The papers that generate formal models (KGLAMP, PIP-LLM, LLM+MAP) are all deterministic and closed-world, and none generates a probabilistic or POMDP model. The papers with partial observability and belief (2608.04309, BayesBeliefAgent, MACRO-LLM) use LLMs as surrogates for inference or simulation instead of writing a model. Caveat: MA-AOS itself has the partial-observability half only as plans (T3+); today only V1 and the G0 structure-generation experiments exist, so the claim must be scoped to the thesis plan.
- **KGLAMP is the closest system.** It has multiple robots, LLM-generated PDDL, monitored execution, failure-triggered LLM repair validated by re-planning, and a weak form of partial observability (objects discovered by a VLM). MA-AOS must differentiate on (a) domain-level vs problem-level generation, (b) stochastic outcomes and noisy observations with an exact belief, and (c) statistically gated repair (held-out likelihood, rollback) vs LLM-self-scored repair.
- **BayesBeliefAgent is prior art for the planned runtime monitor.** Its likelihood-threshold contradiction test, gated by posterior confidence, stability and cooldown, is essentially MA-AOS's planned "likelihood-based discrepancy" plus "belief-aware failure policy" (applied to partner skills). MA-AOS should cite it and can reuse its periodic, event and LLM-judge trigger comparison (Table 4) as an evaluation template.
- **2608.04309 has the same architectural stance on authority:** a formal (Dec-)POMDP guides the design, LLMs propose, and a deterministic verifier decides feasibility with typed failure feedback. This overlaps MA-AOS's implemented principle that the backend is sole authority and recovery goes through validation. MA-AOS's difference is that its model is LLM-written but solver-executed, rather than hand-written and LLM-approximated.
- **Validator or interpreter feedback loops for LLM-written planning models are established** (PIP-LLM's debugger/verifier with N rounds, where the ablation shows rising success with N; LLM+MAP's interpreter-error re-prompting). MA-AOS's T2e result (20/20 valid after one feedback round) is a replication in a new IR, not a new mechanism. PIP-LLM's own limitation ("still very challenging for LLMs to automatically design such a domain") supports MA-AOS's focus on domain generation.
- **MA-SAM (JAIR 2026, BGU) is the key prior art for learning multi-agent symbolic models from execution traces**, with formal safety and sample-complexity results. It contrasts directly with MA-AOS's deliberately optimistic twin and planned probabilistic fitting. Its stated future work names Dec-POMDPs, so the same group may move toward MA-AOS's territory.
- **LLM+MAP's single-agent-initiated joint actions** (co_hold, co_move_to) mirror MA-AOS's joint skills in one sequential call. MA-AOS should cite this as precedent for that modelling choice.
- **Lower-threat context:** MAGRPO (AAAI 2026) and MACRO-LLM (Findings EMNLP 2026) use Dec-POMDP or partial-observability framing for LLM multi-agent systems without any formal model. CoMAP (EMNLP 2026) shows neural world-model adaptation from on-policy evidence in single-agent text worlds. Together they support the claim that "LLM-MAS under uncertainty" work rarely produces explicit, solver-ready models.


# Batch D — small vs large models, fine-tuning, world-model learning, runtime adaptation

## Distilling Game Code World Model Generation into Lightweight Large Language Models
- arXiv: 2605.24375 (v1), URL https://arxiv.org/abs/2605.24375; authors: Tyrone Serapio, Arjun Prakash, Haoyang Xu, Kevin Wang, Amy Greenwald (Brown University); first submitted 2026-05-23; status: peer-reviewed at AAMAS 2026 (evidence: the first page carries the ACM reference format and the footer "Proc. of the 25th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2026) ... IFAAMAS". arXiv comment and journal_ref are empty, and OpenAlex returns only the arXiv record, so the venue, and whether it is the main track, an extended abstract or a workshop, could not be confirmed independently).
- Analysis basis: full text (abstract, Sec. 1 introduction, Sec. 2 related work, Sec. 3 background, Sec. 4 method (dataset, 4-tier verifier, SFT and GRPO), Sec. 5 experiments and results, Sec. 6 conclusion, limitations and future work, Appendices A-F (prompts, reward pseudocode, hyperparameters, dataset split, scenario ablation, generated-code samples)).
- Problem and method: The paper asks whether a small open model can learn to write "Game Code World Models" (GameCWMs). A GameCWM is executable Python implementing a game's legal actions, transitions, current player, rewards, per-player observations and, for imperfect-information games, a `resample_history` function that samples a history consistent with one player's observations. Prior work (Lehrach et al. 2025; Dainese et al. 2024) needed frontier models and test-time refinement loops. The authors curate 30 OpenSpiel-like games with ground-truth code (generated by Gemini 3 Pro and refined against tests) and build a gated 4-tier verifier: static/API checks; fuzzing of dynamics invariants over 100 random trajectories; semantic scenarios (about five LLM-written gameplay traces per game); and information consistency of `resample_history`. Qwen2.5-3B-Instruct is post-trained with LoRA SFT, then with GRPO using the weighted tier scores (0.15/0.25/0.3/0.3) as a verifiable reward.
- Main contribution: A dataset, a verifier and an SFT+RLVR recipe showing that GameCWM generation can be *partially* distilled into a 3B model for both perfect- and imperfect-information multi-player games. The verifier needs no oracle game engine.
- Experiments and results: 23 training games and 7 held-out test games: Y, Gin Rummy (in-distribution), Generalized Tic-Tac-Toe, Generalized Chess, Converge, Quadranto, Hand of War (OOD) (Table 1, Table 8). 25 samples per game at temperature 0.3. Mean verification score (Table 2, N=175): Base 47.3%, SFT 49.0%, GRPO 50.4%, SFT+GRPO 53.2% (90% CI [51.3, 55.1]), GPT-4o 66.7%. Per tier (Table 3), Base / SFT+GRPO / GPT-4o: Static 77.5 / 86.3 / 98.4; Fuzz 70.2 / 75.1 / 84.6; Semantics 8.5 / 14.4 / 33.8; Information (imperfect-information games only) 3.3 / 5.3 / 14.0. Per game (Table 4): on Gin Rummy SFT lowered the Static score from 49.7% to 31.4% (overfitting to list-comprehension templates, Sec. 5.2), and every model, GPT-4o included, scores 0% Semantics there. On Converge (OOD) all Qwen variants score 0-1.6% Semantics against 52% for GPT-4o. Ablation (Appendix E, Table 9, 5 samples): removing the scenario tier from the GRPO reward lowers aggregate Semantics from 13.0% to 3.3%. A preprocessing step injects missing imports into base-model outputs (Sec. 5.1). Hyperparameters (Table 7): LoRA r=16, 2 epochs, GRPO with G=8 and KL 0.1. Baselines: the base model and GPT-4o, both zero-shot.
- Limitations: Author-acknowledged (Sec. 6): the dataset is too small to cover game-theoretic reasoning (0% information tests on Hand of War); the evaluation uses verification scores only, with no downstream MCTS/ISMCTS gameplay; the semantic tier depends on LLM-generated scenario traces that may be wrong or incomplete; the information tier does not check for leakage of hidden state (Sec. 4.2); SFT and RLVR are bounded by base-model capability (Sec. 5.2). Reader-inferred: one base model at one size (3B), so there is no size curve; the GPT-4o comparison is zero-shot, with no test-time refinement for either model; the text says GPT-4o Semantics is 33.4% while Table 3 says 33.8% (a minor inconsistency); the import-injection preprocessing inflates base scores relative to raw generation; gains are statistically separated from the base model, but semantic adherence stays low in absolute terms (14.4%).
- Similarities to MA-AOS: The same question as gate G0: can a small (about 3-4B) model, after parameter-efficient fine-tuning, write an executable model of a multi-agent, partially observable domain from a natural-language description? Both use held-out test domains, an automatic validator that separates structural from semantic correctness, and LoRA-type adapters. Both find that fine-tuning moves structure much more than semantics. GameCWM: Static 77.5% to 86.3%, Semantics 14.4%. MA-AOS: gemma4:e4b reaches 9.8/12 rubric points after LoRA, with no fully valid model. Both also note small models leaving the hardest component (here `resample_history`, often stubbed) unimplemented.
- Differences from MA-AOS: The target representation is imperative Python against an OpenSpiel-style API, not a declarative typed IR that compiles to tabular POMDP tables. The games are mostly adversarial two-player extensive-form games, not a cooperative centralized MPOMDP. The generated models are scored by tests, not used by a planner or an execution loop. There is no feedback/repair round at test time: the paper's aim is to remove it. They use RL post-training (GRPO). MA-AOS used SFT (QLoRA) plus a DSPy optimizer ladder.
- Capabilities they have that MA-AOS lacks: (1) RLVR/GRPO with the validator score as reward. Not planned in MA-AOS, which stops at QLoRA SFT. (2) Dynamic property-based fuzzing of generated models (determinism, terminal logic, immutability). Not planned as such; MA-AOS's planned compiler and reference evaluator would make it possible. (3) An observation-consistency test for imperfect-information models (resampled histories must reproduce a player's observations). Not planned. (4) A 30-domain corpus with 7 held-out domains, and confidence intervals over 25 samples per domain. MA-AOS has a 40-pair corpus of other domains and one unseen test domain, with 10-20 samples.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: A validator-feedback repair round (thesis experiment) and the DSPy zero-shot/few-shot/BootstrapFewShot/GEPA ladder (thesis experiment). A large-model comparison on the same validator, with gemma4:31b reaching 20/20 valid after one round, plus a "valid is not correct" audit (3/20 omit a real rule) (thesis experiment). A runtime that executes the model against an authoritative backend with typed discrepancy evidence (implemented, V1 deterministic). Compilation to SARSOP-solvable POMDP tables, exact belief update and policy replay (planned). Learning and repair of parameters from execution logs (planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly, and it is the closest paper in this batch. Multi-player games, imperfect information (per-player observations, information sets, history resampling) and LLM-generated executable world models are all present. But the model is imperative code, not a declarative formal model, the agents are competitive game players, and the generated models are never solved or executed in a planning loop in the paper.
- Candidate baseline? Yes, as a training-recipe baseline: SFT followed by GRPO with MA-AOS's validator and rubric as the verifiable reward on the T1 IR. Not as a drop-in system, because the target representation differs. Code released: yes. The text says "Our code and dataset are available here" (footnote 2), and the PDF hyperlink resolves to github.com/tktserapio/internalizing-cwm-sft-grpo.
- Relevance to MA-AOS: high. It is direct prior evidence on small-model distillation of executable multi-agent, imperfect-information world models, and its quantitative pattern (structure improves, semantics stays low, a frontier model stays well ahead) is the same pattern MA-AOS reports for gemma4:e4b vs gemma4:31b.

---

## Which LLM is Best for Translating Natural Language Goals to PDDL
- arXiv: 2609.18731 (v1), URL https://arxiv.org/abs/2609.18731; authors: Tomas Balyo, Lukas Chrpa, G. Michael Youngblood (Filuta AI); first submitted 2026-09-16; status: preprint (no comment or journal_ref; no venue on the first page; OpenAlex returns only the arXiv record).
- Analysis basis: full text (abstract, introduction, related work, preliminaries, prompt-template design (Fig. 1), experimental evaluation, benchmarks, results (Table 1, Fig. 2), conclusion, appendix goal lists Tables 2-4). The paper is short, about 4 pages plus appendix.
- Problem and method: For automated video-game testing with a fixed, expert-written PDDL domain, the authors test whether LLMs can translate testers' informal natural-language test goals into a PDDL `(:goal ...)` clause. When a goal cannot be expressed, the model should say so ("Goal cannot be expressed") and explain why. They iterate a single prompt template (domain, object list, goal; explicit inexpressibility reasons; a directive to be concise) and evaluate six frontier API models with one prompt per item.
- Main contribution: An empirical comparison of six commercial models on 90 goals (45 expressible, 45 not) across 8 domains, plus the prompt template.
- Experiments and results: Domains: 4 IPC (Rovers, Barman, Woodworking, Parking) and 4 game-inspired (two RTS, one FPS, one city-builder). Goals were crowd-sourced from employees, more than half written without PDDL experience (Benchmarks section). Correctness, FP, FN and invalid syntax (Table 1): GPT-4.1 0.92 (fastest, 1.61 s average); o3 0.93; Gemini 2.5 Pro 0.94 (FN 0); Gemini 2.5 Flash 0.96 (best, FP 2); Claude Opus 4 0.94 (the single invalid-syntax response); Claude Sonnet 4 0.93. Expressible outputs were checked by exact match or manual expert review. Inexpressible items were checked automatically, without judging the explanation. Fig. 2 shows response-time distributions. There is no baseline beyond the six models.
- Limitations: Author-acknowledged (Conclusion): failures from language ambiguity and domain-representation limits; future work needs larger datasets, refined prompting and feedback loops. They note intra-model nondeterminism even at temperature 0 (Results), but report a single run. Reader-inferred: goal translation only, with the domain model given (the authors themselves say LLMs cannot yet replace experts for domain models, citing Vallati et al. 2025); no small or local models, so the title's "which LLM is best" covers frontier APIs only; n=90 with no confidence intervals or repeats, so the 0.92-0.96 spread (3-4 items) is within noise; correctness counts do not fully decompose into FP/FN/IS (e.g. 0.92 of 90 is about 7 errors, while GPT-4.1 has FP+FN+IS = 6), so wrong-but-valid translations are not separated out.
- Similarities to MA-AOS: Uses LLMs to produce formal planning artifacts from natural language with a domain specification in the prompt. Acknowledges that syntactically valid output can be semantically wrong.
- Differences from MA-AOS: Only goals, not dynamics or observations. Classical, fully observable, deterministic. No fine-tuning, no small models, no validator-driven repair, no execution.
- Capabilities they have that MA-AOS lacks: Explicit handling of *inexpressible* requests: the model must refuse and explain when the formalism or domain cannot represent the goal. Not planned in MA-AOS (its G0 generator always emits a model). A real-user goal corpus written by non-experts. Not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: Generation of full domain structure (outcomes, observations, hidden predicates) (thesis experiment); a validator, rubric and feedback round (thesis experiment); small-model fine-tuning (thesis experiment); a runtime with backend authority (implemented); POMDP compilation and solving (planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. A single classical-planning goal clause, fully observable. Some RTS goals mention "player 1/player 2", but no multi-agent planning is modeled.
- Candidate baseline? No. Code released: no (no repository link in the paper).
- Relevance to MA-AOS: low. It shows that frontier models handle the easy (goal-only, domain-given) part of formalization at 92-96%, and that a "flash" model can match or beat its "pro" sibling. It says nothing about small models or dynamics generation.

---

## Achieving Scalable Robot Autonomy via neurosymbolic planning using lightweight local LLM
- arXiv: 2505.08492 (v2), URL https://arxiv.org/abs/2505.08492; authors: Nicholas Attolino, Alessio Capitanelli, Fulvio Mastrogiovanni (University of Genoa; Teseo Srl); first submitted 2025-05-13; status: peer-reviewed at IAS 2025 (International Conference on Intelligent Autonomous Systems) (evidence: arXiv comment "18 pages, 3 figures, 4 tables, accepted at IAS 2025". OpenAlex title searches did not find the proceedings record).
- Analysis basis: full text (abstract, Sec. 1 introduction, Sec. 2 related work, Sec. 3 methodology (domains, training pipeline, DPGC problem-generation format, training/testing), Sec. 4 results (single- and multi-domain, Tables 1-4, Figs. 2-3), Sec. 5 conclusion with limitations).
- Problem and method: Gideon fine-tunes a small local LLM (Qwen-2.5 1.5B, full fine-tuning in fp16, chosen over LoRA citing "LoRA learns less") to *generate plans* directly, given a PDDL domain and problem. This follows the Teriyaki line, which used GPT-3. The main engineering contribution is a general problem generator driven by a JSON "Domain-Problem Generation Configuration" (DPGC): predicate pools, object pools, mutex and sequential usage, and tagged synchronization to keep problems solvable and realistic. Plans are generated by the Probe planner and validated with VAL, then assembled into Alpaca-format training data.
- Main contribution: A domain-agnostic generator of domain-problem-plan datasets, and evidence that a model about 120x smaller than GPT-3 can learn to output valid plans with more data. Multi-domain training appears to regularize.
- Experiments and results: Articulated-object manipulation domains MACRO and NO-MACRO (conditional effects), 1,000 test problems, temperature 0.01. Single-domain validity (Table 1): 8k samples 39.9%, 16k 38.0%, 32k 66.1%; Probe planner 100%. The published Teriyaki/GPT-3 result is about 60% after 2k samples and 2 epochs (Sec. 4.1). Multi-domain 16k model (Table 3): 70.6% on the mixed test set, 83.0% on NO-MACRO, 58.2% on MACRO (500 samples each). Average plan time about 62-66 s against 3.60 s for Probe (Tables 2 and 4). Failed plans typically forget part of the goal (Sec. 4.2). Hardware: one RTX A6000.
- Limitations: Author-acknowledged (Sec. 5): more domains are needed; learning efficiency and planning time are worse than for larger models; the multi-domain result is a proof of feasibility because the two domains are similar (Sec. 3.1); the 16k dip is unexplained (Sec. 4.1); Teriyaki can only be compared through published numbers because GPT-3 was discontinued. Reader-inferred: the model is a planner, not a model writer; no model sizes other than 1.5B and no LoRA-vs-full ablation are run (the LoRA claim is cited, not tested); a single training run per configuration; validity requires a full classical planner pipeline to make the data, and the trained model never beats the planner it imitates.
- Similarities to MA-AOS: Small local models instead of cloud models (MA-AOS uses local gemma4:e4b via Ollama, with gemma4:31b through Ollama cloud). Fine-tuning a small model on a synthetic corpus of formal-planning artifacts. A formal validator (VAL) defines success.
- Differences from MA-AOS: The LLM outputs plans, not models. Single-agent, fully observable classical PDDL 2.1. Full fine-tuning rather than QLoRA. No feedback/repair loop and no execution in a backend.
- Capabilities they have that MA-AOS lacks: A general, configurable problem-instance generator for producing large training corpora (thousands of samples). MA-AOS's G0 corpus has 40 pairs; scaling the corpus is not explicitly planned. Data-scaling curves (8k/16k/32k). Not planned in MA-AOS.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: LLM generation of a domain model (thesis experiment); a validator with repair feedback (thesis experiment); a large-model comparison (thesis experiment); an execution loop with backend authority and discrepancy evidence (implemented); partial observability and belief-based planning with SARSOP (planned); multi-agent domains (implemented in V1 for the cooperative grid; the PO version is planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. Single robot, fully observable, and the LLM generates plans, not models.
- Candidate baseline? No (different task). Code released: yes, https://github.com/NichAttGH/Gideon (Sec. 1 footnote 5; DPGC schemas under Gideon/jsons).
- Relevance to MA-AOS: medium. It is evidence that sub-2B models need tens of thousands of examples to reach about 66% validity on a formal output format. That bears on MA-AOS's 40-pair corpus and on its LoRA result, and it offers a corpus-scaling route MA-AOS has not tried.

---

## From Solver Feedback to Faithful Plans: Multi-Role Reinforcement Learning for Symbolic Planning
- arXiv: 2608.21897 (v2), URL https://arxiv.org/abs/2608.21897; authors: Chenghao Zhang, Yikai Mao, Haoyu Gao, Saisai Hu, Yuxi Cheng, Shanqi Liu, Dan Roth (UPenn, Georgia Tech, Pace, unaffiliated); first submitted 2026-08-22; status: preprint (no comment or journal_ref; OpenAlex returns only the arXiv record).
- Analysis basis: full text (abstract, Sec. 1 introduction, Sec. 2 related work, Sec. 3 method incl. Theorem 3.1, Sec. 4 experiments (Tables 1-5, Figs. 3-5), Sec. 5 conclusion, Appendix A reproducibility, B method details, C calibration proof (skimmed), G benchmarks and baselines, H additional experiments: matched-budget comparison, faithfulness protocol, repair protocol, Judge analysis).
- Problem and method: The paper learns NL-to-PDDL formalization (domain and problem files) from solver feedback only, with no annotated PDDL. It argues that raw solver success is an exploitable proxy: a model can weaken goals or drop constraints to make an instance solvable. One Qwen2.5-7B backbone (about 95% shared parameters plus lightweight role heads) plays three roles. The Actor generates the PDDL. The Judge is a scalar head trained to predict solver success with a calibration penalty. The Editor performs up to 5 repair steps conditioned on Fast Downward diagnostics (parse, type, operator and search failures). Actor and Editor are trained with PPO (Actor reward = solver success + 0.3 x Judge score; Editor reward = final success - 0.1 x steps). A post-hoc reference checker (goal equivalence, object/type preservation, action-schema consistency against the reference PDDL) measures "faithful success" and "drift".
- Main contribution: A solver-grounded multi-role RL recipe that lifts a 7B model above GPT-4o-based baselines on PlanBench formalization. It makes the gap between solver success and faithful success an explicit metric.
- Experiments and results: PlanBench (BlocksWorld, Mystery BW, Logistics, Gripper), plus zero-shot ProntoQA and NATURAL PLAN (Trip, Calendar). Table 1: Ours 98.0 / 71.0 / 58.0 / 56.0, average 70.8%, against LLM+P (GPT-4o) 87 / 37 / 18 / 0, average 35.5%; ProntoQA 90.0 vs CoT 66.0. Matched budget of K=6 solver calls (Table 2 / Tables 8-9): Qwen-Self-Refine+Solver 49.8%, GPT-4o-Self-Refine+Solver 54.3% (faithful 43.0%, drift 20.8%), Ours 70.8% (faithful 66.3%, drift 6.4%, 3.2 calls on average). Table 3: solver-only RL reaches 39.8% solvability but 35.7% drift. Repair dynamics (Fig. 3, Appendix H.7): Actor alone 46.2%, then 56.5%, 63.5%, 67.5%, 69.3%, 70.8% after 1-5 repairs; the first two repairs give 17.3 of the 24.6 points. Remaining failures shift from syntax/type errors to schema and precondition/effect errors. Role ablation on Mystery BW (Table 4a): Actor only 0.0, Actor+Editor 0.0, Actor+Judge 20.5, Editor+Judge 31.5, three separate 7B models 0.0. Judge AUC 0.89 for separating faithful from solved-but-unfaithful outputs (Table 5). Compute: 8xA100, about 12,000 solver interactions, 12-16 h (Appendix A.7).
- Limitations: Author-acknowledged: none in a dedicated section. The conclusion only proposes richer interactive environments, and Sec. 3.5 notes that the Judge is reliable only when solver success and correctness rarely disagree. Reader-inferred: the train/test split on PlanBench is not stated (Appendix A lists "Environment: PlanBench" for training and PlanBench for evaluation), so in-distribution contamination cannot be ruled out; "annotation-free" applies to training only, since faithfulness is measured against reference PDDL; the Judge objective is described two ways (BCE plus band penalty in Sec. 3.4, ±1/±0.5 rewards in Appendix A.4); Fig. 3 (67.4, 69.2) and Appendix H.7 (67.5, 69.3) differ slightly; "Actor only" at 0.0 on Mystery BW sits oddly beside "Solver-only RL" at 9 on the same domain (Table 3b); the collapse of three separate 7B models to 0.0 is striking and unexplained beyond the theorem; no code; no variance across training runs (error bars appear to be binomial).
- Similarities to MA-AOS: A deterministic validator's diagnostics drive repair, as in MA-AOS's validator-feedback round. Small-vs-large comparison on the same validator: a trained 7B model beats GPT-4o with self-refine. The central caveat is the same one MA-AOS found ("valid is not the same as correct", 3 of 20 valid gemma4:31b models omit a real rule): solver success can hide semantic drift, which they measure at 20.8% for GPT-4o self-refine.
- Differences from MA-AOS: Classical single-agent PDDL with full observability and deterministic actions, versus MA-AOS's probabilistic, partially observable, multi-agent IR. Trained with PPO from pretrained weights with no SFT, whereas MA-AOS used QLoRA SFT and DSPy prompt optimization. Up to 5 learned repair steps rather than one prompted round. No execution against an environment backend beyond planner solvability.
- Capabilities they have that MA-AOS lacks: (1) RL post-training with validator reward and a learned repair policy (Editor). Not planned in MA-AOS. (2) A learned verifier (Judge) that approximates faithfulness beyond validity. Not planned; MA-AOS's rubric is hand-written. (3) Systematic faithfulness/drift metrics with a reference checker, and drift categories (goal weakening, type drift, schema drift, constraint omission). MA-AOS has a 12-point rubric and a manual "omits a real rule" audit, but no automated drift metric (not planned). (4) A matched-budget protocol for repair comparisons. Not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: Partial observability, noisy observations and hidden predicates in the generated model (IR designed and accepted in ADR T1; compiler planned). Multi-agent domains (implemented in V1; PO planned). Runtime execution with backend authority and typed discrepancy evidence (implemented). Learning or repair of the model from *execution* logs rather than solver diagnostics (planned). A small-model fine-tuning comparison at about 4B (thesis experiment).
- Does it combine multi-agent + partial observability + LLM-generated formal model? No. It has LLM-generated formal models (PDDL), but they are single-agent and fully observable. "Multi-role" refers to roles of one LLM, not to agents in the environment.
- Candidate baseline? Yes, as a method baseline for the generation/repair stage. Its "Self-Refine+Solver" protocol is essentially MA-AOS's feedback round, and its Actor/Judge/Editor RL is the obvious stronger alternative for the 4B model. Code released: no (no repository link in the paper).
- Relevance to MA-AOS: high. It is the strongest evidence in this batch that a 7B model trained with validator-grounded RL plus bounded repair can overtake a frontier model with prompted repair. It also quantifies exactly the validity-vs-faithfulness gap MA-AOS observed.

---

## How Much Heavy Lifting Can an Agent Harness Do?: Measuring the LLM's Residual Role in a Planning Agent
- arXiv: 2604.07236 (v4), URL https://arxiv.org/abs/2604.07236; authors: Sungwoo Jung (independent researcher), Seonil Son (RLWRLD.AI); first submitted 2026-04-08; status: preprint (no comment or journal_ref; OpenAlex returns only the arXiv record).
- Analysis basis: full text (abstract, Sec. 1 introduction with pre-specified criterion, Sec. 2 harness decomposition, Sec. 3 externalized harness and declarative runtime (Listing 1), Sec. 4 results (Table 3, Figs. 2-3), Sec. 5 discussion, Sec. 6 limitations, Sec. 7 conclusion and code availability, Appendices A-B).
- Problem and method: The paper asks how much of an LLM agent's competence its "harness" carries. It decomposes a planning harness for noisy Collaborative Battleship (8x8 board, observation noise ε=0.1, 40 shots, 15 questions) into four layers on a shared 500-particle Metropolis-Hastings posterior. L1 is belief-only greedy shooting. L2 adds declarative planning, scoring shots and questions with a `sim.next` one-step posterior-collapse preview. L3 adds symbolic reflection: a confidence gate built from prediction-error and calibration-error EMAs triggers guarded, LLM-free revision presets. L4 lets an LLM (gemma4:e4b via Ollama) write the revision patch when the same gate opens. The layers are written in a non-Turing-complete declarative runtime (typed state, computed properties, guarded actions, patches), so single-layer ablations are well-posed. "Heavy lifting" is pre-specified as the single largest positive marginal on win rate.
- Main contribution: A methodology for measuring the LLM's marginal role inside a harness. In this domain, declarative planning carries the heavy lifting and the LLM is a sparse, bounded residual.
- Experiments and results: 54 games (18 boards x 3 seeds), Wilson 95% CIs (Table 3). L1 50.0% win rate (F1 0.522). L2 74.1% (F1 0.539): +24.1 pp with zero LLM calls, the only non-overlapping CI. L3 57.4% (off) / 55.6% (on). L4 53.7% with the LLM invoked on 4.3% of turns (F1 0.557, +0.005 over L3). LM-only captains with no posterior: gemma3n:e4b (about 4B) 0.0% wins, F1 0.263; Llama-4-Scout (109B MoE) 0.0%, F1 0.353; gpt-5-nano 29.6%; gpt-5-mini 77.8%. The authors conclude "Model size is not the missing ingredient—inference-time reasoning is" (Sec. 4). Symbolic reflection has signed per-board effects of up to ±0.140 F1 that cancel to -0.001 in aggregate (Fig. 3). At 18 games, τ=1.0 had the best win rate (61.1%); at 54 games it reversed (Appendix A, Table 4).
- Limitations: Author-acknowledged (Sec. 6): a single domain that favours MCMC and simulation-based planning; small n (54) and instability from 18 to 54 games; the symbolic preset library is a first calibration pass; one LLM (described there as "one locally served 9B model (gemma4:e4b)") with a sparse threshold sweep; the question-policy change confounds the L2-to-L3 comparison; the board suite is a reimplementation, and a gap remains to the published Bayesian harness (F1 0.764, Sec. 5). Reader-inferred: the LLM never constructs the belief or the model, so the "residual role" conclusion only covers revision patches inside a hand-written planner; L2's lead partly reflects asking more questions (11.9 vs about 8), which the authors address only by argument.
- Similarities to MA-AOS: Strongly aligned with MA-AOS's architecture. Symbolic-primary decision making, with the LLM as an advisory or gated residual (MA-AOS `symbolic_primary` and `advisory_two_track` policies, implemented). An explicit posterior over hidden state, not left to the LLM (MA-AOS plans an exact Bayes belief update). Typed state and guarded actions (MA-AOS's typed skill IR and typed contracts). A prediction-error-triggered revision gate (cf. MA-AOS's typed discrepancy evidence, three-strike threshold and recovery provider, implemented; a likelihood-based discrepancy is planned). Same small local model family and runtime: gemma4:e4b via Ollama.
- Differences from MA-AOS: No LLM-generated model: the world model and planner are hand-written. Single captain; the "collaborative" spotter role is only the source of question answers. The revision patches tune policy parameters, not the world model. No fine-tuning.
- Capabilities they have that MA-AOS lacks: A pre-registered layer-ablation protocol that measures the LLM's marginal contribution and invocation rate. MA-AOS has two policies but no layered marginal analysis (not planned). Question-asking and information-gathering actions chosen by expected posterior collapse. Not planned (MA-AOS's planned SARSOP policy gets information value implicitly from the POMDP solution).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: LLM generation of the formal model (thesis experiment); offline-solved POMDP policies via SARSOP (planned); multi-agent coordination through joint skills (implemented, V1); backend-authority execution with separate typed evidence channels (implemented); model learning and repair from execution data (planned).
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. Partial observability is central (noisy observations, posterior). Multi-agent appears only through the collaborative question-answer framing. No LLM-generated formal model.
- Candidate baseline? No, but the ablation protocol is reusable for MA-AOS's NL-track evaluation. Code released: yes, https://github.com/manifesto-ai/core (runtime) and https://github.com/eggplantiny/battleship-manifesto (evaluation harness) (Sec. 7).
- Relevance to MA-AOS: medium. It independently supports MA-AOS's symbolic-primary design and the decision to keep belief tracking outside the LLM, using the same gemma4:e4b. It also warns that, for size comparisons, reasoning mode matters more than parameter count.

---

## WALL-E 2.0: World Alignment by NeuroSymbolic Learning improves World Model-based LLM Agents
- arXiv: 2504.15785 (v1), URL https://arxiv.org/abs/2504.15785; authors: Siyu Zhou, Tianyi Zhou, Yijun Yang, Guodong Long, Deheng Ye, Jing Jiang, Chengqi Zhang (UTS, UMD, Tencent); first submitted 2025-04-22; status: peer-reviewed at NeurIPS 2025 (evidence: the OpenAlex record DOI 10.52202/085713-2192, "Advances in Neural Information Processing Systems 38", titled "WALL-E: World Alignment by NeuroSymbolic Learning improves World Model-based LLM Agents", lists arXiv 2504.15785 as a location. The arXiv v1 analysed here is marked "Preliminary work"; the camera-ready may differ).
- Analysis basis: full text of arXiv v1 (abstract, Sec. 1 introduction, Sec. 2 related work, Sec. 3 method: four-stage neurosymbolic learning and LLM-based MPC, Algorithms 1-3, Sec. 4 experiments (Tables 1-5, Figs. 4-6), Sec. 5 conclusion, Appendix D learned rules (excerpt), Appendix E benchmark/method setup, Appendix F limitations).
- Problem and method: An LLM's prior dynamics knowledge can disagree with a specific environment ("world alignment"). WALL-E 2.0 runs an LLM agent and an LLM world model in a model-predictive-control loop. The world model predicts whether a proposed action will succeed; activated code rules override it and return feedback and suggestions, and the agent replans until the action passes (Alg. 2). After each step, a four-stage neurosymbolic learning procedure runs. (1) It compares real and predicted transitions and classifies mispredictions. (2) An LLM induces action rules, a knowledge graph of require/consume relations and a scene graph that complements partial observations. (3) An LLM translates these into Python code rules returning (feedback, suggestion, flag). (4) It prunes the rule set by greedy maximum coverage of mispredicted transitions; rules that mispredict when active are removed (Appendix E.3).
- Main contribution: Training-free alignment of an LLM world model by learning executable symbolic rules from mismatches between predicted and real transitions, used inside an LLM-driven MPC agent.
- Experiments and results: Mars (Crafter variants with counter-commonsense rules), 9 trials, GPT-4 backend, 5 learning episodes (Appendix E.1). Average reward 6.7 and score 15.3% (Table 1), against IfR 5.5 / 7.4 and DreamerV3 7.9 / 10.3. DreamerV3 used 1M environment steps vs 5,600 (Sec. 4.3). ALFWorld, 134 test tasks, GPT-3.5-Instruct backend (Appendix E.2): 98% success (Table 2) vs RAFA 95, WALL-E 1.0 95, AdaPlanner 91. The rule cover rate of initial LLM mispredictions rises from 0.0% to 92.3% over 5 iterations, with reward rising from 3.6 to 6.7 (Fig. 6). Ablations: rules-only 5.1 / 8.3% / 95%; KG/SG-only 4.4 / 5.2% / 88%; both 6.7 / 15.3% / 98% (Table 3). Without pruning, reward 1.5 and score 1.6% (Table 5). Symbolic knowledge in the world model helps more than in the agent (Table 4).
- Limitations: Author-acknowledged (Appendix F): only simple transition-feasibility rules; it cannot handle stochastic dynamics ("Our current rule learning process cannot handle such randomness, typically classifying these scenarios as failures"); gains are smaller when several mechanics change at once (Sec. 4.3); high variance in the Survival setting. Reader-inferred: the abstract's "16.1%-51.6% of success rate" refers to reward/score metrics in the body, not success rate; WALL-E 2.0 is not best in every Mars setting (e.g. Terr.Surv. reward 5.5 vs IfR 6.8 and ReAct 6.7; Terr.Task. score 4.7 vs IfR 7.1, Table 1); different backends per benchmark (GPT-4 vs GPT-3.5-Instruct) and baselines copied from prior work (asterisks) limit comparability; the world model is reduced to binary success/failure prediction (Sec. 3.1.1), so effects on state are not learned.
- Similarities to MA-AOS: The closest precedent for MA-AOS's *planned* learning and repair. Both detect mismatches between model-predicted and actual outcomes (MA-AOS implements `ExecutionDiscrepancy` evidence today) and turn them into model corrections that are validated before being kept (WALL-E removes rules that mispredict and prunes by coverage; MA-AOS plans typed patches that stay provisional until held-out likelihood improves, with rollback). Both treat the environment as authoritative. Both keep a symbolic layer that overrides the LLM.
- Differences from MA-AOS: Deterministic rules only; MA-AOS plans a statistical fitter for probabilistic outcome parameters and noisy observations. Rules are LLM-written Python checks over observations, not patches to a declarative POMDP IR solved by SARSOP. The planner is an LLM in an MPC loop, not an offline POMDP policy. Single agent. Acceptance is by coverage of mispredictions, not held-out likelihood.
- Capabilities they have that MA-AOS lacks: Online induction of *new* rules and graphs (structure) from interaction in open-world benchmarks. MA-AOS plans structure learning only for an injected missing dependency. Maximum-coverage rule pruning. Not planned. Scene-graph memory for partial observations. Not planned; MA-AOS uses an exact belief instead.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: Probabilistic outcomes and per-channel noisy observations in the model (IR accepted, compiler planned). Held-out-likelihood acceptance and rollback of patches (planned). Exact belief update and SARSOP policies (planned). Multi-agent domains (implemented V1; PO planned). Typed separation of execution discrepancy, track divergence and infrastructure faults (implemented). LLM generation of the initial formal model (thesis experiment).
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. POMDP framing with partial observations, and LLM-generated executable rules learned from interaction. Single agent, deterministic rules, no explicit belief.
- Candidate baseline? Partly. It is a reasonable comparison point for MA-AOS's planned repair stage (rule learning from mismatches vs parameter fitting from logs), at least on deterministic failure modes such as the designed door jam. Code released: yes, https://github.com/elated-sawyer/WALL-E (front page and arXiv comment).
- Relevance to MA-AOS: high. It already does "repair a model from execution mismatches" with an LLM and code, so MA-AOS's novelty there must rest on the probabilistic, likelihood-validated and declarative-IR aspects, which are currently only planned.

---

## CoEx -- Co-evolving World-model and Exploration
- arXiv: 2507.22281 (v1), URL https://arxiv.org/abs/2507.22281; authors: Minsoo Kim, Seung-won Hwang (Seoul National University); first submitted 2025-07-29; status: peer-reviewed at Findings of EMNLP 2025 (evidence: OpenAlex record DOI 10.18653/v1/2025.findings-emnlp.1179 with the same title. The arXiv v1 is the review-period version: "Code will be publicly released after blind review").
- Analysis basis: full text (abstract, Sec. 1 introduction, Sec. 2 related work (Fig. 1, Table 1), Sec. 3 background, Sec. 4 method (Planner, Actor, Adaptive Belief State), Sec. 5 experiments (Tables 4-6, RQ1-RQ3), Sec. 6 conclusion, Limitations, Appendix A.1-A.2 algorithms and symbolic-memory implementation, A.4-A.5).
- Problem and method: CoEx is a hierarchical LLM agent. A subgoal-level Planner reasons over an explicit "neurosymbolic belief state" and issues subgoals, including exploratory ones. An Actor executes each subgoal with a ReAct loop (at most 35 steps) using a subgoal skill library. After each subgoal the belief state is updated in two parts. Object-oriented symbolic memory in Python tracks locations, inventory and objects from actions and observations. Structured textual memory is updated by a two-stage LLM verification (QA about outcomes and surprises) and synthesis (status, justification, learned facts). The symbolic-memory code per domain was written with Gemini 2.5 Pro from example trajectories and then manually revised (Appendix A.2). All runtime components use GPT-4o-mini.
- Main contribution: An agent design in which planning conditions on a persistent, online-updated explicit belief state, combining code-based state tracking with LLM-synthesized facts.
- Experiments and results: ALFWorld unseen split (Table 4): 93.28% vs WALL-E 95.00%, AdaPlanner 91.79%, Reflexion 88.06%, ReAct 61.94%. PDDL from AgentBoard, Gripper and Blocksworld (Table 5): average success/progress 73.3% / 92.8% vs HiAgent 66.7% / 82.7% and ReAct 60.0% / 81.3%. Jericho, 20 games (Table 6): success 25% vs 10%, progress 55.5% vs 36.4% against ReAct only. Cost: about 70% of tokens are spent in the Actor (Sec. 5.4).
- Limitations: Author-acknowledged (Limitations): abrupt environment shifts may need new strategies; larger tasks need memory pruning and abstraction. They note that LLM QA may introduce inaccuracies, but say these can be repaired later (Sec. 5.5). Reader-inferred: Sec. 5.2 claims "the highest total success rate of 93.28%" while the same table lists WALL-E at 95.00%; Jericho and PDDL compare against only one or two baselines, and task counts per PDDL domain are not stated in the sections read; the "code-based symbolic memory" is written once per domain by a frontier LLM with manual fixes and is not learned online, so the online adaptation is entirely textual; a single LLM (GPT-4o-mini) and no variance reported.
- Similarities to MA-AOS: An explicit, inspectable state representation separates factual state tracking (code) from LLM inference, like MA-AOS's symbolic twin plus advisory NL track (implemented). Plans adapt every cycle to the updated state (MA-AOS re-plans every cycle, implemented). Subgoal outcome verification resembles MA-AOS's discrepancy checks.
- Differences from MA-AOS: The "belief state" is a deterministic record plus natural-language facts, not a probability distribution. No formal transition or observation model is generated or solved. The LLM is the planner. Single agent.
- Capabilities they have that MA-AOS lacks: Exploration subgoals planned explicitly by the LLM. Not planned (MA-AOS relies on the POMDP solution for information gathering). Online accumulation of free-text "learned facts". Not planned.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: A probabilistic belief with exact Bayes update (planned); a formal model compiled to tables and solved offline (planned); backend authority with typed evidence channels and fail-closed fault routing (implemented); multi-agent joint skills (implemented); learning model parameters with likelihood-based acceptance (planned); LLM generation of the formal model with validator repair (thesis experiment).
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. POMDP framing with an explicit belief state and LLM-written (offline, manually revised) state-tracking code, but single agent and no formal transition or observation model.
- Candidate baseline? No. Code released: not in the arXiv version ("Code will be publicly released after blind review", footnote 1); no link given.
- Relevance to MA-AOS: medium. It is a peer-reviewed precedent for an explicit, code-plus-LLM belief state updated after execution. It does not touch formal model generation or probabilistic repair.

---

## FactorSmith: Agentic Simulation Generation via Markov Decision Process Decomposition with Planner-Designer-Critic Refinement
- arXiv: 2603.20270 (v1), URL https://arxiv.org/abs/2603.20270; authors: Ali Shamsaddinlou, Morteza NourelahiAlamdari; first submitted 2026-03-15; status: preprint (no comment or journal_ref; OpenAlex returns only the arXiv record).
- Analysis basis: full text (abstract, Sec. 1 introduction, Sec. 2 related work, Sec. 3 background (factored POMDP, planner-designer-critic), Sec. 4 method, Sec. 5 formal framework incl. Proposition 1, Sec. 6 implementation, Sec. 7 experiments (Tables 1-3), Sec. 8 discussion with limitations, Sec. 9 conclusion, Appendices A-B).
- Problem and method: FactorSmith generates playable 2D game simulations (PyGame) from about 10-sentence descriptions. It follows FactorSim: the specification is decomposed by chain-of-thought into steps, and each step selects only the state variables in its scope (a "factored POMDP" used for context reduction) before generating controller, model (transition) and view (observation/rendering) functions. Each sub-step is run by a planner-designer-critic trio (OpenAI Agents SDK). The designer proposes a function, the critic gives rubric scores from 0 to 10 per category with feedback, and the planner accepts, requests revision or rolls back to the best checkpoint when the total score regresses. Session state is kept in SQLite with snapshot/restore and retry on sanity-check failure.
- Main contribution: Combining factored context selection with critic-driven iterative refinement and checkpoint rollback at every generation step, released as open source.
- Experiments and results: PyGame Learning Environment, 8 games, system-test pass rate (Table 1): FactorSmith 0.82 / 0.74 / 0.52 / 0.81 / 0.68 / 0.85 / 0.70 / 0.50 vs GPT-4 FactorSim 0.78 / 0.66 / 0.44 / 0.78 / 0.61 / 0.81 / 0.62 / 0.44. Baseline numbers are reproduced from Sun et al. 2024. Ablation averaged over games (Table 2): full 0.70; without critic 0.63; without rollback 0.66; without factorization 0.58; without both 0.46. Runtime success: 0.92 full. Tokens (Table 3): 89K/31K input/output vs FactorSim 52K/18K, about 1.7x.
- Limitations: Author-acknowledged (Sec. 8): inherits the 2D PyGame-only scope; added latency and cost; the critic is an LLM judgment that "occasionally gives inflated scores to plausible-looking but subtly incorrect code"; future work should add execution feedback. Reader-inferred: the LLM used by FactorSmith itself is never stated, while all baselines are GPT-4 numbers copied from FactorSim, so the comparison may confound model version; no runs, seeds or variance; Sec. 7.2 says FactorSmith "outperforms all baselines across all eight games", but Table 1 shows GPT-4 Self-Debug higher on Pong (0.75 vs 0.68); compilation rate is listed as a metric but not reported; "POMDP" is a structuring device for code context, not a model that is solved or used for planning; Proposition 1 is true by construction of the rollback rule.
- Similarities to MA-AOS: An LLM generates a factored model of an environment (state variables, transition, observation functions), which is conceptually close to MA-AOS's factored IR and planned DBN view. Iterative generate-critique-revise is related to MA-AOS's validator-feedback round.
- Differences from MA-AOS: The critic is an LLM with rubric scores, not a deterministic validator. The output is imperative game code for RL simulation, not a declarative POMDP for planning. No small models, no fine-tuning, no execution loop, no repair from runtime evidence. Single-player games.
- Capabilities they have that MA-AOS lacks: Per-factor scoped generation (each LLM call sees only the variables in scope). Not planned in MA-AOS, whose G0 generates the whole model in one output. Checkpoint rollback during generation. Not planned for generation, although MA-AOS plans rollback of runtime model patches.
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: A deterministic validator and rubric as the acceptance criterion (thesis experiment); small-vs-large model and fine-tuning comparison (thesis experiment); probabilistic outcomes and observations with belief-based planning (planned); a runtime with backend authority and typed evidence (implemented); learning and repair from execution data (planned); multi-agent domains (implemented V1).
- Does it combine multi-agent + partial observability + LLM-generated formal model? Partly. An LLM-generated factored environment model, but single-player PLE games, partial observability only nominal (rendering as the observation function), and code rather than a formal model.
- Candidate baseline? No. Code released: yes, https://github.com/alishams21/factorsmith (Sec. 1 footnote 1).
- Relevance to MA-AOS: low. It shows that factor-scoped generation and critic loops help frontier-model code generation, and it warns that LLM critics inflate scores, which supports MA-AOS's deterministic validator. It is otherwise far from MA-AOS's setting.

---

## Debugging code world models
- arXiv: 2602.07672 (v2), URL https://arxiv.org/abs/2602.07672; authors: Babak Rahmani (Tübingen AI Center / Microsoft Research); first submitted 2026-02-07; status: preprint (arXiv comment: "8 pages, 4 figures, under review in conference"; OpenAlex returns only the arXiv record).
- Analysis basis: full text (abstract, Sec. 1 introduction, Sec. 2 background, Sec. 3 code-benchmark evaluation (failure families, composition, decomposition interventions, tokenization), Sec. 4 long-horizon state tracking (Code S5), Sec. 5 related work, Sec. 6 discussion and conclusion, appendix overview and Appendix C setup).
- Problem and method: The paper diagnoses failure modes of "Code World Models" (CWM, Copet et al. 2025): LLMs trained on Python execution traces that predict the next executed line (action) and a full runtime-state snapshot. It evaluates CWM on CruxEval-O and HumanEval as execution probes, on controlled functional-composition tests across data types, on a semantics-preserving code-decomposition intervention, and on a Code S5 permutation-tracking benchmark (5 variables, 8-128 swaps) with and without teacher forcing of the action. GPT-5 is the baseline.
- Main contribution: Evidence that CWM errors concentrate in (i) token-budget truncation from dense traces and (ii) string-valued state, attributed to subword tokenization. Long-horizon degradation is driven by hallucinated actions, not by state updates.
- Experiments and results: Table 1: CruxEval-O (800) 85.0% correct, 14.2% incorrect, 0.8% truncated, 90.4% after intervention; HumanEval (723) 91.4% / 4.5% / 4.1%, 92% after intervention. Composition Zoo (non-string, depth 5, 10 samples per category): 100%. String composition: 75% at depth 2 down to 25% at depth 5 (100 per depth). Strings are 73% of CruxEval-O failures while making up 46% of outputs (Sec. 3). Code S5: with teacher forcing CWM keeps 90% at 128 steps, while baseline CWM and GPT-5 collapse beyond 64 steps (Sec. 4.2, Fig. 1).
- Limitations: Author-acknowledged (Sec. 3.3, Sec. 6): the decomposition intervention does not scale (it lengthens traces); trade-offs of dense supervision are left unresolved; the analysis will be open-sourced in the future. Reader-inferred: a single model (CWM) with no size comparison; small controlled samples (10 per Composition Zoo category); the number of S5 samples per length is not stated in the sections read; the tokenization explanation rests on illustrative examples rather than a controlled tokenizer ablation.
- Similarities to MA-AOS: A general caution that LLMs used *as* simulators drift over long horizons through action errors. This indirectly supports MA-AOS's choice to keep state tracking and belief update in exact symbolic code, with the backend as authority (implemented in V1; exact belief planned).
- Differences from MA-AOS: Studies LLMs simulating program execution, not LLMs generating formal models for planners. No agents, no planning, no partial observability.
- Capabilities they have that MA-AOS lacks: Teacher-forcing diagnosis that separates action errors from state-update errors. Not planned (not applicable to MA-AOS's design).
- Capabilities MA-AOS has (implemented) or plans (say which) that they lack: All of MA-AOS's model-generation, validation, execution-monitoring and (planned) POMDP/repair capabilities. The paper has no counterpart to any of them.
- Does it combine multi-agent + partial observability + LLM-generated formal model? No.
- Candidate baseline? No. Code released: no ("We will open-source our analysis across all datasets in the future", Sec. 1).
- Relevance to MA-AOS: low. Its only bearing is the general argument against using an LLM as the state simulator in a long-horizon loop, which MA-AOS already avoids.

---

## Batch D summary

- **Small-model fine-tuning reliably improves structure, not semantics; the frontier gap persists.** The pattern MA-AOS reports (gemma4:e4b: 0 valid zero-shot and with DSPy/GEPA; 9.8/12 structure after LoRA but no fully valid model; gemma4:31b valid) matches the GameCWM distillation study, which is multi-agent and imperfect-information like MA-AOS. There, Qwen2.5-3B after SFT+GRPO rises from 77.5% to 86.3% on static checks but only from 8.5% to 14.4% on semantics, and from 3.3% to 5.3% on information consistency, against 98.4% / 33.8% / 14.0% for zero-shot GPT-4o (2605.24375, Table 3). SFT alone can even hurt on an unseen game (Gin Rummy 49.7% to 31.4%, Table 4). MA-AOS's 4B result is therefore an expected outcome in the literature, not an anomaly. The thesis should present it as consistent with prior evidence rather than as a novel negative finding.
- **Validator-grounded RL is the main lever MA-AOS has not tried.** Two papers get their gains for small models from reinforcement learning with the verifier as reward: GRPO on top of SFT (2605.24375), and pure PPO with Actor/Judge/Editor roles that lifts Qwen2.5-7B to 70.8% vs 54.3% for GPT-4o with prompted solver repair under a matched budget (2608.21897, Table 2). MA-AOS already has the needed ingredients (a deterministic validator, a 12-point rubric, a feedback round). An SFT-then-GRPO run on the T1 IR is the natural follow-up for gemma4:e4b, if the owner wants it, and these papers are the baselines it would be measured against. Note that 2608.21897 is unreviewed and does not state its train/test split.
- **One feedback round capturing most of the gain is consistent with prior work, and so is "valid but wrong".** In 2608.21897 the first repair adds about 10 points and the first two add 17.3 of the 24.6-point repair gain (Fig. 3, Appendix H.7). That fits MA-AOS's 31B model reaching 20/20 valid after one round. The same paper measures 20.8% semantic drift among solver-successful GPT-4o self-refine outputs. MA-AOS's 3 of 20 valid-but-rule-omitting models (15%) are in the same range, though the tasks differ. The thesis should report a drift- or faithfulness-type metric alongside validity, and should test whether feedback also helps the LoRA 4B model, which the baseline document does not report.
- **Parameter count alone is a weak explanatory variable.** The harness study finds a non-reasoning 109B MoE at 0% wins below a no-LLM belief baseline, and concludes that reasoning mode, not size, was the missing ingredient (2604.07236, Table 3). In goal translation, Gemini 2.5 Flash beats Gemini 2.5 Pro (2609.18731, Table 1). MA-AOS compares two models with n=10-20 and should frame the result as gemma4:e4b vs gemma4:31b under its protocol, not as a size law. It should also state which parameter count it uses for "e4b", since 2604.07236 calls gemma4:e4b a "9B model" while MA-AOS says "about 4B".
- **Model repair from execution mismatches already exists, but only in deterministic or textual form.** WALL-E 2.0 (NeurIPS 2025 per OpenAlex) learns executable rules from predicted-vs-real transition mismatches, removes rules that mispredict and prunes by coverage, raising coverage of LLM mispredictions from 0% to 92.3% (Fig. 6). It explicitly cannot handle stochastic outcomes (Appendix F). CoEx (Findings of EMNLP 2025) updates an explicit belief state online, but the update is textual and the state tracker is hand-revised code. MA-AOS's planned statistical fitting of probabilistic parameters, held-out-likelihood acceptance and rollback of typed IR patches is not present in this batch. That claim is defensible only once implemented; as of 82ac95e it is planned, and WALL-E must be cited as the closest precedent.
- **Supporting evidence for MA-AOS's runtime architecture.** The harness decomposition (same gemma4:e4b via Ollama) finds that declarative planning over an explicit posterior gives the largest gain (+24.1 pp) with zero LLM calls, while LLM revision fires on 4.3% of turns with a bounded effect. "Debugging code world models" shows LLM simulators failing over long horizons mainly through hallucinated actions. Both support keeping the belief and model execution symbolic, with the LLM as model author or advisor (MA-AOS: implemented symbolic-primary loop; exact belief update planned).
- **Novelty check: no paper here combines cooperative multi-agent, POMDP, an LLM-generated declarative model, an offline solver and execution-driven repair.** The closest is 2605.24375: multi-player imperfect-information games, LLM-written executable models, 3B distillation. It undercuts any MA-AOS claim to be first at small-model generation of multi-agent, partially observable world models. It does not cover declarative IR, solver-backed planning, runtime monitoring or repair, which is where MA-AOS's distinct contribution lies, part implemented and part planned.

