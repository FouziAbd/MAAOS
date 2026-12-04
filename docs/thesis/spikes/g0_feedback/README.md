# G0 validator-feedback round (thesis phase T2e)

Spike code, **opt-in only** (`MAAOS_LIVE_LM=1`, local ollama with cloud access); nothing here runs in
the offline suite. It takes the stored first replies of the T2d run (`../g0_structure/results/`) and,
for each reply that is not valid against the T1 rules, sends the model back its prompt, its own reply
and the checker's exact error list, asking it to fix only those problems (up to 3 rounds, same seed,
temperature and mode). The feedback message also repeats three fixed reminders of the commonest rules
(a decision list ends in an unconditional case; `equals` is an atom; where `*` is allowed).

```bash
cd docs/thesis/spikes/g0_feedback
MAAOS_LIVE_LM=1 python feedback_round.py --model gemma4:31b-cloud --rounds 3
MAAOS_LIVE_LM=1 python feedback_round.py --model gemma4:31b-cloud --rounds 3 --free-text
python feedback_round.py --summary
```

`results/<model dir>/seedNN.json` holds every round (reply, validity, rubric, problems);
`results/table.md` the summary.

Result (2026-12-04, gemma4:31b-cloud): all 20 replies valid after **one** feedback round (JSON mode
4 -> 10 of 10, free text 7 -> 10 of 10; 9 feedback calls of 5.5-8.1 s). Three of the 20 final models are
valid but omit the corridor refusals (rubric 11 of 12): valid against the rules is not the same as
equal to the true model. See `docs/thesis/THESIS_IMPLEMENTATION.md`, Phase T2e.
