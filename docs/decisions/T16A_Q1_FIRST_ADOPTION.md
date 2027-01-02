# ADR-T16A-Q1 — The first adopted change against the horizon, on the stored evidence of T15 final

- Status: Accepted 2027-01-02 (project owner). This is the design approval. The decisions QD1 to
  QD7 are made as recorded in "Decisions of the project owner", and four clarifications of the
  closing outside review are incorporated at the owner's instruction (listed there). Approved in
  scope: gate G-16A-Q1; the three read permissions Q-P1, Q-P2 and Q-P3 under the matrix of
  decision 4; the paths of the section "Scope". Not authorised: any other reading of a stored
  T14, T15 or T16A file; a run of a learner, a solve, a deployment or a live request; a
  prospective comparison or any work on it; a message to supervision; a change to a result, a
  gate, a threshold or a verdict of T14, T15 or T16A; the merge; the acceptance of the part as
  delivered
- **Merged (pull request #60, `0d385c1`) and accepted as delivered, 2027-01-02 (project owner).**
  G-16A-Q1 is met. The decision and what it covers are in the running record, "Owner decisions
  (2027-01-02, acceptance of T16A-Q1)"
- Phase: T16A-Q1, a post hoc census added beside T16A, which is a planning part of T16
  (`docs/thesis/DBN_LEARNING_ROADMAP.md`, "T16 and T17 before submission: five parts"). ADR
  `docs/decisions/T16A_REPAIR_DIAGNOSIS.md` stays as it is, with its verdict
- Gate: G-16A-Q1, defined in decision 10
- Baseline: `main` at the merge of pull request #59, `2942a1c`, whose tree is that of `b42de0a`
- Run as `CLAUDE.md` sets out: one written brief and one round of code for each subtask, one
  closing read whose questions ask for a built and run case against each guarantee, one audit of
  the numbers on the final wording, and a stop for the project owner at the end

**Disclosure.** Drafted by an AI system under the project owner's direction and reviewed in two
rounds by a separate AI system, after two earlier rounds on the plan it came from. These reviews
are no human peer review and no verification of a proof. Agreement between two AI systems is no
evidence. The closing review reproduced the enumerations of decisions 2, 5 and 6 as symbolic
calculations; no real output was tested, and no stored result was opened by either system for
this record.

**Marks.** **[S]** read in the repository at the baseline, in source or in a record; **[I]** from
Git tree metadata (names, sizes and identities only); **[V]** a figure of a committed result that
the verification and audit of T16A covered, cited with its place in the running record; **[R]**
a figure of the running record; **[D]** a derivation of this record; **[A]** an assumption;
**[C]** not known until the authorised work opens the contents.

---

## Context

**The open question.** T16A was accepted at the profile Minimum on 2027-01-02. Its question "should
a learner stop, continue on all data or continue on fresh data after an accepted change" stays
open [R: "Owner decisions (2027-01-02, acceptance of T16A at the profile Minimum)"]. The stored
runs cannot choose among the three. They can say one part of it exactly, and that part is not in
the record: in each stored unit, what the family status of the structure was after the first
adopted change, and what it was at the horizon.

**Why a stored run holds that.** A learner that stops after its first adopted change keeps that
structure to the horizon. Up to that change it is the same run as the learner that continues. So
the structural status of the stopping learner at the horizon is the status the stored run had
right after its first adopted change. Nothing after that look is needed for it, and the limit of
ADR T16A, decision 2.7, is kept: for everything else (return, fitted values, what the stopping
learner would have collected) the reading ends at that look.

**What the published counts already fix [V, D].** T15 final, stratum E, 740 units an arm. E is the
number ever recovered, H the number recovered at the horizon. For its START arm T15 reports no
recovery on this stratum [R: the summary of T15, "The arms"], which is the ground for reading
every start as outside the true family. A unit whose first recovery is at 10 episodes therefore
changed at its first look and recovered there. The others that recovered may have changed before
without recovering; their number is not published.

| Arm | E | H | Recovered after the first change | H less that number |
|---|---:|---:|---:|---:|
| S0 (factor 19) | 681 | 499 | 349 to 681 | −182 to +150 |
| S0-100 | 714 | 701 | 361 to 714 | −13 to +340 |
| S0-1000 | 715 | 715 | 362 to 715 | 0 to +353 |
| S0-10000 | 708 | 708 | 362 to 708 | 0 to +346 |

The ranges are logical bounds from aggregates, in units, with no confidence level. At 1,000 and
10,000 the signed count cannot be negative; it may be zero. At 19 and 100 its sign is open. This
part makes the one count an arm that closes each range.

**What the stored files hold for it [S].** A successful look publishes one deployment. Its row in
`deployments.jsonl.gz` holds the receipt, the record and the bodies: the look's events whole, then
the digest of the look's own record (`tests/t15_eval.py::unit_part`). An event carries the number
of its look. The record holds a digest of the written document, which has no parameter value
(`pomdp/deployment.py::written_form`; `tests/t15_eval.py`, `text`). `unit_arms.jsonl.gz` lists
every look taken with its end, whether it failed and the sequence number of the deployment in
force after it. The family flag of every look is in T16A's verified result `d1_final.json`
(`look_ends`, `recovered_at_look`).

---

## Decisions

### 1. Question, claim, and what may be concluded

**Question.** In the stored units of T15 final, stratum E, under each of the four historical arms:
in how many units was the structure family-equivalent after the first adopted change, and of
these and of the others, how many were family-equivalent at the horizon?

| May be concluded | May not be concluded |
|---|---|
| For each arm, and for each arm and start: the five cells of decision 2, which partition the units. For each arm: the two counts that lie inside cells | Anything about a learner that scores on later records |
| Inside one arm: that the structure at the horizon was family-equivalent in more, in fewer or in as many stored units as the structure after the first adopted change | That one policy is better. Anything about new streams or other starts: the set is a census with unequal numbers of units a start [S: `tests/t15_data.py::final_units`] |
| That a case exists (a unit recovered at its first change and not at the horizon; a unit completed later) | The return of a learner that stops, or what it would have collected (ADR T16A, 2.7) |
| How many of the units lost at the horizon had returned in between | Why a unit was lost or stayed lost. A difference between factors. A rate of loss as a probability |

The result is the family status on stored histories. It is none of structural recovery, equality
of meaning or planning performance of a method (rule 5 of `research-integrity.md`). It is added
after registration, post hoc, and changes no verdict of T15 or of T16A.

### 2. Definitions

**Population Q, by rule.** The rows of `body.rows["unit-arm"]` of the pinned `d1_final.json` whose
`arm` is `S0`, `S0-100`, `S0-1000` or `S0-10000` and whose `stratum` is E. Expected: 740 distinct
units, the same units and the same start for each unit in the four arms, 30 starts, 2,960
unit-arms, no key twice [V for the counts; rule 1 checks them]. The keys are first materialised
at S5, after the byte checks of S4; no list of keys is written into the protocol. D1 is the
authority for membership: the T15 files also hold units of other strata under the same arm names
[S: `final_units`, and the arms added "on every unit with S0"], and those rows are passed over.
The arm S1 is not in Q (QD5).

**Deployments and looks [S].** The deployments of a unit-arm are numbered from 1 by
`receipt.sequence`. Deployment 1 is the start model before the first episode and has no bodies.
Every later deployment is published by one successful look, changed or not, so a successful look
without a change still advances the sequence. A failed look publishes nothing and leaves the
deployment before it in force (`pomdp/session.py::_abort`, `deploy`); in `unit_arms` it carries
the sequence in force, so a failed first look carries 1. The number of a look is the count of
looks taken before it, failed ones included (`_taken`, `_look`), and every event carries it as
`look`. Looks are taken at the seven scheduled ends 10, 20, 40, 80, 160, 320, 640 and, for these
arms, at other points of the grid 10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 480, 640 when the
deployed model contradicts a record (`_due`). D1 lists all looks taken in increasing order of
their ends (`tests/t16a_t15.py::unit_arm`), so look number j is position j of `look_ends` [D].

**The first adopted change.** The first deployment after the first that has a body of kind
`change`. Under a historical rule every step of the search is one `change` event followed by one
`status` event, permanent at once (`tests/t15_runs.py::historical`). A look with at least one step
ends on a written document other than the one it began with: each step has fewer contradicted
records, or as many and a weight more than c times the old one with c at least 1, on evidence
and a price reference fixed for the look, so the search cannot come back to the document it
entered with [S: `pomdp/order_c.py::order`, `pomdp/learn.py::_Rule.best`; D]. So the same
deployment is the first whose document digest differs from that of the deployment before it. A
unit-arm without such a deployment made no change.

**Cells.** Let j be the position of the look of the first adopted change, f_j the flag of
`recovered_at_look` at j and f_last the flag at the last look. The five cells partition the units.

| Cell | Condition |
|---|---|
| z, no change | no deployment with a change |
| a, recovered first and at the horizon | f_j and f_last |
| l, recovered first and not at the horizon | f_j and not f_last |
| g, not recovered first, recovered at the horizon | not f_j and f_last |
| b, not recovered first and not at the horizon | not f_j and not f_last |

Two counts lie inside cells and are not further cells: x, the units of g and b that were
recovered at some look (all of g, and part of b); and the units whose first adopted change is the
last look, which can only be in a or b. Cells are assigned in the outcome passes only.

**Readout.** a + l is the number of units whose structure was family-equivalent after the first
adopted change. a + g is the number at the horizon. g − l is the signed balance inside the arm; a
unit without an adopted change contributes zero to it. g − l = x − (E − H) [D: it holds history
by history in all 1,092 histories of one to six looks].

**Full census.** No partial result is reported. A missing structural link stops the work at S5,
before a flag is used. An inconsistent flag, a changed input or a failed reconciliation found
later stops the work at the step that finds it. The evidence of the stop is kept, and neither a
partial table nor another gate is made after a flag has been seen. It is not claimed that S5
finds every unit that cannot be classified.

### 3. Statistics

Decision 2.6 of ADR T16A, option (a), is carried over unchanged. A count with its denominator over
the fixed stored population has no interval and is worded "in the stored units". No difference
between arms is computed and no sentence compares arms. The balance g − l is a signed count
inside one arm. A table whose denominator is zero shows its counts and labels the population
empty; no ratio is formed. For rule 3 of `research-integrity.md` the record gives, for T15 final,
the hypotheses T15 tested on it, the comparisons T16A added (none) and the ones added here (none:
four balances, each inside one arm, no test, no policy named better).

### 4. Inputs and permissions

| | File | Identity known without reading a byte [I, S] | For |
|---|---|---|---|
| Q-P1 | `docs/thesis/results/t16a/d1_final.json` | blob `4b2a439ce76238a87c5ff22654faccb83915f969`, 3,361,230 bytes; sha256 `46815f58c198cd45fced2276ea1a1ab168e8e288e93d38bd5446d382754a067a`, which the committed test `tests/test_t16a_t15.py` already pins | the population, the look ends, the flags, the reconciliation |
| Q-P2 | `docs/thesis/results/t15/final/deployments.jsonl.gz` | blob `27e6915c3123b4f506dc4cb14cd5c28ccec4733e`, 18,981,675 bytes | the changes and their looks; the document digests |
| Q-P3 | `docs/thesis/results/t15/final/unit_arms.jsonl.gz` | blob `96c2f11479a469b8fa099bba578c681c9527d2a2`, 59,034,116 bytes | the second computation's own link from a deployment to its look |

The blobs and sizes are those of the baseline tree; for the two T15 files they are also those of
`7e6b1d1`.

**Fields and steps.** A reader uses the fields of its line at the step named and no other.

| Reader, step | From D1 (Q-P1) | From `deployments` (Q-P2) | From `unit_arms` (Q-P3) |
|---|---|---|---|
| Identity pass, S4 | bytes | bytes | bytes |
| Both programs, every row, every step | `body.rows["unit-arm"][*].arm` | `unit`, `arm` | `unit`, `arm` (second program only) |
| Primary, S5 | `header`, its five entries, copied to the head of its structure file; of a row of Q: `unit`, `start`, `stratum`, `look_ends`; of `recovered_at_look` the length and the type of each element, no truth value | of a row of Q: `receipt.sequence`; of `bodies` the length and the JSON type of each element; of an element that is an object `kind` and `look`; of the last element, a text, its form (64 hexadecimal characters) | nothing |
| Second, S5 | `header`; of a row of Q: `unit`, `start`, `stratum`, `look_ends` | of a row of Q: `receipt.sequence`; `record.document`: its form, and whether it equals that of the deployment before in the same unit-arm | of a row of Q, each element of `looks`: `end`, whether `failed` is null, `sequence` |
| Primary, S6 and its regenerations | as S5, and the values of `recovered_at_look`, `i`, `returns`, `status_at_the_horizon`; of `body.tables["T1.6"]`: `arm` of every cell, and of the cells of the four arms `row`, `column`, `over`, `value`, `denominator` | as S5 | nothing |
| Second, S7 and its regenerations | as the primary at S6 | as its S5 | as its S5 |
| Comparison, S5 and S7 | nothing | nothing | nothing |

The table T1.6 is not touched at S5. After S4 only the second program opens
`unit_arms.jsonl.gz`; neither the primary nor the comparison is given it. With the three
permissions granted there is no fallback to shared fields.

**Control records.** `protocol.json` and the `identity.json` of S4 hold no outcome and are shared:
every program may read them, and they are the one exception to the rule that the second program
opens no file another program wrote. The second program never reads the primary's structure or
outcome files. The comparison receives the two reduced files of its step and nothing else; the
entry that starts it checks the control records for it.

**Not read under any permission:** an event's `operations`, `details`, `category`, `status`,
`refers`, `head`, `entry`, `number`, `boundary`; a record's `values`, `lineage`, `status` or any
digest but `document`; the digest at the end of a body list beyond its form; `texts`, `records`,
`metrics.jsonl`, `protocol.json` of T15, `results.json`, `policies`, `requests`, `held_out`,
`open_loop`; of `unit_arms` the `evidence`, `episodes`, `evaluations`, `tally`, `faults`, and a
look's `status`, `stage` and `decided`; any file of the validation set or of T14; any other T16A
result. No document text is opened. The document digest says whether two written documents are
the same text; it measures neither fitted values nor family membership. The true document is not
read: the flags are T15's, through D1. A path named in a header grants no permission to read it.

**Decoding and use.** The standard decoder returns a whole file or a whole line, so values outside
the lists exist in memory for that moment. Their use is what is forbidden. Each program has its
own reducing function, which copies the fields of its line into a new value; the decoded value is
dropped before any other code runs, and no other code receives it.

**Identity.** S1 pins, for each file, the baseline commit, the path, the Git blob and the size,
and for D1 the sha256 above. The identity pass of S4 is an entry of its own: it opens the three
files as byte streams and decodes nothing. It checks the size and the Git blob of each file
against the protocol and against the object Git names at the pinned commit, checks D1's sha256,
and derives the sha256 of the two T15 files. It writes `identity.json`, which is committed before
S5 and labelled a derived fingerprint. From S5 on each reader verifies the bytes of the inputs it
is authorised to read, and of no other, against that record, and refuses a file that differs.
Nothing is decoded before S4 has passed.

One cross-check is added at S5. The pass that made D1 read `unit_arms.jsonl.gz` and registered it
in D1's header with its sha256 [S: `tests/t16a_inputs.py::Run.read`, `_lines`, `_make`; the path is
composed in `tests/t16a_inputs.py` as the repository-relative path above]. `header.inputs` must
hold exactly one entry whose `path` is `docs/thesis/results/t15/final/unit_arms.jsonl.gz`, and its
sha256 must equal the fingerprint of S4. A missing, repeated or different entry stops the work.
This checks that D1 was made from the same bytes. It supplies no independent recovery label.

A copied provenance may hold fixed repository-relative identifiers. No path that names a machine
or depends on a run is written into a compared file. The seal check of ADR T16A hashed all
fourteen members and four manifests of the set; it is not repeated (QD3).

**Evidence of access, before any stored file is opened.** Two kinds of test in the default suite,
on constructed inputs, for each reader, step and kind of row.

1. *Keys asked.* The reducer is given containers that record each key, index, length and
   iteration asked of them. On every call the set asked must lie inside the list of the matrix
   for that reader and step; over the cases together every listed field must be asked at least
   once. The cases include rows outside Q, missing keys, and every refusal, where a reader may
   stop early.
2. *Markers.* Every field outside the list holds a marker value. No marker may appear in an
   output, a record, a log or an error message. An error names a rule and a position and quotes
   no value.

The lists are read from the protocol by the tests. A further test checks which files each entry
opens. These tests are evidence that the restriction is enforced in the code. They are not a
proof: a marker that did not reach an output does not show that the field was not inspected, and
a recording container sees only what is asked of it.

### 5. Two computations and their comparison

| | Primary (`tests/t16a_q1.py`) | Second (`tests/t16a_q1_audit.py`) |
|---|---|---|
| A change | a deployment with `change` bodies | a deployment whose `record.document` differs from that of the deployment before it |
| Its look | the `look` of its events, as a position of D1's `look_ends` | the look of `unit_arms` that did not fail and has that `sequence`: its position in `looks` and its `end` |
| Flags | D1 | D1 |
| Needs | Q-P1, Q-P2 | Q-P1, Q-P2 (two fields), Q-P3 |

Neither program imports a `t16a` module or the other; both use the standard library only. The
author of the second receives this record and the protocol, and is barred from the primary
program, its tests and its outputs; searches by that author are limited to named paths (ruling 7
of 2027-01-02 on T16A). All three programs are committed before S4, so none is written after a
stored value has been seen.

**The comparison (`tests/t16a_q1_compare.py`).** A third, small program by a third author, who
sees the row formats of the protocol and neither program. It compares the two structural outputs
at S5 and the two results at S7, row by row in canonical order, and writes totals and differences.

*Why the comparison comes before the flags [D].* Each route can pass its own rules while the two
put a change at different looks. Take the 26 three-look histories with a change and a look number
read one too high. The range check of the route refuses 18. Of the other 8, its flag check would
stop 4 and 3 would give the right cell, but only once flags are read; 1 gives a wrong cell: a
first change that is not recovered, a second that is, a third look without change. That unit is
counted in a instead of g, and every identity of the reconciliation still holds for the wrong
cell. S5 as a whole stops all 26 before a flag is read: 18 at the range check and 8 at the
comparison. With looks that can fail, a route that takes the look as the sequence less 2 gives
other positions in 18 of 56 histories; one of them would otherwise pass in a wrong cell, and the
comparison stops all 18. These are symbolic calculations on constructed histories.

### 6. Checks, in the order made

**Identity pass, S4.** Bytes only, as decision 4.

**Structure pass, S5.** No truth value of a flag is used, nor `i`, `returns`,
`status_at_the_horizon` or T1.6, and no cell is assigned: an empty list of changes is structural
evidence here and nothing more. Integers are integers and not booleans wherever a rule names one.

*Primary.*

1. *Population.* For each of the four arms D1 has exactly 740 rows with `stratum` E and no key
   twice; the set of units is the same in the four arms, each unit has one start in all four, and
   there are 30 starts.
2. *Looks of D1.* `look_ends` is a list of integers that increase strictly and end at 640; it
   contains the seven scheduled ends and every element is on the grid. `recovered_at_look` is a
   list of the same length whose elements are booleans.
3. *Deployments.* Every key of Q has deployments with sequences 1 to n, each once. A row whose key
   is not in Q is passed over after its routing keys, whatever its arm. No key of Q is absent.
4. *Bodies.* Deployment 1 has an empty list. Every later one holds zero or more pairs, an object
   of kind `change` and then an object of kind `status`, then exactly one text of 64 hexadecimal
   characters, and nothing else. Another kind, another order, a trailing object or a second text
   stops the work.
5. *Look numbers.* The events of one deployment carry one `look`, from 0 to the length of
   `look_ends` less one; among the deployments with a change it increases with the sequence. The
   range is tested before the number is used as a position. n − 1 is at most the length of
   `look_ends`.

It writes `structure_primary.json`: the routing totals of the files it read (D1 and
`deployments`: rows read, rows selected, rows passed over), and for every key, n and the list of
(sequence, position, end) of its deployments with a change, the end taken from D1 at that
position. The list may be empty.

*Second.*

6. *Population and deployments,* as rules 1 and 3 by its own code. `record.document` is a text of
   64 hexadecimal characters.
7. *Looks of `unit_arms`.* Every key of Q has one row. The ends of `looks` are integers that
   increase strictly and equal D1's `look_ends`. A running sequence starts at 1; a look that did
   not fail carries the running value plus one, a failed look the running value. The last value
   is n.

It writes `structure_audit.json`: the routing totals of the three files it read, and for every
key, n and the list of (sequence, position, end) of each deployment from the second on whose
document differs from the one before, the position and the end being those of the look of
`unit_arms` that did not fail and has that sequence.

*Comparison.*

8. (a) *Keys.* Each file holds a complete list: the same keys in the same order in both, 2,960 of
   them, none twice, 740 distinct units and each of them under the four arms. Two equal lists of
   another length are refused. Membership itself stays the two readers' check against D1 (rules 1
   and 6). (b) *Lists.* For every key the two files give the same n and the same list, element by
   element and in order, empty lists included. So a deployment has a change event exactly when
   its document differs from the one before, and the look number of the events is the position
   that the other file gives for that sequence, with the same end. (c) *Totals of the rows.* The
   comparison derives from each list the number of keys, the sum of the n and the number of
   deployments with a change; the two derivations and the totals each program states must agree.
   (d) *Routing totals.* For the inputs both programs read, D1 and `deployments`, the two state
   the same rows read, selected and passed over. For every file, rows read equal rows selected
   plus rows passed over. The selected rows of D1 are exactly 2,960, one a key; the selected rows
   of `deployments` number the sum of the n and cover the 2,960 keys; the selected rows of
   `unit_arms` are exactly 2,960, one a key.

`structure.json` reports totals over Q as a whole and the number of violations of each rule,
which must be zero. Nothing is reported by arm, by start or by look. The totals of (c) are agreed
three ways. The routing totals are diagnostics attributed to the program that observed them and
backed by its committed record: those of `unit_arms` were observed by the second program alone,
and a row passed over is not presented as seen by three programs. A row added to a file outside Q
changes such a total and leaves every selected row as it was.

The order of S5 is fixed. Each program's structure file is committed with its records before the
comparison reads it. `structure.json` is committed before its regeneration is checked. Each of
the three files is then made twice more and must be equal byte for byte. One read by the
reviewer, of the report and the records and of no stored file, closes S5. Only then is S6
released. A violation stops the work for the owner with the rule and the count. No outcome exists
then.

**Outcome passes, S6 and S7,** each once. Each program first derives its structure again by the
code of its S5 pass and must reproduce its own committed structure file byte for byte. It then
assigns the cells and makes the tables. Each rule is an integrity stop.

9. *Consistent with a start outside the family.* Every flag before the look of the first change is
   false, and every flag of a unit without a change. This checks the observed history. It says
   nothing where the first look already changes the document; that the starts are outside the
   family rests on T15's START arm [R].
10. *A flag changes only at a change.* Every look whose flag differs from the flag before it, the
    first being compared with false, is the look of a deployment with a change. The second
    program states it on its own route: such a look holds another document than the look before.
11. *Rows rebuilt from the flags.* From the ordered flags, starting outside the family: the first
    recovery, the losses, the returns and the status at the horizon. For every row the rebuilt
    first recovery equals `i`, the rebuilt list of returns equals `returns`, and the rebuilt
    status equals `status_at_the_horizon`.
12. *Published counts,* exact, in the order S0, S0-100, S0-1000, S0-10000 [V: the running record,
    "Phase T16A — done 2027-01-02", "What the evidence shows", and the log entry of D1]: first
    recovery at 10 episodes 349, 361, 362, 362; ever recovered 681, 714, 715, 708; units with a
    first loss 191, 17, 0, 0; recovered at the horizon 499, 701, 715, 708; never lost, returned,
    lost and never recovered 490/9/182/59, 697/4/13/26, 715/0/0/25, 708/0/0/32.
13. *Cells.* z + a + l + g + b = 740; a + g = H; a + l + x = E; g − l = x − (E − H); every unit
    with `i` = 10 has its first change at position 0 and is in a or l.
14. *Returns, a new calculation with no published reference.* For each arm and row of T1.6 exactly
    one cell has `column` equal to `units` and the denominator 740; it is the one used, and its
    `over` is recorded as found. The rows `returns: n` of these cells must sum to 740. The units
    with a return are the sum of the rows with n of 1 or more, each once; a positive n that does
    not occur contributes zero. The units lost at the horizon that had returned, counted from the
    rows of D1, must equal that sum less the row `recovered after a return` [S:
    `tests/t16a_t15.py::tables`, `unit_arm`; D: the identity holds in all 510 flag histories of
    one to eight looks].

### 7. Offline cases

In the default suite, offline, on constructed files kept apart from the evidence.

- *Hand-written histories:* each of the five cells; a unit lost, returned and lost again; a failed
  first look (sequence 1); a failed look before the first change; a failed look that had decided
  a change; a look off the schedule and on the grid; a successful look without a change before
  the first change; several steps in one look; a first change at the last look; a unit without a
  change; a row of another stratum under one of the four arm names, which must be passed over.
- *Refusals, primary:* every rule broken once, among them 739 and 741 rows, a unit in three arms
  only, two starts for one unit, an end off the grid, a missing scheduled end, a boolean where an
  integer stands (sequence, look number, end), a negative and an out-of-range look number, a
  repeated and a missing sequence, an absent and a surplus key, a `withdrawal` event, a `status`
  before its `change`, an object after the digest, two digests, a look record left as an object,
  events of two looks in one deployment.
- *Refusals, second:* a failed look that advances the sequence, a successful one that does not,
  ends that differ from D1's, a last sequence other than n, a document digest of another form.
- *Refusals, identity and provenance:* a size, a blob or a sha256 that differs; the entry of
  `unit_arms.jsonl.gz` in D1's header missing, twice, or with another sha256; a machine path in a
  compared file.
- *Refusals, comparison:* a document that differs without a change event and the reverse; the
  same sequence with another position; the same position with another end; another n; an empty
  list against a non-empty one; the same selected key removed from both files, which leaves two
  equal lists of 2,959; a key twice; a unit under three arms; a stated total that differs from
  the derived one; routing totals that do not add up or differ between the programs on a shared
  input; at S7, one row that differs and one table cell that differs.
- *Attribution:* an unrelated row added to `unit_arms` leaves every selected row and both
  structure lists as they were and changes only the routing totals of the second program.
- *Refusals, outcome:* a flag that changes without a change, a recovery before the first change,
  a row whose `i`, `returns` or status differs from the rebuilt one, a count that differs from a
  published one, a T1.6 with no cell or two cells of denominator 740 for a row, return rows that
  do not sum to 740. A table of an empty population is shown with its counts and the label.
- *Generated (rule 1 of `research-integrity.md`):* a seeded generator of valid histories with
  failed looks and looks off the schedule writes the three files from a known cell for each unit;
  both programs must return it and the comparison must pass, and each single corruption from a
  fixed list must be refused at the step the list names.

### 8. Output

Under `docs/thesis/results/t16a_q1/`: `protocol.json`; `identity.json`; `structure_primary.json`,
`structure_audit.json`, `structure.json`; `q1_first_adoption.json` (the primary's result);
`q1_audit.json` (the second program's); `comparison.json`; `logs/`. A result holds a schema
version, the sha256 of the protocol, the three input identities, the commit of the code that made
it and the Python version. No clock, machine path or digest that depends on the run is in a
compared file; those are in the logs.

**Rows.** Each result holds one row for every key in the order of the arms above and then of the
unit: unit, arm, start, n, the sequence, position and end of the first adopted change or null for
all three, the cell, whether the unit is in x, whether the first change is the last look.

| Table | Rows | Columns, each with its denominator |
|---|---|---|
| TQ1 | arm | z, a, l, g, b of 740, summing to 740; a + l of 740; a + g of 740; g − l, a signed count over the 740; x of g + b, with its part in b; first change at the last look, in a and in b |
| TQ2 | arm × end of the look of the first change | units; a + l; g + b. The units of z are left out: the rows of an arm sum to 740 − z |
| TQ3 | arm × start (30) | units of the start; z, a, l, g, b. The starts of an arm sum to its row of TQ1 |
| TQ4 | arm | of the units lost at the horizon (182, 13, 0, 0): with a return, without |
| TQ5 | arm × check of rules 9 to 14 | computed; reference; whether the reference is a published count, with its place in the record, or an identity inside this result; equal |

A cell whose denominator is zero shows its counts, and the population is labelled empty.

Sentences, fixed now: "In the stored units of T15 final, stratum E, arm ⟨arm⟩, ⟨a + l⟩ of 740 had a
family-equivalent structure after their first adopted change and ⟨a + g⟩ at the horizon. ⟨l⟩ of
the first group were not family-equivalent at the horizon. ⟨g⟩ units were not family-equivalent
after their first adopted change and were at the horizon. ⟨z⟩ made no change." A table made later
from this output is marked unplanned.

### 9. Integrity

The rules are those of `.claude/rules/research-integrity.md`.

| Rule | Here |
|---|---|
| 1 | All inputs are inspected data. Nothing is a fresh test. Acceptance on constructed and generated cases, refusals included |
| 2 | No new privileged input. The flags come from T15's evaluator, which reads the true document; named with every result |
| 3 | Decision 3 |
| 4 | Not a claim about a dependency. The exploration of T15's loop is cited with the result, as in the summary of T16A |
| 5 | Family status only. Return is not read |
| 6 | Deterministic programs. The three structure files, the primary's result, the second program's result and the comparison of the results are each made twice more from the original code, inputs and protocol, named by their identities, and must be equal byte for byte; the commit written in a result stays the one of the code that first made it. The second computation; the comparison; the audit of the reported numbers |
| 7, 8 | This record, the protocol with its table shells, and the structure report are committed before the output they govern. No file of T15 or of T16A is edited. Every failure is recorded, and a difference is not retried into agreement |
| 9 | No final-evaluation run. Its order is kept: protocol first, the three programs committed before a stored byte is read, each output committed before anything reads it |

**Records (the lessons of DEBT-T15-RUN-LOGS).** For every pass: a run log (command, commit, input
identities, start, end, exit code), a resource log (wall time, processor time, peak memory) and a
completion record listing its files with sizes and digests, each named in the protocol. Before
the first pass on stored files, the same command on the constructed files must leave every named
record, and a check refuses to start when one is missing. This part makes no long run and no
solve, so the debt itself stays carried.

**Standing tests and the analysis.** The default suite already opens T16A results for its own
pins: the preflight report, D1, D4, D2 and D3, and D8 (`tests/test_t16a_inputs.py`,
`test_t16a_t15.py`, `test_t16a_t14.py`, `test_t16a_rescore.py`) [S]. Those tests run unchanged,
for their existing purposes, and nothing is taken from them for this part. No test is switched
off and no reader of this part is widened to cover them.

### 10. Gate G-16A-Q1

The gate is the part's own: it measures no requirement of the supervisor's text directly, and no
verdict depends on what the counts are.

- **DQ1,** the rows and the tables TQ1 to TQ5 for all 2,960 unit-arms: delivered, or not.
- **IQ1** the identity record, and every reader checked its own inputs against it. **IQ2** the
  access tests pass at the commit of each pass. **IQ3** rules 1 to 14 hold. **IQ4** the
  regenerations of decision 9 are equal byte for byte. **IQ5** the second computation equals the
  primary for every row and every table cell, by the comparison program. **IQ6** the records of
  every pass exist and were opened. **IQ7** the audit of the numbers on the final wording finds
  no mismatch. **IQ8** the standing gates pass once on the final tree, and no blocking finding is
  open.

G-16A-Q1 is met when DQ1 is delivered and IQ1 to IQ8 hold. A stop under decision 6 leaves it not
met, reported first, with the reason.

### 11. Budget, calendar, stops

Machine [R, A]: in T16A the pass of D1 with its two regenerations and its recomputation took 37
seconds, the longest command of the phase 22 seconds, and the largest address space was 1.13 GiB.
This part reads members of the same set as streams, the largest 59 MB compressed. Each pass is
expected under five minutes and under the cap of 4,000,000 KiB [A]; at most two processes. Work:
the planning figure is 2 to 3.5 research days, 2.5 to 4.4 with a quarter in reserve [A]. Waits
for a decision of the owner or for a review have no bound and are outside the figure. Nothing of
this part is timed. The full gates run once, on the final tree.

The work stops for the owner: when an identity differs; at any violation of decision 6; when the
two computations disagree or a regeneration differs (everything is kept, nothing is retried into
agreement); when a delivered module or a stored file would have to change; when a process would
need more than its cap; and at the end.

---

## Scope

| Path | New | Envelope line | Content |
|---|---|---|---|
| `tests/t16a_q1.py` | new | 2 | Its reducer, the identity pass as an entry of its own, the primary's structure and outcome passes, the records |
| `tests/t16a_q1_audit.py` | new | 2 | The second program with its own reducer. Standard library only |
| `tests/t16a_q1_compare.py` | new | 2 | The comparison of the two programs' files. Standard library only |
| `tests/test_t16a_q1.py`, `tests/test_t16a_q1_audit.py`, `tests/test_t16a_q1_compare.py` | new | 2 | The offline cases, the access tests, the pins of the committed files. Default suite, offline |
| `docs/thesis/results/t16a_q1/`: the files of decision 8 | new | 3 | The protocol, committed before any code reads a stored file; the identity record; the structure files; the two results; the comparison; the records |
| `CLAUDE.md`, the row "Active research" of the status table, and nothing else in it | changed | none: an instruction text, decided by the project owner with QD1 | At S0 it names this part as the active one. Its return at acceptance is a later decision of the owner |

Nothing under lines 1 and 4 to 7. No `pomdp/` module, no file of an earlier phase, no stored result
and no T16A file changes, and no T16A module is imported. No new dependency. No other instruction
file is touched. The part's own records need no line, the suite-count pin among them.

## Subtasks, in order

Each ends with the focused gates and a commit. One round of code and one closing read a subtask;
only a blocking finding reopens code, and none may be open when the next subtask starts. The
reviewer's brief asks for a built and run case against each guarantee.

| | Subtask | By | Reads a stored file | Ends with |
|---|---|---|---|---|
| S0 | Branch from `origin/main` after a fetch. This record, the row of the phase table, the roadmap line, the row of `CLAUDE.md` | main session | no | commit; no code |
| S1 | The protocol: Q by rule; the three inputs with commit, path, blob and size, and D1's sha256; the matrix of fields and steps; the scheduled ends, the grid and the order of the arms; rules 1 to 14; the published counts with their places in the record; the row formats, table shells and sentences; the list of offline cases; the resource limits; the records | main session | no | commit |
| S2 | The primary program with its tests | `thesis-implementer`, then one closing read by `thesis-reviewer` | no | commit |
| S3 | (a) The second program with its tests, by an author isolated from S2. (b) The comparison program with its tests, by a third author who sees the row formats only | two further `thesis-implementer` briefs, each with one closing read; the read of (a) also checks the isolation | no | commits |
| S4 | Identity pass | main session | bytes only | `identity.json` committed |
| S5 | Structure pass, in the order of decision 6: each program's file committed; the comparison; the report committed; two regenerations of each file | main session; one read of the report by `thesis-reviewer` | yes, no flag used | the three structure files committed. **Stop for the owner** on a violation; with none, S6 is released |
| S6 | Outcome pass of the primary, once | main session | yes | the result and its records committed before anything reads them |
| S7 | The second program's result, made from the inputs and committed before the comparison; the comparison, committed; two regenerations of each result and of the comparison | main session | yes | `comparison.json` committed. **Stop** on any difference |
| S8 | The summary in the running record; the audit of its numbers on the final wording; the closing read of the branch; the full gates once; the pull request and its CI | main session, `numbers-auditor`, reviewer | no reader of this part runs; the auditor reads the committed files of this part; the suite's standing tests read their own pins | a dated summary, the gate judged as registered, and a **stop for the owner**. Acceptance and merge are two further decisions of the owner. The main session does not merge |

## Limits and debt

- One domain, one stratum, four arms, a census of inspected units with unequal numbers a start.
- The readout is the family status of stored histories. It says nothing of the return of a learner
  that stops, and it cannot choose between a learner on all records and one on later records.
- The first adopted change is a look, not a step. A search can take several steps in one look,
  and in T14 every endpoint loss of arm S came with the second step of one search [R]. A learner
  that stops after its first step is another policy and is not read here.
- The flags are T15's. An error in the shared meaning of "family-equivalent" would be in both
  computations.
- The two routes read the sequence from the same file, and T15's session wrote both the look
  number of an event and the sequence of a look. What is independent is the reading: two programs,
  two links, one comparison. An error of T15's writer common to both fields would not be seen
  here. T15's own verifier requires that link of every event [S: `tests/t15_integrity.py`,
  `check_changes`], and its run on the final set is cited as verified [V].
- Closed loop: the counts belong to T15's data collection and do not transfer to fixed streams.
- Nothing here bears on a learner that scores on later records, or on a learner restricted to
  changes that remove a contradiction, for the units not recovered at their first change.
- Reviewed by AI systems only.
- DEBT-T15-RUN-LOGS and DEBT-T15-NO-RESTRICTION: carried, unchanged.

## Decisions of the project owner

Made on 2027-01-02, with this acceptance.

| | Decision | Decided |
|---|---|---|
| QD1 | Whether this part is opened, and as what | Opened as its own part and record, a post hoc census with its own gate, beside the accepted ADR T16A, which keeps its verdict. With it: the one row of `CLAUDE.md`. Option not taken: an amendment of ADR T16A |
| QD2 | The read permissions | Q-P1, Q-P2 and Q-P3 are granted, under the matrix of decision 4. Option not taken: without Q-P3, with the second program sharing the primary's link |
| QD3 | Identity | The three files read, checked against their Git objects; the sha256 of the two T15 files derived at S4 and recorded. Options not taken: a byte-only step of its own before the protocol; the seal check of the whole set |
| QD4 | Statistics | Counts, exact denominators and a signed balance inside each arm, as option (a) of ADR T16A, 2.6. No interval, no comparison between arms, no new test |
| QD5 | The arm S1 | Not included. Its first change is provisional and can be withdrawn; "stop after it" would need a definition of its own |
| QD6 | Names, branch, authors and stops | The names of Scope; branch `thesis/t16a-q1`; three separate authors for the three programs; one read of the structure report before S6 and no stop there when no rule is violated; a stop after the pull request and its CI |
| QD7 | Whether this part waits for the supervisor's answer on a prospective comparison (SQ1) | No. It does not depend on it |

**Incorporated at acceptance,** from the closing outside review, at the owner's instruction:

1. The totals of S5 are agreed three ways only where three programs can derive them; routing
   totals are attributed to the program that observed them; the comparison checks the complete
   key lists (decision 6, rule 8, and the paragraph after it; decision 7).
2. The control records are shared and are apart from the primary's results; the cross-check
   through D1's header is required, on one exact path; provenance holds repository-relative
   identifiers only (decision 4).
3. One order of commits, comparison, regenerations and release at S5 and at S7; cells are assigned
   in the outcome passes only, each from a structure it first reproduces (decisions 2 and 6, the
   table of subtasks, decision 9).
4. T1.6 is routed and read at S6 and S7 only, its cells are chosen by `column` and denominator,
   the return rows are summed once each, an empty population is labelled, and decision 1 promises
   for each start the five cells only (decisions 1, 3, 4, 6 and 8).

**Open and outside this record:** whether a prospective comparison is made (O11 with SQ1; ADR T16A,
2.12); what would yield to it; the mechanisms of the 25 unrecovered cases; the order of work after
this part. The closing review names one reason to defer this part, which the owner's decision
does not take up: if supervision asks for the prospective comparison before submission and both
do not fit, that comparison and the writing time come first.

## Amendments

## Verification of this record

Nothing was executed on stored data and no result file was opened in preparing this record: no
stored T14 or T15 file, no T16A result file, no text of a document. Each statement marked [S] can
be checked at the baseline in the function or section it names; each [I] with `git ls-tree -l
2942a1c` on the three paths of decision 4; each [V] and [R] figure in the section of
`docs/thesis/THESIS_IMPLEMENTATION.md` that is named with it.

Three points stay [C] until the authorised work: whether the stored rows hold the listed fields in
the listed forms for every key of Q; whether D1's header holds the one entry of decision 4; and
the text of `over` in the cells of T1.6. The figures of effort are assumptions with no measured
basis for this part. The derivations marked [D] were reproduced by the outside review as symbolic
calculations; the programs that made them are not in the repository, and the offline cases of
decision 7 are what the repository will hold of them.
