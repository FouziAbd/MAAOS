---
name: open-pr
description: Open or update a pull request for the current branch the way this repository needs it - branch cut from origin/main, checks stated honestly, a plain description, no attribution, edits through the REST API, never merged.
argument-hint: "[update]"
disable-model-invocation: true
---

# Open a Pull Request

Mode: `$ARGUMENTS` (empty: open one for the current branch; `update`: change the description
of the open one).

## 1. Check the branch

- `git fetch origin`, then `git status -sb`. Never open a pull request from `main`.
- The branch was cut from `origin/main`. If it is behind, say by how many commits and ask
  before merging or rebasing.
- Nothing uncommitted is left out by accident: list what `git status` shows and what the
  pull request will contain (`git log --oneline origin/main..HEAD`, `git diff --stat
  origin/main...HEAD`).
- MAAOS is public. Literature reviews and research notes belong in the private thesis
  repository; no key, token or personal detail is in the diff.

## 2. Check the work

- Behavior-sensitive change: the full `/thesis-gates` on the final tree. A pull request is an
  integration checkpoint; a focused run is not enough here. If the full gates already ran on
  this head commit, or on a tree that differs from it only by documents committed afterwards
  (the end of a phase), quote that table with its commit, run `/thesis-gates --no-suite` on
  the head, and do not run the full gates again.
- Configuration or documentation only: `/thesis-gates --no-suite` at least (the guard tests
  pin `CLAUDE.md`, the rules and the CI workflow). Say which checks were run and which were
  not, and why. A skipped check is stated as skipped.
- A thesis phase: `numbers-auditor` has read the final text of the summary and of this
  description.

## 3. Write the description

Write it to a file in the scratch directory, in plain sentences:

- **What changes**: the files and what each change does.
- **Why**.
- **How it was checked**: the commands and their results; what was not checked.
- **Not changed** or **Limits**, when a reader could assume otherwise.
- For a thesis phase, the gate verdict comes first, as registered: a gate that was missed is
  stated as missed.

No attribution line, no "Generated with" line and no session link, in the commit messages
and in the description.

## 4. Open it

```bash
git push -u origin <branch>
gh pr create --base main --head <branch> --title "<type>(<scope>): <what>" --body-file <file>
```

The title follows the commit style of the repository (`chore(claude): ...`,
`thesis(T9): ...`).

## 5. Update a description

`gh pr edit` fails on this repository with a "Projects (classic)" GraphQL error and changes
nothing. Use the REST API and check the result:

```bash
gh api -X PATCH repos/{owner}/{repo}/pulls/<number> -F body=@<file> --jq .html_url
gh pr view <number> --json body --jq .body | head
```

## 6. Stop

Give the link and what the pull request contains. Do not merge: merging is the owner's. A
merge is not the acceptance of a phase as delivered and says nothing about a gate
(`CLAUDE.md`, "Thesis work", the four approvals).
