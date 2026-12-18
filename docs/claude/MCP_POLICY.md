# MCP Policy for MAAOS Claude Code

## Default: no MCP required

P0-P4 is primarily a local repository + supervisor-specification task. Claude Code already has local file/search/shell capabilities, so adding filesystem or generic MCP servers adds complexity without solving a current problem.

Do **not** add MCP merely because it is available.

## Optional GitHub MCP

Consider GitHub MCP later only when the workflow materially needs remote GitHub data/actions such as:

- reading/managing issues
- inspecting PR review discussions
- creating/updating PRs
- coordinating repository metadata not available in the local checkout

Local `git` is sufficient for ordinary branch/diff/history/code work.

## Rule for adding any MCP server

Before adding one, document:

1. exact capability missing from local Claude Code;
2. data/access permissions requested;
3. whether it is needed for P0-P4;
4. failure mode if unavailable;
5. whether project teammates/supervisor need the same configuration.

MCP must never become a hidden dependency for deterministic P0-P4 tests.

## Recorded servers

One record per server, with the five points of the rule above. Both servers below were added
on 2026-12-18 on the project owner's request and are registered in the owner's local Claude
Code configuration (`~/.claude.json`, scope "local": private to that user, for this project).
Neither is in the repository: there is no `.mcp.json`, and no file of the repository refers
to either server. They were added before this record was written; the record was written the
same day.

Servers that the Claude account or application attaches by itself are not project
configuration and are not recorded here.

### context7 (library documentation)

- Registration: HTTP, `https://mcp.context7.com/mcp`, without an API key. Remove with
  `claude mcp remove context7 -s local`.

1. **Missing capability.** Looking up the current documentation of a library the project
   uses (`dspy-ai`, `pyRDDLGym`, `gymnasium`, `pettingzoo`). When it was added, the project
   settings denied the WebFetch tool; since then WebFetch is allowed for four domains only
   (`dspy.ai`, `arxiv.org`, `doi.org`, `github.com`).
2. **Data and access.** It is a hosted service. Each call sends a library name and the text
   of a question to it. It has no access to the repository or the machine. Queries must not
   contain project-private text, keys or personal details.
3. **Needed for P0-P4.** No. It is not needed for the R0-R6 architecture or for the thesis
   gates either.
4. **Failure mode.** The lookup is skipped and the answer says what was not checked. It runs
   without a key, so it can be refused for rate limits. No test, script or gate calls it.
5. **Teammates and supervisor.** Not needed. It is a per-user convenience.

Not checked: whether it covers the Julia POMDP packages.

### arxiv (paper search and full text)

- Registration: stdio, `uvx arxiv-mcp-server` (the community package `arxiv-mcp-server` from
  PyPI; version 0.8.2 answered on 2026-12-18; the version is not pinned). Remove with
  `claude mcp remove arxiv -s local`.

1. **Missing capability.** Finding an arXiv paper and reading its full text, to check a
   reference and the claim cited from it. This serves the thesis writing, which lives in the
   private thesis repository, not MAAOS.
2. **Data and access.** It sends search terms and paper identifiers to arXiv and stores the
   papers it downloads on the local disk. It is third-party code that `uvx` downloads and
   runs on the machine with the user's rights; its source was not reviewed. It is not given
   repository content.
3. **Needed for P0-P4.** No. It is not needed for the R0-R6 architecture or for the thesis
   gates either.
4. **Failure mode.** Reference checks fall back to the arXiv API and Crossref, as before. It
   starts only when `uvx` is on the path of the shell that launched Claude Code. No test,
   script or gate calls it.
5. **Teammates and supervisor.** Not needed. It is a per-user convenience.

Checked on 2026-12-18: the server starts and lists 19 tools, and one search returned the
right paper (arXiv 2310.03714). Not checked: downloading and reading a full paper; where it
stores downloaded papers; whether older papers need the package's `[pdf]` extra.
