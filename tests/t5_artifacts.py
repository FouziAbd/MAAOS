"""CoopGrid-Jam-PO true model r2 and the committed T5 artifacts (not a test module).

r2 is the ADR T1 decision 7 true model (r1, `tests/fixture_ir_coopgrid_jam_po.py`) with one
correction the T5 frequency check found against the backend (ADR T1 Amendment 2): the two
corridor refusals of `Goto` hold only when the walking agent is NOT in the goal room — from the
goal room it walks back through the open door and never passes the other handle.

    python -B -m tests.t5_artifacts [--julia PATH]   # rewrite the artifacts (Julia: the policies)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Dict, Optional

from pomdp import compile_tables, fully_observable
from shared.skill_ir import (
    DomainIR,
    LiftedLiteral,
    OutcomeCase,
    Predicate,
    ProblemIR,
    SkillIR,
)
from shared.versioning import ModelVersion, Provenance
from tests.fixture_ir_coopgrid_jam_po import DOMAIN as R1
from tests.fixture_ir_coopgrid_jam_po import PROBLEM

REPO = pathlib.Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "domains" / "cooperative_grid_po" / "artifacts"
R2_VERSION = ModelVersion(revision=2, label="coopgrid-jam-po")
R2_PROVENANCE = Provenance(
    source="docs/decisions/T1_PROBABILISTIC_SKILL_IR.md (true model, Amendment 2)",
    model_version=R2_VERSION,
)
NOT_IN_GOAL = LiftedLiteral(Predicate("at", ("agent", "goal")), positive=False)


def _replace(record, **changes):
    fields = {f: getattr(record, f) for f in type(record).__dataclass_fields__}
    fields.update(changes)
    return type(record)(**fields)


def true_model_r2() -> DomainIR:
    skills = []
    for skill in R1.skills:
        changes: Dict[str, object] = {"provenance": R2_PROVENANCE}
        if str(skill.name) == "Goto":
            refused_a, refused_b, otherwise = skill.outcome_cases
            changes["outcome_cases"] = (
                OutcomeCase(refused_a.when + (NOT_IN_GOAL,), refused_a.distribution),
                OutcomeCase(refused_b.when + (NOT_IN_GOAL,), refused_b.distribution),
                otherwise,
            )
        skills.append(_replace(skill, **changes))
    return _replace(R1, model_version=R2_VERSION, provenance=R2_PROVENANCE,
                    skills=tuple(skills))


def problem() -> ProblemIR:
    return PROBLEM


def _dumps(data) -> str:
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


def python_artifacts() -> Dict[str, str]:
    """The artifacts Python writes, by file name."""
    domain = true_model_r2()
    tables = compile_tables(domain, PROBLEM)
    return {
        "true_model.json": _dumps({"domain": domain.canonical(), "problem": PROBLEM.canonical()}),
        "tables.json": tables.dumps(),
        "mdp_tables.json": fully_observable(tables).dumps(),
    }


def write(directory: pathlib.Path, julia: Optional[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in python_artifacts().items():
        (directory / name).write_text(text, encoding="utf-8")
    if julia is None:
        return
    for tables, policy in (("tables.json", "pomdp_policy.json"),
                           ("mdp_tables.json", "mdp_policy.json")):
        subprocess.run([julia, "--project=julia", "julia/solve_tables.jl",
                        str(directory / tables), str(directory / policy)],
                       cwd=REPO, check=True, capture_output=True, text=True, timeout=1800)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--julia", help="the pinned Julia 1.10.13 binary; omit to skip solving")
    parser.add_argument("--out", default=str(ARTIFACTS))
    args = parser.parse_args(argv)
    write(pathlib.Path(args.out), args.julia)
    return 0


if __name__ == "__main__":
    sys.exit(main())
