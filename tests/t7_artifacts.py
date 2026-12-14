"""CoopGrid-Wedge-PO: the committed T7 artifacts (not a test module).

Python writes the true model (`coopgrid-wedge-po.r1`, `tests/fixture_ir_coopgrid_wedge_po.py`),
its compiled tables, and the tables of the UNTRAINED model (the same IR with every parameter
value removed, so every probability is its Beta(1,1) prior mean). Julia, which is optional,
solves both with NativeSARSOP through the unchanged `julia/solve_tables.jl` (which reads a
tables file, hence `untrained_tables.json`).

    python -B -m tests.t7_artifacts [--julia PATH] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Dict, Optional

from pomdp import compile_tables
from tests.fixture_ir_coopgrid_wedge_po import DOMAIN, PROBLEM, UNTRAINED

REPO = pathlib.Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "domains" / "cooperative_grid_wedge_po" / "artifacts"
PYTHON_ARTIFACTS = ("true_model.json", "tables.json", "untrained_tables.json")
SOLVED = (("tables.json", "pomdp_policy.json"),
          ("untrained_tables.json", "untrained_pomdp_policy.json"))
ALL_ARTIFACTS = PYTHON_ARTIFACTS + tuple(policy for _, policy in SOLVED)


def _dumps(data) -> str:
    return json.dumps(data, indent=1, ensure_ascii=True) + "\n"


def python_artifacts() -> Dict[str, str]:
    """The artifacts Python writes, by file name."""
    return {
        "true_model.json": _dumps({"domain": DOMAIN.canonical(), "problem": PROBLEM.canonical()}),
        "tables.json": compile_tables(DOMAIN, PROBLEM).dumps(),
        "untrained_tables.json": compile_tables(UNTRAINED, PROBLEM).dumps(),
    }


def solve(julia: str, tables: pathlib.Path, policy: pathlib.Path) -> None:
    """NativeSARSOP on one tables file (from the repository root, `julia/` unchanged)."""
    subprocess.run([julia, "--project=julia", "julia/solve_tables.jl", str(tables), str(policy)],
                   cwd=REPO, check=True, capture_output=True, text=True, timeout=1800)


def write(directory: pathlib.Path, julia: Optional[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in python_artifacts().items():
        (directory / name).write_text(text, encoding="utf-8")
    if julia is None:
        return
    for tables, policy in SOLVED:
        solve(julia, directory / tables, directory / policy)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--julia", help="the pinned Julia 1.10.13 binary; omit to skip solving")
    parser.add_argument("--out", default=str(ARTIFACTS))
    args = parser.parse_args(argv)
    write(pathlib.Path(args.out), args.julia)
    return 0


if __name__ == "__main__":
    sys.exit(main())
