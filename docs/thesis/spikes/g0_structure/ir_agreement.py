"""T3 cross-check: does `shared.skill_ir` accept exactly the documents the T2 spike checker accepts?

Reads every committed generated reply of the G0 study (T2, T2b, T2c, T2d, T2e), extracts the JSON
document as the spike did, and compares two verdicts: `validate.validate(doc) == []` (the T2
checker) and "`DomainIR.from_canonical` + `ProblemIR.from_canonical` + `ProblemIR.validate`
succeed and the domain round-trips" (the T3 IR).

    python docs/thesis/spikes/g0_structure/ir_agreement.py               # as written
    python docs/thesis/spikes/g0_structure/ir_agreement.py --normalize   # bookkeeping stamped

`--normalize` overwrites the two bookkeeping fields a generator pipeline stamps itself (the
domain's `model_version` and `provenance`, and per-skill `provenance`) before the IR reads the
document; the T2 checker never inspected them. Offline; not part of the default suite.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SPIKES = HERE.parent
REPO = SPIKES.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import score  # noqa: E402  (reply extraction)
import validate  # noqa: E402  (the T2 checker)
from shared.skill_ir import DomainIR, ProblemIR  # noqa: E402


def ir_verdict(doc, normalize: bool):
    doc = copy.deepcopy(doc)
    if normalize:
        doc["domain"]["model_version"] = "generated.r0"
        doc["domain"]["provenance"] = {"source": "generated", "model_version": "generated.r0"}
        for skill in doc["domain"].get("skills") or []:
            if isinstance(skill, dict):
                skill.pop("provenance", None)
    try:
        domain = DomainIR.from_canonical(doc["domain"])
        problem = ProblemIR.from_canonical(doc["problem"])
        problem.validate(domain)
        if DomainIR.from_canonical(domain.canonical()).digest() != domain.digest():
            return False, "round trip changed the digest"
        return True, ""
    except Exception as e:  # a generated document can be malformed in any way
        return False, f"{type(e).__name__}: {e}"


def replies():
    for f in sorted((SPIKES / "g0_structure/results").glob("*/seed*.txt")):
        yield str(f.relative_to(SPIKES)), f.read_text(encoding="utf-8")
    for pattern in ("g0_dspy/results/*.json", "g0_lora/results/*.json"):
        for f in sorted(SPIKES.glob(pattern)):
            if f.name.endswith(".program.json") or "log" in f.name:
                continue
            data = json.loads(f.read_text(encoding="utf-8"))
            for split in ("val", "test"):
                for i, row in enumerate(data.get(split, [])):
                    yield f"{f.relative_to(SPIKES)}:{split}:{i}", row.get("reply") or ""
    for f in sorted(SPIKES.glob("g0_feedback/results/*/seed*.json")):
        for h in json.loads(f.read_text(encoding="utf-8"))["history"]:
            yield f"{f.relative_to(SPIKES)}:round{h['round']}", h["reply"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    total = parsed = checker_valid = ir_valid = agree = 0
    differences = []
    for where, text in replies():
        total += 1
        try:
            doc = score._extract(text)
        except Exception:
            continue
        if not (isinstance(doc, dict) and isinstance(doc.get("domain"), dict)
                and isinstance(doc.get("problem"), dict)):
            continue
        parsed += 1
        checker = validate.validate(doc) == []
        ir, why = ir_verdict(doc, args.normalize)
        checker_valid += checker
        ir_valid += ir
        if checker == ir:
            agree += 1
        else:
            differences.append((where, checker, ir, why))
    print(f"replies {total}; documents with a domain and a problem {parsed}; "
          f"valid for the T2 checker {checker_valid}; valid for the T3 IR {ir_valid}; "
          f"agree {agree}; disagree {len(differences)}")
    for where, checker, ir, why in differences:
        print(f"  {where}: checker={checker} ir={ir} {why}")


if __name__ == "__main__":
    main()
