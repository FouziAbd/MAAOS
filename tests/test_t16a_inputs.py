"""`tests/t16a_inputs.py`: the protocol of T16A loads and every alteration of it is refused; a pass
leaves its records, and nothing starts without them.

Nothing here opens a file under `docs/thesis/results/t14` or `docs/thesis/results/t15`: the
identities are compared with the tree of git, which holds them by name. The passes are made in a
temporary repository, which holds the code under test, a constructed script and constructed inputs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple
from unittest import mock

from pomdp.patch import OPERATIONS
from tests import t16a_inputs as I
from tests.t13_runs import door_injections
from tests.t15_integrity import MANIFESTS, _sealed, manifest_name, seal

ROOT = Path(__file__).resolve().parents[1]
#: The protocol is never edited after its commit: a correction is a new file beside it.
SHA256 = "912051eba2b76c8b022ccc9a6e71f5145a84052585acf89cd111c7a49d49b3b2"
#: The committed report of the structural preflight (card S6).
REPORT = "b37244f112bf08e5c3af5ed82558e1f29282f43e055594ca4301225312567bde"


def objects(value: Any, where: Tuple[Any, ...] = ()) -> Iterator[Tuple[Any, ...]]:
    """The place of every object in the value."""
    if isinstance(value, dict):
        yield where
        for k, v in value.items():
            yield from objects(v, (*where, k))
    elif isinstance(value, list):
        for n, v in enumerate(value):
            yield from objects(v, (*where, n))


def at(value: Any, where: Tuple[Any, ...]) -> Any:
    for k in where:
        value = value[k]
    return value


class ProtocolTest(unittest.TestCase):
    protocol: Dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = I.load()

    def refused(self, alter: Callable[[Dict[str, Any]], Any], reason: str) -> None:
        protocol = copy.deepcopy(self.protocol)
        alter(protocol)
        self.assertNotEqual(protocol, self.protocol)
        with self.assertRaisesRegex(I.Refused, reason):
            I.validated(protocol)

    def field(self, p: Dict[str, Any], deliverable: str, name: str) -> Dict[str, Any]:
        return next(f for f in p["deliverables"][deliverable]["fields"] if f["field"] == name)


class TheCommittedFile(ProtocolTest):
    def test_it_loads_and_validates(self) -> None:
        self.assertEqual(self.protocol["format"], I.FORMAT)
        self.assertEqual([self.protocol["populations"][d]["expected"] for d in ("D1", "D2", "D4")],
                         [3700, 600, 2])
        self.assertEqual(self.protocol["release_D8"]["status"], "conditional; not released")

    def test_its_sha256_is_pinned(self) -> None:
        self.assertEqual(hashlib.sha256(I.PROTOCOL.read_bytes()).hexdigest(), SHA256)

    def test_the_blobs_and_sizes_are_those_of_the_committed_tree(self) -> None:
        out = subprocess.run(
            ["git", "ls-tree", "-r", "-l", "HEAD", I.RESULTS + "t14", I.RESULTS + "t15"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout
        tree = {path: meta.split()[2:] for meta, path in
                (line.split("\t") for line in out.splitlines())}
        for x in self.protocol["inputs"]:
            with self.subTest(x["key"]):
                self.assertEqual([x["blob"], str(x["size"])], tree[x["path"]])

    def test_the_gated_injections_are_the_new_ones_of_the_harness(self) -> None:
        new = [i.start.id for i in door_injections("wedge") if i.start.role == "new"]
        self.assertEqual(self.protocol["populations"]["D2"]["injections"], new)

    def test_the_sealed_members_are_those_of_the_manifests(self) -> None:
        self.assertEqual({k: tuple(n.removesuffix(".gz") for n in v) for k, v in I.MEMBERS.items()},
                         {k: tuple(n.removesuffix(".gz") for n in v) for k, v in MANIFESTS.items()})

    def test_every_field_has_the_key_of_its_row(self) -> None:
        for d, x in self.protocol["deliverables"].items():
            with self.subTest(d):
                self.assertEqual({r["per"] for r in x["rows"]}, {f["per"] for f in x["fields"]})

    def test_no_path_of_a_machine_and_no_address(self) -> None:
        text = I.PROTOCOL.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"/home/|/Users/|[A-Za-z]:\\|\w@\w", text))


class Refusals(ProtocolTest):
    def test_an_unknown_key_at_any_level(self) -> None:
        places = list(objects(self.protocol))
        self.assertGreater(len(places), 400)
        protocol = copy.deepcopy(self.protocol)
        for where in places:
            at(protocol, where)["another key"] = "x"
            with self.subTest(where), self.assertRaises(I.Refused):
                I.validated(protocol)
            del at(protocol, where)["another key"]
        I.validated(protocol)

    def test_a_missing_part(self) -> None:
        for part in self.protocol:
            with self.subTest(part):
                self.refused(lambda p: p.pop(part), "missing")

    def test_a_missing_key_at_any_level(self) -> None:
        protocol = copy.deepcopy(self.protocol)
        for where in objects(self.protocol):
            for key in at(self.protocol, where):
                found = at(protocol, where)
                value = found.pop(key)
                with self.subTest((*where, key)), self.assertRaises(I.Refused):
                    I.validated(protocol)
                found[key] = value
        self.assertEqual(I.validated(protocol), self.protocol)

    def test_a_count_that_does_not_follow_from_its_rule(self) -> None:
        for d in ("D1", "D2", "D4"):
            with self.subTest(d):
                self.refused(lambda p: p["populations"][d].update(
                    expected=p["populations"][d]["expected"] - 1), "its rule gives")
        for d in ("D3", "D8"):
            with self.subTest(d):
                self.refused(lambda p: p["populations"][d].update(parent_expected=199),
                             "parent keys, the rule gives")
        self.refused(lambda p: p["populations"]["D2"]["streams"].pop(), "the factor is 20")
        self.refused(lambda p: p["populations"]["D4"]["units"].pop(), "the factor is 2")

    def test_an_input_without_an_identity(self) -> None:
        self.refused(lambda p: p["inputs"][0].pop("blob"), "missing")
        self.refused(lambda p: p["inputs"][0].update(blob="02aa"), "no identity")
        self.refused(lambda p: p["inputs"][0].update(published_sha256=None), "published sha256")

    def test_a_deliverable_without_its_required_fields(self) -> None:
        for d, names in I.REQUIRED.items():
            for name in names:
                with self.subTest((d, name)):
                    self.refused(lambda p: p["deliverables"][d]["fields"].remove(
                        self.field(p, d, name)), "without its required fields")

    def test_an_output_outside_the_scope(self) -> None:
        for path in (I.FOLDER + "d9.json", "docs/thesis/results/d1_final.json"):
            with self.subTest(path):
                self.refused(lambda p: p["outputs"]["results"][1].update(path=path),
                             "outside the Scope")
        self.refused(lambda p: p["outputs"].update(logs="docs/thesis/logs/"), "outside the Scope")

    def test_an_input_that_is_not_authorised(self) -> None:
        for path in ("t14/final_door.json", "t15/final/times_raw.json", "t13/final.json"):
            with self.subTest(path):
                self.refused(lambda p: p["inputs"][0].update(path=I.RESULTS + path),
                             "not an authorised input")

    def test_an_authorised_input_that_is_not_listed(self) -> None:
        for n in range(len(self.protocol["inputs"])):
            with self.subTest(n):
                self.refused(lambda p: p["inputs"].pop(n), "an authorised input is missing|files and")

    def test_a_member_replaced_by_a_path_with_another_suffix(self) -> None:
        for key in ("final/held_out.jsonl.gz", "validation/results.json"):
            name = key[:-3] if key.endswith(".gz") else key + ".gz"

            def alter(p: Dict[str, Any]) -> None:
                x = next(x for x in p["inputs"] if x["key"] == key)
                x.update(key=name, path=f"{I.RESULTS}t15/{name}")
            with self.subTest(key):
                self.refused(alter, "not an authorised input")

    def test_an_output_given_as_an_input(self) -> None:
        self.refused(lambda p: p["inputs"][0].update(path=I.FOLDER + "d1_final.json"),
                     "an output as an input")

    def test_an_input_given_as_an_output(self) -> None:
        self.refused(lambda p: p["outputs"]["results"][0].update(path=p["inputs"][0]["path"]),
                     "an input as an output")

    def test_the_output_of_a_deliverable(self) -> None:
        for path, reason in ((self.protocol["inputs"][0]["path"], "an input as its output"),
                             (I.FOLDER + "d1_other.json", "outside the Scope"),
                             (I.FOLDER + "d2_t14.json", "is not its output")):
            with self.subTest(path):
                self.refused(lambda p: p["deliverables"]["D1"].update(output=path), reason)
        self.refused(lambda p: p["outputs"]["results"][1].update(holds="D2"), "does not hold D2")

    def test_another_status_of_D8(self) -> None:
        self.refused(lambda p: p["release_D8"].update(status="released"), "D8 is conditional")

    def test_passes_against_their_dependencies(self) -> None:
        def one(p: Dict[str, Any], key: str) -> Dict[str, Any]:
            return next(x for x in p["passes"] if x["key"] == key)
        for alter in (lambda p: one(p, "d1").update(needs=["identity"]),
                      lambda p: one(p, "d2").update(needs=["preflight"]),
                      lambda p: one(p, "d8")["needs"].remove("d8_readiness"),
                      lambda p: one(p, "d3")["reads_outputs"].pop(),
                      lambda p: one(p, "d8_readiness")["needs"].pop()):
            self.refused(alter, "not its registered dependencies")

    def test_unknown_without_a_reason(self) -> None:
        for d, x in self.protocol["deliverables"].items():
            for f in x["fields"]:
                if f["class"] == "U":
                    with self.subTest((d, f["field"])):
                        self.refused(lambda p: self.field(p, d, f["field"]).update(reason=None),
                                     "class U has a reason")
        self.refused(lambda p: self.field(p, "D1", "i").update({"class": "U"}),
                     "class U has a reason")
        self.refused(lambda p: self.field(p, "D1", "routes_open_at_a_look")["reason"].update(
            gap="no time"), "closed list")

    def test_operation_kinds_that_differ_from_the_source(self) -> None:
        kinds: List[str] = [c.NAME for c in OPERATIONS]
        for other in (kinds[:-1], [*kinds, "tying"], [kinds[1], kinds[0], *kinds[2:]]):
            with self.subTest(other[:2]):
                self.refused(lambda p: p["operation_kinds"].update(closed_list=other),
                             "the operation kinds are not those")

    def test_a_stored_field_that_no_permission_opens(self) -> None:
        self.refused(lambda p: p["stored_fields"][0].update(file="final/held_out.jsonl.gz"),
                     "does not open it")
        self.refused(lambda p: p["stored_fields"][0].update(permission="P5b"), "is not for D1")

    def test_passes_out_of_order_or_without_their_records(self) -> None:
        self.refused(lambda p: p["passes"].append(p["passes"].pop(1)), "not before it")
        self.refused(lambda p: p["passes"][1]["records"].pop("completion"), "its records")
        self.refused(lambda p: p["passes"][2]["records"].update(run="preflight.run.json"),
                     "the names of the records")
        self.refused(lambda p: p["passes"].remove(next(
            x for x in p["passes"] if x["key"] == "d8_audit")), "one audit")
        self.refused(lambda p: p["passes"][5]["permissions"].append("P5b"), "not released")

    def test_text_that_is_not_strict_json(self) -> None:
        for text in ("", "[]", '{"format": 1, "format": 2}', '{"format": NaN}'):
            with self.subTest(text), self.assertRaises(I.Refused):
                I.parsed(text)
        self.assertEqual(I.parsed(json.dumps(self.protocol)), self.protocol)


# ── the run of a pass ───────────────────────────────────────────────────────────────────────
#: The script of every pass of the temporary repository. What an input says is what the pass does.
SCRIPT = """
import functools, gzip, os, signal, time
from pathlib import Path
from tests import t15_integrity as T15
from tests import t16a_inputs as I

STEER = I.RESULTS + "t14/protocol.json"
SAYS = os.environ.get("T16A_CONSTRUCTED", "nothing")
record = I._record


def count():
    "How many processes of the script are alive when this one starts: it and those it came from."
    pid, found = os.getpid(), 0
    while pid > 1:
        found += b"tests.t16a_t15" in Path(f"/proc/{pid}/cmdline").read_bytes().split(bytes(1))
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    with open(os.environ["T16A_COUNT"], "a") as file:
        file.write(f"{found} ")


def die():
    os.kill(os.getpid(), signal.SIGKILL)


def steered(run):
    says = run.read(STEER).read_text()
    if "raise" in says:
        raise I.Failed(f"no row in {run.root}/x", [{"key": [1, "S"], "reason": "G1"}])
    if "kill at the end" in says:
        I._record = lambda *a, **k: die() if a[3] == "completion" else record(*a, **k)
    elif "kill" in says:
        die()
    if "exhaust" in says:
        try:
            bytearray(5 * 10 ** 9)
        except MemoryError as error:
            raise I.Refused("another reason") from error
    final = I.ROOT / I.RESULTS / "t15/final"
    if "open" in says:
        {"open": open, "open gzip": gzip.open, "open os": lambda f: os.open(f, os.O_RDONLY)}[says](
            final / "texts.jsonl.gz")
    if "unlisted" in says:
        (final / "results.json").read_bytes()
    return str(time.time_ns()) if "time" in says else str(run.root) if "path" in says else "n/a"


def identity(run):
    for name in I.T15_SETS:
        T15.check_seals(run.root / I.RESULTS / "t15" / name, tuple(T15.MANIFESTS))
    return {"what was checked": "inputs", "the keys checked": sorted(run.files),
            "every failure with its key and kind": []}


def preflight(run):
    return {"populations": [steered(run)], "fields": [], "unexpected_rows": []}


def d1(run):
    run.read(I.HOLDS["preflight"])
    return {"rows": {}, "tables": {}, "coverage": {}, "checks": []}


def construct(key, folder):
    if SAYS == "spoil":
        I._record = lambda *a, **k: None if a[3] == "resources" else record(*a, **k)
    for i in I.load()["inputs"]:
        (folder / i["path"]).parent.mkdir(parents=True, exist_ok=True)
        (folder / i["path"]).write_text("constructed")
    for name in I.T15_SETS:
        for kind in T15.MANIFESTS:
            into = folder / I.RESULTS / "t15" / name
            (into / T15.manifest_name(kind)).write_bytes(T15._sealed(into, kind))
    if key == "d1":
        (folder / I.HOLDS["preflight"]).parent.mkdir(parents=True, exist_ok=True)
        (folder / I.HOLDS["preflight"]).write_text('{"constructed": 1}')
    if SAYS == "link":
        (folder / STEER).unlink()
        os.symlink(I.ROOT / STEER, folder / STEER)
    if SAYS == "copy":
        os.link(I.ROOT / STEER, folder / "hard")
        os.replace(folder / "hard", folder / STEER)


if __name__ == "__main__":
    if "T16A_COUNT" in os.environ:
        count()
    I.main({k: I.Work(c, functools.partial(construct, k), "one minute") for k, c in
            (("identity", identity), ("preflight", preflight), ("d1", d1))}, __file__)
"""
SCHEMA, STEER = I.HOLDS["preflight"], I.RESULTS + "t14/protocol.json"


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", *arguments], cwd=root,
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(root: Path) -> None:
    git(root, "add", "--all")
    git(root, "commit", "--quiet", "--allow-empty", "-m", "a step")


def steer(root: Path, says: str) -> None:
    """Give the registered input that the preflight reads another text, and commit."""
    (root / STEER).write_text(says)
    protocol = json.loads((root / SCHEMA).with_name("protocol.json").read_text())
    for i in protocol["inputs"]:
        _, i["blob"], i["size"] = I.hashes(root / i["path"])
    for x in protocol["passes"]:
        if x["kind"] != "audit":
            x["script"] = "tests/t16a_t15.py"
    (root / SCHEMA).with_name("protocol.json").write_text(json.dumps(protocol))
    commit(root)


def begin(root: Path, key: str, scratch: Path, *options: str, cap: int = 4000000, says: str = "",
          script: str = "t16a_t15") -> Tuple[int, str]:
    """The command of a pass: its exit code and the last line it said."""
    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (cap * 1024, cap * 1024))
    done = subprocess.run(
        [sys.executable, "-B", "-m", f"tests.{script}", key, "--scratch", str(scratch), *options],
        cwd=root, capture_output=True, text=True, preexec_fn=limit,
        env={**os.environ, "T16A_CONSTRUCTED": says, "OPENBLAS_NUM_THREADS": "1"})
    return done.returncode, (done.stderr.strip().splitlines() or [""])[-1]


class PassTest(unittest.TestCase):
    """A repository in which the identity pass and the preflight are made and committed."""
    top: Path
    first: Path
    base: Path

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory(dir="/var/tmp")     # /tmp is refused as scratch
        cls.addClassCleanup(folder.cleanup)
        cls.top = Path(folder.name).resolve()
        cls.first, cls.base = cls.top / "first", cls.top / "base"
        code = subprocess.run(
            [sys.executable, "-B", "-c", "import sys, tests.t16a_inputs\n"
             "for m in list(sys.modules.values()): print(getattr(m, '__file__', None) or '')"],
            cwd=ROOT, check=True, capture_output=True, text=True).stdout.split("\n")
        code = [f for f in code if Path(f).is_relative_to(ROOT) and "site-packages" not in f]
        for file in (*code, str(I.PROTOCOL)):
            to = cls.first / Path(file).relative_to(ROOT)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, to)
        (cls.first / "tests/t16a_t15.py").write_text(SCRIPT)
        for i in I.load()["inputs"]:
            (cls.first / i["path"]).parent.mkdir(parents=True, exist_ok=True)
            (cls.first / i["path"]).write_text("registered " + i["key"])
        for name in I.T15_SETS:
            for kind in MANIFESTS:
                into = cls.first / I.RESULTS / "t15" / name
                (into / manifest_name(kind)).write_bytes(_sealed(into, kind))
        git(cls.top, "init", "--quiet", str(cls.first))
        steer(cls.first, "registered")
        cls.made(cls.first, "identity")
        shutil.copytree(cls.first, cls.base)
        cls.made(cls.base, "preflight")

    @classmethod
    def made(cls, root: Path, key: str) -> None:
        code, said = begin(root, key, cls.scratch())
        if code:
            raise AssertionError(f"{key}: {said}")
        commit(root)

    @classmethod
    def scratch(cls) -> Path:
        return Path(tempfile.mkdtemp(dir=cls.top, prefix="scratch"))

    def copy(self, of: Path, says: str = "") -> Path:
        root = self.scratch() / "repository"
        shutil.copytree(of, root)
        if says:
            steer(root, says)
        return root

    def refuses(self, root: Path, key: str, reason: str, *options: str, **more: Any) -> None:
        """The pass does not start, and nothing in the repository changes."""
        before = git(root, "status", "--porcelain", "--untracked-files=all", "--ignored")
        code, said = begin(root, key, more.pop("scratch", None) or self.scratch(), *options, **more)
        self.assertEqual(code, 1)
        self.assertRegex(said, reason)
        self.assertEqual(
            git(root, "status", "--porcelain", "--untracked-files=all", "--ignored"), before)

    def log(self, root: Path, name: str) -> Dict[str, Any]:
        return I.opened(root / I.LOGS / name)

    def logs(self, root: Path) -> List[str]:
        return sorted(f.name for f in (root / I.LOGS).iterdir()
                      if not f.name.startswith("identity."))


class APass(PassTest):
    def test_it_leaves_its_result_and_every_named_record(self) -> None:
        protocol = I.load()
        self.assertEqual(self.logs(self.base), [
            "preflight.completion.json", "preflight.resources.json", "preflight.run.json"])
        for key in ("identity", "preflight"):
            I.finished(protocol, key, self.base)
        run = self.log(self.base, "preflight.run.json")
        head = git(self.base, "rev-parse", "HEAD~1")
        self.assertEqual([run["commit"], run["attempt"], run[I.CLEAN], run[I.CODE], run[I.REASON]],
                         [head, 1, True, 0, None])
        self.assertEqual(run[I.COMMAND], "python -B -m tests.t16a_t15 preflight --scratch SCRATCH")
        self.assertEqual(len(run[I.SHOWN]), 3)
        used = self.log(self.base, "preflight.resources.json")
        self.assertGreater(used["peak memory"]["address_space_kib"], 0)
        self.assertGreater(used["free storage and the margin after two scratch copies"]
                           ["margin_bytes"], 0)
        text = (self.base / SCHEMA).read_bytes()
        result = json.loads(text)
        self.assertEqual(text, I.canonical(result))
        self.assertEqual(result["header"], {
            "schema_version": "maaos-t16a-schema/1", "commit": head,
            "protocol_sha256": I.hashes((self.base / SCHEMA).with_name("protocol.json"))[0],
            "inputs": [{"path": STEER, "sha256": I.hashes(self.base / STEER)[0]}],
            "tools": {"python": sys.version.split()[0]}})

    def test_the_chain_to_the_next_pass(self) -> None:
        root = self.copy(self.base)
        self.refuses(root, "d1", "preflight_regeneration_1.completion.json: missing")
        # The code changes after the pass: a regeneration runs the revision that the result names.
        script = root / "tests/t16a_t15.py"
        script.write_text(SCRIPT.replace("[steered(run)]", "[steered(run), 'more']"))
        commit(root)
        for key in ("preflight_regeneration_1", "preflight_regeneration_2"):
            self.made(root, key)
            compared = self.log(root, f"{key}.comparison.json")
            self.assertTrue(compared["equal or not"])
            self.assertEqual(compared["its sha256 and size"],
                             compared["the sha256 and size of the regenerated file"])
        self.refuses(root, "d1", "preflight_audit.completion.json: missing")
        self.audit(root)
        self.refuses(root, "d1", "the tree is not clean")
        commit(root)
        self.made(root, "d1")
        header = I.opened(root / I.HOLDS["D1"])["header"]
        self.assertEqual([x["path"] for x in header["inputs"]], [SCHEMA])
        self.assertEqual([x["path"] for x in self.log(root, "d1.run.json")[I.INPUTS]],
                         [I.RESULTS + "t15/final/" + n for n in (
                             "protocol.json", "unit_arms.jsonl.gz", "metrics.jsonl",
                             "results.json")] + [SCHEMA])
        self.assertEqual(len(self.logs(root)), 3 + 2 * 4 + 4 + 3)

    def audit(self, root: Path) -> None:
        """The records of an audit, which its own script writes."""
        protocol, key = I.load(), "preflight_audit"
        records = next(x for x in protocol["passes"] if x["key"] == key)["records"]
        for kind in ("run", "resources", "output"):
            value = {**dict.fromkeys(protocol["records"][kind]), "pass": key, "attempt": 1,
                     I.CODE: 0, "commit": "0" * 40, I.CLEAN: True}
            (root / I.LOGS / records[kind]).write_text(json.dumps(
                {k: value[k] for k in protocol["records"][kind]}))
        paths = sorted(I.LOGS + records[k] for k in ("run", "resources", "output"))
        (root / I.LOGS / records["completion"]).write_text(json.dumps({
            "pass": key, "attempt": 1, I.FILES: [
                {"path": f, "size": (root / f).stat().st_size, "sha256": I.hashes(root / f)[0]}
                for f in paths]}))

    def test_at_most_two_python_processes(self) -> None:
        for key, most in (("preflight", 1), ("preflight_regeneration_1", 2)):
            with self.subTest(key):
                root = self.copy(self.first if most == 1 else self.base)
                counts = self.scratch() / "counts"
                with mock.patch.dict(os.environ, {"T16A_COUNT": str(counts)}):
                    self.assertEqual(begin(root, key, self.scratch())[0], 0)
                self.assertEqual(max(map(int, counts.read_text().split())), most)
                self.assertEqual(self.log(root, f"{key}.resources.json")["processes"],
                                 {"most Python processes alive": most})

    def test_a_record_of_a_constructed_run_or_of_a_tree_that_was_not_clean(self) -> None:
        protocol = I.load()
        for change in ({"commit": "constructed"}, {I.CLEAN: False}, {I.CLEAN: None}):
            root = self.copy(self.base)
            run, done = (root / I.LOGS / f"preflight.{k}.json" for k in ("run", "completion"))
            run.write_bytes(I.canonical({**I.opened(run), **change}))
            files = [{"path": x["path"], "size": I.hashes(root / x["path"])[2],
                      "sha256": I.hashes(root / x["path"])[0]} for x in I.opened(done)[I.FILES]]
            done.write_bytes(I.canonical({**I.opened(done), I.FILES: files}))
            commit(root)
            with self.subTest(change), mock.patch.object(I, "ROOT", root):
                with self.assertRaisesRegex(I.Refused, "a constructed run"):
                    I.finished(protocol, "preflight", root)
                with self.assertRaisesRegex(I.Refused, "a constructed run"):
                    I.gate(protocol, "preflight_audit")

    def test_each_record_deleted_emptied_or_corrupted(self) -> None:
        protocol = I.load()
        names = [n for k in ("identity", "preflight") for n in
                 next(x for x in protocol["passes"] if x["key"] == k)["records"].values()]
        root = self.copy(self.base)
        with mock.patch.object(I, "ROOT", root):
            I.gate(protocol, "preflight_audit")
            for path in (*(I.LOGS + n for n in names), SCHEMA):
                kept = (root / path).read_bytes()
                for other in (None, b"", b"{}", b"{", kept.replace(b"1", b"2", 1)):
                    with self.subTest((path, other)):
                        (root / path).unlink()
                        if other is not None:
                            (root / path).write_bytes(other)
                        with self.assertRaises(I.Refused):
                            I.gate(protocol, "preflight_audit")
                        (root / path).write_bytes(kept)
            I.gate(protocol, "preflight_audit")
            git(root, "rm", "--quiet", "--cached", SCHEMA)

            git(root, "commit", "--quiet", "-m", "without the result")
            with self.assertRaisesRegex(I.Refused, "schema.json: not committed"):
                I.gate(protocol, "preflight_audit")


class APassThatDoesNotStart(PassTest):
    def test_what_must_hold_before_it(self) -> None:
        root = self.first
        self.refuses(root, "preflight", "ulimit -v 4000000", cap=3900000)
        self.refuses(root, "preflight", "outside the repository", scratch=root / "docs")
        self.refuses(root, "preflight", "outside /tmp", scratch=Path("/tmp"))
        self.refuses(root, "preflight", "outside the repository", "--constructed", scratch=root)
        self.refuses(root, "d8", "not a pass of this script")
        self.refuses(root, "preflight_audit", "not a pass of this script")
        self.refuses(root, "d9", "not a registered pass")
        self.refuses(root, "identity", "it is finished")
        self.refuses(self.base, "preflight", "it is finished")

    def test_no_cap_and_a_pass_of_D8_that_is_not_released(self) -> None:
        work = I.Work(lambda run: {}, lambda folder: None, "none")
        unlimited = (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
        for key, script, reason in (("identity", "t16a_inputs", "ulimit -v 4000000"),
                                    ("d8_readiness", "t16a_rescore", "not released")):
            with self.subTest(key), mock.patch("resource.getrlimit", return_value=unlimited), \
                    mock.patch.object(sys, "argv", ["x", key, "--scratch", "/var/tmp"]), \
                    mock.patch.object(I, "_git", return_value="no amendment"), \
                    self.assertRaisesRegex(I.Refused, reason):
                I.main({key: work}, str(ROOT / f"tests/{script}.py"))

    def test_what_the_committed_ADR_releases(self) -> None:
        """The text of amendment M2 alone opens the passes of D8: of the readiness check by its
        first part, of the scores by both. With it they go on to the next refusal."""
        p = I.load()
        adr = I._git("show", f"HEAD:{p['adr']['path']}")
        row = next(x for x in adr.splitlines() if x.startswith("| D8 (term C"))
        check, scores = ("d8_readiness",), ("d8", "d8_regeneration_1", "d8_regeneration_2")
        work = I.Work(lambda run: {}, lambda folder: None, "none")
        for what, text, released in (
                ("as committed", adr, (*check, *scores)),
                ("without the row", adr.replace(row, ""), ()),
                ("the other option taken", adr.replace(row, "| D8 | Deferral | " + row), ()),
                ("not yet", adr.replace("| Released for", "| Not yet Released for"), ()),
                ("two rows", adr.replace(row, row + "\n" + row), ()),
                ("a later row", adr + "\n### M3. Later\n\n| D8 | Deferral | none |\n", ()),
                ("a later one of another depth", adr + "\n## M10. Later\n\nA6 is deferred\n", ()),
                ("a later one before it", adr.replace(
                    "### M2. ", "### M3. Later\n\n| D8 | Deferral | none |\n\n### M2. "), ()),
                ("a later one on D3", adr + "\n### M3. Later\n\n| D3 | No | Yes |\n",
                 (*check, *scores)),
                ("in another section", adr.replace("### M2. ", "### M3. "), ()),
                ("the scores are not named", adr.replace(I.RELEASE[1], "Later"), check),
                ("no file", I.Refused("git show"), ())):
            for key in (*check, *scores):
                with self.subTest(what, key=key), \
                        mock.patch.object(I, "_git", side_effect=[text]), \
                        mock.patch("resource.getrlimit", return_value=(1, 1)), \
                        mock.patch.object(sys, "argv", ["x", key, "--scratch", "/var/tmp"]), \
                        self.assertRaisesRegex(
                            I.Refused, "ulimit" if key in released else f"^{key}: {I.D8_STATUS}$"):
                    I.main({"d8_readiness": work, "d8": work},
                           str(ROOT / "tests/t16a_rescore.py"))

    def test_a_score_needs_the_readiness_check_and_the_mandatory_passes(self) -> None:
        p, asked = I.load(), []
        tree = "\n".join(f for x in p["passes"] for f in (
            *I._files(x), I.LOGS + x["records"]["completion"]))
        with mock.patch.object(I, "_git", return_value=tree), \
                mock.patch.object(I, "finished", lambda p, key, root: asked.append(key)):
            I.gate(p, "d8")
        self.assertLessEqual({"d8_readiness", *(f"{d}{x}" for d in ("d2", "d3", "d4") for x in (
            "", "_regeneration_1", "_regeneration_2", "_audit"))}, set(asked))

    def test_a_tree_that_is_not_clean_and_files_that_stand(self) -> None:
        root = self.copy(self.first)
        (root / "another").write_text("x")
        self.refuses(root, "preflight", "the tree is not clean")
        (root / "another").unlink()
        (root / SCHEMA).write_text("{}")
        commit(root)
        self.refuses(root, "preflight", "without a completion record are in the index")
        root = self.copy(self.base)
        (root / I.LOGS / "preflight.completion.json").unlink()
        self.refuses(root, "preflight", "without a completion record are in the index")

    def test_another_input(self) -> None:
        root = self.copy(self.first)
        (root / STEER).write_text("constructed")
        commit(root)
        self.refuses(root, "preflight", "not the registered data")

    def test_a_records_preflight_that_leaves_no_record(self) -> None:
        self.refuses(self.first, "preflight", "resources.json", says="spoil")

    def test_a_constructed_run_on_registered_data(self) -> None:
        for says in ("link", "copy"):
            with self.subTest(says):
                self.refuses(self.first, "preflight", "registered data", says=says)
        scratch = self.scratch()
        (scratch / "x").write_text("x")
        self.refuses(self.first, "preflight", "an empty folder", "--constructed", scratch=scratch)


class APassThatDoesNotEnd(PassTest):
    def fails(self, says: str, reason: str) -> Path:
        """It leaves its run and its resource record under another name, and no step starts."""
        root = self.copy(self.first, says)
        code, said = begin(root, "preflight", self.scratch())
        self.assertEqual(code, 1)
        self.assertRegex(said, reason)
        self.assertEqual(self.logs(root), [
            "failed-1.preflight.resources.json", "failed-1.preflight.run.json"])
        self.assertFalse((root / SCHEMA).exists())
        run = self.log(root, "failed-1.preflight.run.json")
        self.assertRegex(run[I.REASON]["reason"], reason)
        self.assertEqual(run[I.CODE], 1)
        self.assertIsNotNone(run["end"])
        commit(root)
        self.refuses(root, "preflight_regeneration_1", "preflight.completion.json: missing")
        return root

    def test_it_raises_and_is_made_again(self) -> None:
        root = self.fails("raise", "Failed: no row in x")
        run = self.log(root, "failed-1.preflight.run.json")
        self.assertEqual(run[I.REASON]["omissions"], [{"key": [1, "S"], "reason": "G1"}])
        steer(root, "registered")
        self.made(root, "preflight")
        self.assertEqual(self.log(root, "preflight.run.json")["attempt"], 2)

    def test_it_needs_more_than_the_cap(self) -> None:
        root = self.fails("exhaust", "MemoryError")
        used = self.log(root, "failed-1.preflight.resources.json")
        self.assertEqual(used["the cap"], {"address_space_kib": 4000000})
        self.assertGreater(used["peak memory"]["resident_kib"], 0)
        steer(root, "registered")
        self.refuses(root, "preflight", "the cap was exhausted")

    def test_what_it_may_not_read_and_what_it_does_not_say_it_read(self) -> None:
        for says in ("open", "open gzip", "open os"):
            with self.subTest(says):
                self.fails(says, "registered data that it may not read: texts.jsonl.gz")
        root = self.copy(self.first, "unlisted")
        self.made(root, "preflight")
        self.assertEqual([x["path"] for x in I.opened(root / SCHEMA)["header"]["inputs"]],
                         [STEER, I.RESULTS + "t15/final/results.json"])

    def test_a_path_in_its_result(self) -> None:
        self.fails("path", "names a path")

    def test_it_is_killed(self) -> None:
        for says, left in (("kill", []), ("kill at the end", ["schema.json"])):
            with self.subTest(says):
                root = self.copy(self.first, says)
                code, _ = begin(root, "preflight", self.scratch())
                self.assertEqual(code, -9)
                self.assertEqual(self.logs(root), ["preflight.resources.json", "preflight.run.json"])
                code, said = begin(root, "preflight", self.scratch())
                self.assertEqual(code, 1)
                self.assertRegex(said, "attempt 1 was interrupted")
                names = [*(f"preflight.{k}.json" for k in ("resources", "run")), *left]
                self.assertEqual(self.logs(root), [f"failed-1.{n}" for n in names])
                self.assertFalse((root / SCHEMA).exists())
                run = self.log(root, "failed-1.preflight.run.json")
                self.assertRegex(run[I.REASON]["reason"], "interrupted")
                steer(root, "registered")
                self.made(root, "preflight")

    def test_a_time_in_a_result_is_a_regeneration_that_differs(self) -> None:
        root = self.copy(self.first, "time")
        self.made(root, "preflight")
        key = "preflight_regeneration_1"
        code, said = begin(root, key, self.scratch())
        self.assertEqual(code, 1)
        self.assertRegex(said, "the regeneration differs")
        self.assertEqual([n for n in self.logs(root) if key in n], [
            f"failed-1.{key}.{n}.json" for n in ("comparison", "regenerated", "resources", "run")])
        self.assertFalse(self.log(root, f"failed-1.{key}.comparison.json")["equal or not"])
        self.assertNotEqual((root / SCHEMA).read_bytes(),
                            (root / I.LOGS / f"failed-1.{key}.regenerated.json").read_bytes())
        commit(root)
        for other in (key, "preflight_regeneration_2"):
            self.refuses(root, other, "a regeneration differed")
        with mock.patch.object(I, "ROOT", root):
            for check in (lambda: I.finished(I.load(), "preflight", root),
                          lambda: I.gate(I.load(), "preflight_audit")):
                with self.assertRaisesRegex(I.Refused, "a regeneration differed"):
                    check()


class TheIdentityPass(PassTest):
    def test_the_command(self) -> None:
        """The small repository has not the published T14 files: both are reported. With their own
        digests in its code and its protocol the pass is made."""
        root = self.copy(self.first)
        protocol = (root / SCHEMA).with_name("protocol.json")
        p = json.loads(protocol.read_text())
        next(x for x in p["passes"] if x["key"] == "identity")["script"] = "tests/t16a_inputs.py"
        protocol.write_text(json.dumps(p))
        for file in (root / I.LOGS).glob("identity.*"):
            file.unlink()
        commit(root)
        code, said = begin(root, "identity", self.scratch(), script="t16a_inputs")
        self.assertEqual(code, 1)
        self.assertRegex(said, "the check found failures")
        due = [{"key": f"t14/{n}", "kind": "published sha256"} for n in I.T14_FILES]
        self.assertEqual(self.log(root, "failed-1.identity.check.json")[I.FAILURES], due)
        self.assertEqual(
            self.log(root, "failed-1.identity.run.json")[I.REASON]["omissions"], due)
        self.assertFalse((root / I.LOGS / "identity.completion.json").exists())
        for file in (protocol, root / "tests/t14_integrity.py"):
            text = file.read_text()
            for i in p["inputs"]:
                if i["published_sha256"]:
                    text = text.replace(i["published_sha256"], I.hashes(root / i["path"])[0])
            file.write_text(text)
        commit(root)
        code, said = begin(root, "identity", self.scratch(), script="t16a_inputs")
        self.assertEqual((code, said), (0, ""))
        I.finished(I.load(), "identity", root)
        check = self.log(root, "identity.check.json")
        self.assertEqual(check["the keys checked"][:38], [i["key"] for i in p["inputs"]])
        self.assertEqual([len(check["the keys checked"]), check[I.FAILURES]], [46, []])


class TheIdentityOfTheInputs(unittest.TestCase):
    """On the constructed set, with its own identities."""
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        I.constructed_inputs(self.root)
        self.registered = json.loads(I.PROTOCOL.read_text(encoding="utf-8"))["inputs"]
        self.expected = I._expected(I.Run(I.load(), "identity", self.root, {}))

    def failures(self) -> List[Tuple[str, str]]:
        return [(x["key"], x["kind"]) for x in I.identity_of(self.root, self.expected)[I.FAILURES]]

    def change(self, key: str) -> Path:
        """Another last byte."""
        path = self.root / next(i["path"] for i in self.expected if i["key"] == key)
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        return path

    def test_an_intact_set_passes(self) -> None:
        self.assertEqual(self.failures(), [])

    def test_the_registered_expectations_are_those_of_the_protocol(self) -> None:
        run = I.Run(I.load(), "identity", I.ROOT, {})
        self.assertEqual(I._expected(run), self.registered)
        self.assertEqual(len({i["path"] for i in self.registered}), 38)
        self.assertEqual([i["path"] for i in self.expected], [i["path"] for i in self.registered])
        self.assertFalse({i["blob"] for i in self.expected} & {i["blob"] for i in self.registered})
        found = I.identity_of(self.root, self.registered)[I.FAILURES]
        self.assertEqual([x["key"] for x in found if x["kind"] == "blob"],
                         [i["key"] for i in self.registered])

    def test_one_byte_of_each_file_of_a_set(self) -> None:
        for name in I.T15_SETS:
            for kind, members in I.MEMBERS.items():
                for member in (*members, manifest_name(kind)):
                    key = f"{name}/{member}"
                    with self.subTest(key):
                        self.change(key)
                        found = self.failures()
                        self.assertEqual(found[0], (key, "blob"))
                        self.assertEqual(found[1], (f"{name}/{manifest_name(kind)}", "seal"))
                        if member != manifest_name(kind):
                            self.assertEqual(len(found), 2)
                        self.change(key)         # back again
        self.assertEqual(self.failures(), [])

    def test_a_member_that_is_absent(self) -> None:
        for key in ("final/requests.jsonl.gz", "validation/manifest_metrics.json"):
            path = self.root / I.RESULTS / "t15" / key
            data = path.read_bytes()
            path.unlink()
            kind = "raw" if "requests" in key else "metrics"
            with self.subTest(key):
                self.assertEqual(self.failures(), [
                    (key, "absent"), (f"{key.split('/')[0]}/{manifest_name(kind)}", "seal")])
                I.canonical(I.identity_of(self.root, self.expected))       # a record can hold it
            path.write_bytes(data)

    def test_a_member_and_its_manifests_changed_together(self) -> None:
        self.change("final/held_out.jsonl.gz")
        folder = self.root / I.RESULTS / "t15/final"
        later = list(I.MEMBERS)[1:]
        for kind in later:
            (folder / manifest_name(kind)).unlink()
        for kind in later:
            seal(folder, kind)
        found = self.failures()
        self.assertEqual({kind for _, kind in found}, {"blob"})
        self.assertEqual({key for key, _ in found}, {
            "final/held_out.jsonl.gz", *(f"final/{manifest_name(k)}" for k in later)})

    def test_a_T14_file_and_two_failures_at_once(self) -> None:
        self.change("t14/protocol.json")
        wrong = [("t14/protocol.json", "blob"), ("t14/protocol.json", "published sha256")]
        self.assertEqual(self.failures(), wrong)
        path = self.change("final/policies.jsonl.gz")
        path.write_bytes(path.read_bytes() + b"x")
        self.assertEqual(self.failures(), [
            *wrong, ("final/policies.jsonl.gz", "blob"), ("final/policies.jsonl.gz", "size"),
            ("final/manifest_deployments.json", "seal")])


class ThePreflight(unittest.TestCase):
    """On the constructed set: no row of a stored file is in it."""
    text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = json.dumps(I.constructed_set())

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.protocol = Path(folder.name).resolve(), I.load()
        self.files = json.loads(self.text)

    def body(self) -> Any:
        """The report on `files` as they are now, which a result file can hold."""
        I.write_constructed(self.root, self.files)
        paths = {i["path"]: None for i in self.protocol["inputs"]}
        made = I.preflight_of(I.Run(self.protocol, "preflight", self.root, paths))
        I.canonical(made)
        return made

    def trace(self) -> List[Any]:
        """The omissions of D4 on `files` as they are now: the field and the reason of each."""
        files = {k: v for k, v in self.files.items() if k.startswith("validation/")}
        I.write_constructed(self.root, files)
        paths = {i["path"]: None for i in self.protocol["inputs"]}
        report, _ = I._validation(I.Run(self.protocol, "preflight", self.root, paths),
                                  I.Counter()).report()
        return self.omissions({"populations": [report]}).get("D4", [])

    def omissions(self, body: Any) -> Dict[str, List[Any]]:
        """By population, the key, the field and the reason of every omission; each once."""
        return {x["population"]: list(dict.fromkeys(
            (*o["key"], o["field"], o["reason"]) for o in x["omissions"]))
            for x in body["populations"] if x["omissions"]}

    def usable(self, body: Any, name: str) -> Any:
        return next(x for x in body["populations"] if x["population"] == name)["usable"]

    def field(self, body: Any, file: str, name: str) -> List[Any]:
        x = next(x for x in body["fields"] if (x["file"], x["field"]) == (file, name))
        return [x["present"], x["type_holds"], x["gap"]]

    def run_of(self, key: Tuple[str, int, str]) -> List[Any]:
        """The stored run of a key, as the list of its columns."""
        raw = self.files[I.WEDGE]["raw"]
        found: List[Any] = next(r for r in raw["runs"] if r[1] == key[2] and [
            raw["rows"][r[0]][k] for k in (0, 1, 4)] == ["mandatory, 20 episodes", *key[:2]])
        return found

    def test_a_complete_set(self) -> None:
        body = self.body()
        self.assertEqual({k: set(x) for k, rows in body.items() for x in rows},
                         {k: set(v) for k, v in self.protocol["preflight"]["may_report"].items()})
        self.assertEqual([(x["population"], x["original"], x["observed"], x["omissions"])
                          for x in body["populations"]],
                         [(d, n, n, []) for d, n in (("D1", 3700), ("D2", 600), ("D3", 200),
                                                     ("D4", 2), ("D8", 2960))])
        for x in body["populations"]:
            self.assertEqual(set(x["usable"].values()), set() if x["population"] == "D8"
                             else {x["original"]})
        due = [(x["deliverable"], x["file"], f["field"]) for x in self.protocol["stored_fields"]
               if x["checked_by"] == "preflight" for f in x["fields"]]
        self.assertEqual([(x["deliverable"], x["file"], x["field"]) for x in body["fields"]], due)
        full = {"D1": 3700, "D2": 600, "D3": 200, "D4": 2}
        for x in body["fields"]:
            self.assertEqual([x["present"], x["type_holds"], x["gap"]],
                             [full[x["deliverable"]]] * 2 + [None], x["field"])
        self.assertEqual({x["file"]: x["count"] for x in body["unexpected_rows"]}, {
            I.WEDGE: 1000, I.STARTS: 1, I.METRICS: 1, I.UNIT_ARMS: 1, I.RESULTS_T15: 5,
            "final/protocol.json": 1, **{f"validation/{n}": 1 for n in (
                "protocol.json", "texts.jsonl.gz", "records.jsonl.gz", "unit_arms.jsonl.gz")},
            "validation/deployments.jsonl.gz": 2})
        self.assertEqual(I.canonical(self.body()), I.canonical(body))

    def test_rows_that_are_absent_or_there_twice_and_joins_that_are_missing(self) -> None:
        metrics, arms = self.files[I.METRICS], self.files[I.UNIT_ARMS]
        del metrics[0], arms[6]                                  # (0, S1), and the join of (1, S0)
        metrics.append(metrics[10])                              # (2, S0)
        arms.append(arms[19])                                    # (4, S1)
        arms[30]["looks"][0]["end"] = 10                         # (6, S0): another end
        self.files["final/protocol.json"]["units"][7]["arms"].remove("S0-1000")
        self.run_of(("R3:Goto:arrived:+:at(agent,place)", 3, "S"))[1] = "gone"
        runs = self.files[I.WEDGE]["raw"]["runs"]
        runs.append(self.run_of(("R3:Goto:arrived:+:at(agent,place)", 4, "LS")))
        self.run_of(("R3:Goto:arrived:+:at(agent,place)", 5, "S"))[2] = [9]
        self.files["validation/texts.jsonl.gz"].pop(0)
        body = self.body()
        place = "R3:Goto:arrived:+:at(agent,place)"
        self.assertEqual(self.omissions(body), {
            "D1": [(0, "S1", None, "row absent"), (1, "S0", None, "join missing"),
                   (2, "S0", None, "row twice"), (4, "S1", None, "row twice"),
                   (6, "S0", None, "join missing"), (7, "S0-1000", None, "join missing")],
            "D2": [(place, 3, "S", None, "row absent"), (place, 4, "LS", None, "row twice"),
                   (place, 5, "S", None, "join missing")],
            "D3": [(place, 3, None, "row absent"), (place, 5, None, "join missing")],
            "D4": [(35, "S1", None, "join missing"), (36, "S1", None, "join missing")],
            "D8": [(1, "S0", None, "row absent"), (7, "S0-1000", None, "join missing")]})
        for x in body["populations"]:
            self.assertEqual(x["original"] - x["observed"], len({*map(str, (
                o["key"] for o in x["omissions"]))}))
        self.assertEqual(self.usable(body, "D1")["counts"], 3694)
        self.assertEqual(body["unexpected_rows"][0]["count"], 1001)

    def test_every_join_of_the_trace(self) -> None:
        name = "validation/"
        for file, change, reason in (
                ("unit_arms.jsonl.gz", lambda r: r[1]["looks"][1].update(sequence=5), "join missing"),
                ("unit_arms.jsonl.gz", lambda r: r[1]["evidence"].pop(), "join missing"),
                ("unit_arms.jsonl.gz", lambda r: r[1]["evidence"][0].append([7, 1]),
                 "join missing"),
                ("deployments.jsonl.gz", lambda r: r.append(r[3]), "row twice"),
                ("deployments.jsonl.gz", lambda r: r.pop(3), "join missing"),
                ("deployments.jsonl.gz", lambda r: r[3]["record"].update(lineage="e" * 64),
                 "join missing"),
                ("protocol.json", lambda r: r["units"].pop(1), "join missing"),
                ("protocol.json", lambda r: r["units"].append(r["units"][1]), "row twice"),
                ("unit_arms.jsonl.gz", lambda r: r.pop(1), "row absent")):
            with self.subTest(f"{file}, {reason}"):
                self.files = json.loads(self.text)
                change(self.files[name + file])
                self.assertEqual(self.trace(), [(35, "S1", None, reason)])
        self.files = json.loads(self.text)
        self.files["validation/texts.jsonl.gz"] *= 2
        self.assertEqual({x[-1] for x in self.trace()}, {"row twice"})

    def test_an_absence_for_the_population_and_for_single_keys(self) -> None:
        """G2, G3, and what is no gap; a gap does not hide a failure of the same requirement."""
        metrics = self.files[I.METRICS]
        for row in metrics:
            del row["event_looks"], row["relapses"]
        metrics[3]["failed_looks"] = None                        # (0, S0-1000): exposure
        del metrics[5]["looks"][1]["recovered"]                  # (1, S1)
        metrics[6]["first_recovery"] = True                      # (1, S0)
        for table in self.files[I.RESULTS_T15]["recovery"][4:5]:
            del table["at risk"]                                 # S0-100, stratum E
        place = "R3:Goto:arrived:+:at(agent,place)"
        for step in self.run_of((place, 2, "S"))[4]:
            step.update(tied="two")
        for step in self.run_of((place, 3, "S"))[4]:
            del step["tied"], step["group"]
        body = self.body()
        self.assertEqual(self.field(body, I.METRICS, "event_looks"), [0, 0, "G2"])
        self.assertEqual(self.field(body, I.METRICS, "looks[].recovered"), [3699, 3699, None])
        self.assertEqual(self.field(body, I.METRICS, "first_recovery"), [3700, 3699, None])
        self.assertEqual(self.field(body, I.RESULTS_T15, "recovery[].at risk"), [2960, 2960, None])
        self.assertEqual(self.field(body, I.WEDGE, "raw.runs[].steps[].tied"), [199, 198, None])
        one = {(*o["key"], o["requirement"]): (o["field"], o["reason"])
               for o in body["populations"][0]["omissions"]}
        against, wrong = "field absent against the writer", "wrong type"
        self.assertEqual(one[0, "S1", "exposure"], ("event_looks", "G2"))
        self.assertEqual(one[0, "S0-1000", "exposure"], ("failed_looks", wrong))
        self.assertEqual(one[1, "S1", "exposure"], ("looks[].recovered", against))
        self.assertEqual(one[1, "S0", "acquisition"], ("first_recovery", wrong))
        self.assertEqual(one[2, "S0-100", "reconciliation"], ("recovery[].at risk", against))
        self.assertEqual(one[2, "S0", "reconciliation"], ("relapses", "G2"))
        self.assertEqual(self.usable(body, "D1"), {
            "joins": 3700, "acquisition": 3698, "losses_returns_status": 0, "counts": 3700,
            "exposure": 0, "recovered_time": 3699, "arm_start": 3700, "reconciliation": 0,
            "coverage": 3700})
        self.assertEqual([x["observed"] for x in body["populations"]], [3700, 600, 200, 2, 2960])
        self.assertEqual(self.omissions(body)["D3"], [
            (place, 2, "raw.runs[].steps[].tied", wrong),
            (place, 3, "raw.runs[].steps[].tied", against)])
        # The same absence, when the writer permits it in this population.
        for x in self.protocol["stored_fields"]:
            for f in x["fields"]:
                f["writer"] = f["writer"].replace(", which arm S does not use", "")
        body = self.body()
        self.assertEqual(self.field(body, I.WEDGE, "raw.runs[].steps[].tied"), [199, 198, "G3"])
        self.assertEqual(self.omissions(body)["D3"], [
            (place, 2, "raw.runs[].steps[].tied", wrong),
            (place, 3, "raw.runs[].steps[].tied", "G3")])

    def test_what_the_row_explains_and_what_it_does_not(self) -> None:
        def named(change: Callable[[Any], Any]) -> List[Any]:
            self.files = json.loads(self.text)
            change(self.files["validation/deployments.jsonl.gz"][3])
            return [x[2:] for x in self.trace()]
        against, wrong = "field absent against the writer", "wrong type"
        listed = [f["field"] for x in self.protocol["stored_fields"] for f in x["fields"]
                  if " of a " in f["field"] and x["deliverable"] == "D4"]
        for change, due in (
                (lambda r: r["bodies"][3].update(head=None), []),
                (lambda r: r["bodies"][0].update(head=None), [("bodies[].head", wrong)]),
                (lambda r: r["bodies"][3].update(refers=None), [("bodies[].refers", wrong)]),
                (lambda r: r["receipt"].update(previous_receipt=None),
                 [("receipt.previous_receipt", wrong)]),
                (lambda r: r.update(bodies=[]), [("bodies[]", wrong)]),
                (lambda r: r["record"].pop("values"), [("record", wrong)]),
                (lambda r: r["bodies"][1].pop("names"), [("bodies[].names", against)]),
                (lambda r: r["bodies"][0]["details"]["entries"][0].pop("slot"),
                 [(listed[0], against)]),
                (lambda r: r["bodies"][1]["details"].pop("explains"), [(listed[1], against)]),
                (lambda r: r["bodies"][2]["details"].pop("before"), [(listed[2], against)]),
                (lambda r: r["bodies"][1].update(details={}), [(listed[0], against),
                                                               (listed[1], against)])):
            with self.subTest(due):
                self.assertEqual(named(change), due)

    def test_no_outcome_reaches_the_report(self) -> None:
        """Every outcome field takes another value of its type. The body has the same bytes, and the
        header changes in the digests of the inputs alone."""
        other: Dict[str, List[Any]] = {
            "text": ["zq"], "boolean": [True, False], "integer": [77], "integer or null": [None, 77],
            "text or null": [None, "zq"], "list of integers": [[], [77, 78]],
            "list of texts": [["zq"]], "list of objects": [[], [{"zq": 1}]],
            "list of triples": [[], [["zq", "zr", "zs"]]], "list of positions in raw.texts": [[1]],
            "list of [end, stage, number of changes]": [[], [[77, "zq", 9]]], "object": [{"zq": 1}],
            "object (head, events, documents) or null": [
                None, {"head": "zq", "events": [], "documents": []}]}

        def put(value: Any, path: List[str], new: Any) -> None:
            name = path[0].removesuffix("[]")
            if len(path) == 1:
                value[name] = new
            else:
                for v in value[name] if path[0].endswith("[]") else [value[name]]:
                    if isinstance(v, dict):
                        put(v, path[1:], new)

        def made(name: str) -> Dict[str, Any]:
            run = I.Run(self.protocol, "preflight", self.root, {})
            self.body()
            run.files = I._inputs_of(self.protocol, x, self.root, True)
            (self.root / I.LOGS).mkdir(parents=True, exist_ok=True)
            (self.root / SCHEMA).unlink(missing_ok=True)
            I._make(self.protocol, x, run, I.WORKS["preflight"], name)
            return I.opened(self.root / SCHEMA)
        x = I._pass(self.protocol, "preflight")
        before, columns = made("c"), list(I.RUN_COLUMNS)
        for turn in (0, 1):
            self.files = json.loads(self.text)
            runs = self.files[I.WEDGE]["raw"]["runs"]
            self.files[I.WEDGE]["raw"]["runs"] = [dict(zip(columns, r)) for r in runs]
            for row in self.files["validation/deployments.jsonl.gz"]:
                for body in row["bodies"][:2]:                   # a tested change becomes a forced one
                    body["details"] = row["bodies"][1 - turn]["details"]
            for stored in self.protocol["stored_fields"]:
                for f in stored["fields"] if stored["checked_by"] == "preflight" else ():
                    if f["nature"] == "outcome" and not f["field"].startswith("bodies[].details"):
                        rows, new = self.files[stored["file"]], other[f["type"]]
                        for row in rows if isinstance(rows, list) else [rows]:
                            put(row, f["field"].split("."), new[turn % len(new)])
            self.files[I.WEDGE]["raw"]["runs"] = [
                [r[c] for c in columns] for r in self.files[I.WEDGE]["raw"]["runs"]]
            after = made("c")
            self.assertEqual(I.canonical(after["body"]), I.canonical(before["body"]))
            old, new = before["header"].pop("inputs"), after["header"].pop("inputs")
            self.assertEqual(after["header"], before["header"])
            before["header"]["inputs"] = old
            self.assertEqual([i["path"] for i in new], [i["path"] for i in old])
            self.assertEqual({Path(i["path"]).name for i, j in zip(new, old) if i != j}, {
                "final_wedge.json", "metrics.jsonl", "unit_arms.jsonl.gz", "results.json",
                "deployments.jsonl.gz"})

    def test_what_is_refused_says_no_value(self) -> None:
        for file, text, reason in (
                (I.METRICS, '{"unit": 1, "recovered": SECRET}\n', "not whole lines of valid JSON"),
                (I.METRICS, '{"unit": 1, "recovered": "SECRET"}', "not whole lines of valid JSON"),
                (I.RESULTS_T15, '{"recovery": "SECRET', "not valid JSON"),
                (I.WEDGE, '{"SECRET": NaN}', "not valid JSON")):
            with self.subTest(file):
                I.write_constructed(self.root, self.files)
                path = next(i["path"] for i in self.protocol["inputs"] if i["key"] == file)
                (self.root / path).write_text(text)
                run = I.Run(self.protocol, "preflight", self.root,
                            {i["path"]: None for i in self.protocol["inputs"]})
                with self.assertRaisesRegex(I.Refused, f"^{file}: {reason}$") as e:
                    I.preflight_of(run)
                self.assertNotIn("SECRET", "".join(traceback.format_exception(e.exception)))
        with mock.patch.object(I, "_final", side_effect=KeyError("SECRET")):
            with self.assertRaisesRegex(I.Failed, r"^preflight: KeyError at line \d+$") as f:
                self.body()
            self.assertNotIn("SECRET", "".join(traceback.format_exception(f.exception)))
        with self.assertRaisesRegex(I.Refused, "not a file of pass preflight"):
            I.Run(self.protocol, "preflight", self.root, {}).read("docs/other.json")
        with self.assertRaisesRegex(I.Refused, "final/other.json: not an input"):
            I._whole(I.Run(self.protocol, "preflight", self.root, {}), "final/other.json")
        self.files["final/protocol.json"]["units"].pop(0)
        with self.assertRaisesRegex(I.Refused, "D1: the protocol of the set does not give"):
            self.body()

    def test_rows_of_another_form_are_listed_and_not_read(self) -> None:
        """A row whose keys cannot be read is counted, and the key it may have had is absent."""
        self.files[I.METRICS][0] = ["a", "row"]
        self.files[I.METRICS][1]["unit"] = [0]
        self.files[I.UNIT_ARMS][2]["looks"] = {"end": 3}
        self.files[I.WEDGE]["raw"]["runs"][0][0] = "first"
        body = self.body()
        self.assertEqual(self.omissions(body)["D1"], [
            (0, "S1", None, "row absent"), (0, "S0", None, "row absent"),
            (0, "S0-100", "looks[].end", "wrong type")])
        self.assertEqual([x[3:] for x in self.omissions(body)["D2"]], [(None, "row absent")])
        counts = {x["file"]: x["count"] for x in body["unexpected_rows"]}
        self.assertEqual((counts[I.METRICS], counts[I.WEDGE]), (3, 1001))

    def test_the_command_on_the_constructed_set(self) -> None:
        made = []
        for _ in range(2):
            with tempfile.TemporaryDirectory(dir="/var/tmp") as folder:
                self.assertEqual(begin(ROOT, "preflight", Path(folder), "--constructed",
                                       script="t16a_inputs"), (0, ""))
                made.append((Path(folder) / SCHEMA).read_bytes())
        self.assertEqual(made[0], made[1])


class WhatIsWritten(unittest.TestCase):
    def test_canonical_bytes(self) -> None:
        self.assertEqual(I.canonical({"b": [True, None, "é p/q"], "a": 1}),
                         '{"a":1,"b":[true,null,"é p/q"]}\n'.encode())
        for value in (0.5, {1: "x"}, {"x": {"a"}}, [b"x"]):
            with self.subTest(value), self.assertRaises((I.Refused, TypeError)):
                I.canonical(value)

    def test_nothing_of_the_machine(self) -> None:
        with mock.patch("getpass.getuser", return_value="ada"), \
                mock.patch("socket.gethostname", return_value="Tower-7.lan"):
            for text in ("/home/x", "in /srv", "a\n/etc", "file:///x", "~/x", "C:\\x", "a@b.org",
                         "by Ada.", "ada_x", "tower-7"):
                with self.subTest(text):
                    for value in ([text], {text: 1}):
                        with self.assertRaises(I.Refused):
                            I.canonical(value)
            I.canonical(["docs/thesis/x.json", "1/2", "S0 / S1", "Adam", "the root"])


class TheCommittedReport(unittest.TestCase):
    """`schema.json`, as the pass wrote it: its bytes, every key of its rows, and full coverage."""

    def test_the_bytes_the_keys_and_the_coverage(self) -> None:
        raw = (I.ROOT / I.HOLDS["preflight"]).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), REPORT)
        body, may = json.loads(raw)["body"], I.load()["preflight"]["may_report"]
        self.assertEqual(set(body), set(may))
        for part, names in may.items():
            for row in body[part]:
                self.assertEqual(set(row), set(names), part)
        self.assertEqual({x["population"]: (x["original"], x["observed"], len(x["omissions"]))
                          for x in body["populations"]},
                         {"D1": (3700, 3700, 0), "D2": (600, 600, 0), "D3": (200, 200, 0),
                          "D4": (2, 2, 0), "D8": (2960, 2960, 0)})
        for x in body["populations"]:
            self.assertEqual(set(x["usable"].values()), {x["original"]} if x["usable"] else set())
        self.assertEqual({x["gap"] for x in body["fields"]}, {None})


if __name__ == "__main__":
    unittest.main()
