"""Phase T15: the diagnostic metadata of the live requests (not a test module).

ADR `docs/decisions/T15_CLOSED_LOOP_ADAPTIVE_LEARNING.md`, A.20. What a hosted model tells of itself
with an answer cannot be asked for again. This file keeps it beside the live pass. It is no evidence:
nothing that learns, proposes, accepts, stops, orders, evaluates or verifies reads it, and the live
pass is the same with it, without it and with a broken one.

    Diary       the file, `diagnostics/requests.jsonl` in the working folder of the live pass
    Observed    a binding round the real one, which passes everything through and tells the diary
    stated      what a raw reply says, and None for what it does not say
    read        the attempts of a file, for a report. Nothing of the harness calls it

A line of the file is one JSON object, in ASCII with sorted keys. It is written whole with one call,
is never changed or removed, and has no text of a prompt, an answer or the thinking:

    opened      the file is opened by a process: `format`, `opening` (its number), `code` (the sha256
                of this module, which is not in the list of the code that makes evidence), `at`
    begin       an attempt begins: its `id`, the `request` (its sha256, as in the ledger), the `unit`,
                the `call` (which call of this request in this unit it is, counted from 1 over the
                whole file, as the ledger counts cycles), the `attempt` (from 0, as the ledger counts
                them), `began`
    end         the same `id`, `ended`, `seconds`, `status`, `error`, `http status`,
                `attempts allowed`, `another follows`, `provider`

All times are UTC. `seconds` is of a clock that does not jump and covers the call of the client
library, so a failed attempt can have ended before anything was sent. `status` is "answered", "failed",
or "interrupted" when something that is no error ended the call; an attempt without its second line was
interrupted too. `error` is the name of a class alone, because a message can hold an address or a key.
`http status` is the one of a reply: LiteLLM gives its own errors a number also when nothing came back
(500 for a cut connection, 408 for a timeout), and that is not taken. `provider` is None when no reply
was seen. LiteLLM does not show the text of a reply with an HTTP error, so there it is None too.

What the client library says of a reply is not what the provider said: LiteLLM takes the name of the
model from the request, writes "stop" for every end, estimates missing counts and computes a cost
from a price list. So the values are read from the raw reply (`TAKEN`).
"""
from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from pomdp.repair import repair_prompt_hash

FORMAT = "maaos-t15-diagnostics/1"
Json = Dict[str, Any]


# ── 1. what a reply says ────────────────────────────────────────────────────────────────────
def _text(value: Any) -> Optional[str]:
    return value if type(value) is str else None


def _count(value: Any) -> Optional[int]:
    return value if type(value) is int and value >= 0 else None


def _amount(value: Any) -> Optional[float]:
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


#: What is taken from a reply: its name in the file, the one name that the reply can have it under,
#: and what it has to be. Ollama gives the model, for a hosted one sometimes the remote model, the
#: time, the reason of the end and the two counts. It has no name for the last three; they are taken
#: only when a reply says them in these words, and nothing else is ever turned into one of them.
TAKEN: Tuple[Tuple[str, str, Callable[[Any], Any]], ...] = (
    ("model", "model", _text), ("remote model", "remote_model", _text),
    ("created at", "created_at", _text), ("done reason", "done_reason", _text),
    ("input tokens", "prompt_eval_count", _count), ("output tokens", "eval_count", _count),
    ("version", "model_version", _text), ("reasoning tokens", "reasoning_tokens", _count),
    ("cost", "cost", _amount))
#: What a field of a reply is called, when its name is written down. Another name can be any text.
PLAIN = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def stated(reply: Any) -> Json:
    """What a raw reply says. A value that is not there, or is not what it has to be, is None: a
    zero is a zero that the provider gave. `thinking length` counts the characters of a thinking
    text that came apart from the answer. `fields` has the names of what the reply had, those of its
    message with `message.` before them; it is None when the reply is no JSON object."""
    try:
        data = json.loads(reply) if type(reply) is str else None
    except (ValueError, RecursionError):
        data = None
    whole = data if isinstance(data, dict) else {}
    inner = whole.get("message")
    message = inner if isinstance(inner, dict) else {}
    thinking, names = _text(message.get("thinking")), [*whole, *(f"message.{n}" for n in message)]
    return {
        **{name: kind(whole.get(given)) for name, given, kind in TAKEN},
        "thinking length": None if thinking is None else len(thinking),
        "fields": None if data is not whole else sorted(
            {n if PLAIN.fullmatch(n) else "another name" for n in names})}


def http_status(error: Optional[BaseException]) -> Optional[int]:
    """The status of the reply that an error stands for: that of the error of the HTTP client which
    is behind it. None when there is none, whatever number the error itself carries."""
    seen: List[int] = []
    while error is not None and id(error) not in seen:
        seen.append(id(error))
        if any((k.__module__.partition(".")[0], k.__name__) == ("httpx", "HTTPStatusError")
               for k in type(error).__mro__):
            code = getattr(getattr(error, "response", None), "status_code", None)
            return code if type(code) is int else None
        error = error.__cause__ or error.__context__
    return None


# ── 2. the file ─────────────────────────────────────────────────────────────────────────────
def _lines(data: bytes) -> Tuple[List[Json], int]:
    """The whole lines of a file, and how many were cut."""
    found: List[Json] = []
    pieces = [piece for piece in data.split(b"\n") if piece]
    for piece in pieces:
        with contextlib.suppress(ValueError, RecursionError):
            value = json.loads(piece)
            found += [value] if isinstance(value, dict) else []
    return found, len(pieces) - len(found)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def safely(note: Callable[..., None]) -> Callable[..., None]:
    """A note of a diary never raises an error. The first one that goes wrong turns the diary off."""
    @functools.wraps(note)
    def noted(self: "Diary", *given: Any, **named: Any) -> None:
        if not self.off:
            try:
                note(self, *given, **named)
            except Exception as error:
                self.turn_off(error)
    return noted


class Diary:
    """The file and the attempt that is under way. It is opened at the first request, when the live
    pass has its locks: a command that is refused before leaves nothing. A failure turns it off for
    good, is told once on the error stream, and changes nothing else. `attempts`: how many attempts
    the binding makes at most in one call."""

    def __init__(self, path: Path, attempts: int) -> None:
        self.path, self.attempts, self.off = path, attempts, False
        self._file: Optional[int] = None
        self._calls: Dict[Tuple[Any, Any], int] = {}
        self._of: Json = {}                               # the call that is under way
        self._next, self._id, self._began = 0, "", 0.0
        self._provider: Optional[Json] = None

    @safely
    def called(self, request: Any, unit: int) -> None:
        """The binding is called with this request."""
        if self._file is None:
            self._open()
        key = unit, repair_prompt_hash(request)
        self._calls[key] = self._calls.get(key, 0) + 1
        self._of = {"unit": unit, "request": key[1], "call": self._calls[key]}
        self._next = 0

    @safely
    def begin(self) -> None:
        """An attempt begins."""
        attempt, self._next, self._provider = self._next, self._next + 1, None
        self._id = f"{self._of['unit']}/{self._of['request']}/{self._of['call']}/{attempt}"
        self._write({"event": "begin", "id": self._id, **self._of, "attempt": attempt,
                     "began": _now()})
        self._began = time.monotonic()

    @safely
    def reply(self, text: Any) -> None:
        """The raw reply of the attempt that is under way. The text itself is not kept."""
        self._provider = stated(text)

    @safely
    def end(self, error: Optional[BaseException] = None, interrupted: bool = False) -> None:
        """The attempt is over: with an error, by an interruption, or with an answer."""
        seconds = time.monotonic() - self._began
        self._write({
            "event": "end", "id": self._id, "ended": _now(), "seconds": round(seconds, 6),
            "status": "interrupted" if interrupted else "answered" if error is None else "failed",
            "error": None if error is None else type(error).__name__,
            "http status": http_status(error), "attempts allowed": self.attempts,
            "another follows": error is not None and not interrupted and self._next < self.attempts,
            "provider": self._provider})

    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
        if not stat.S_ISREG(os.fstat(self._file).st_mode):
            raise OSError(errno.EINVAL, "no regular file")
        with open(self._file, "rb", closefd=False) as file:
            data = file.read()
        there, _ = _lines(data)
        for line in there:
            if line.get("event") == "begin":
                key = line["unit"], line["request"]
                self._calls[key] = max(line["call"], self._calls.get(key, 0))
        if data and not data.endswith(b"\n"):             # a line that was cut stays as it is
            self._append(b"\n")
        self._write({"event": "opened", "format": FORMAT, "at": _now(),
                     "opening": 1 + sum(line.get("event") == "opened" for line in there),
                     "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

    def _write(self, line: Json) -> None:
        self._append(json.dumps(line, sort_keys=True, separators=(",", ":"), allow_nan=False)
                     .encode("ascii") + b"\n")

    def _append(self, data: bytes) -> None:
        assert self._file is not None
        if os.write(self._file, data) != len(data):
            raise OSError(errno.ENOSPC, "a line was cut")

    def turn_off(self, error: Exception) -> None:
        """Write nothing any more, and say so once."""
        told, self.off = self.off, True
        self.close()
        if not told:
            what = type(error).__name__, errno.errorcode.get(getattr(error, "errno", None) or 0)
            with contextlib.suppress(Exception):
                if sys.stderr is not None:
                    print(f"the diagnostic file of the requests ends here ({' '.join(filter(None, what))}): "
                          f"the live pass goes on without it", file=sys.stderr, flush=True)

    def close(self) -> None:
        self.off, file, self._file = True, self._file, None
        if file is not None:
            with contextlib.suppress(OSError):
                os.close(file)


# ── 3. the binding ──────────────────────────────────────────────────────────────────────────
class _Calls:
    """What DSPy tells of the calls of an LM, also of one that fails or is interrupted. The binding
    copies its LM for each attempt, and the copy has to tell the same diary."""

    def __init__(self, diary: Diary) -> None:
        self._diary = diary

    def __deepcopy__(self, memo: Any) -> "_Calls":
        return self

    def on_lm_start(self, call_id: str, instance: Any, inputs: Any) -> None:
        self._diary.begin()

    def on_lm_end(self, call_id: str, outputs: Any, exception: Optional[Exception] = None) -> None:
        self._diary.end(exception, interrupted=exception is None and outputs is None)


class Observed:
    """A binding that is another one: it passes the arguments, the answer, the exceptions and the
    records of `writer` through as they are. When `writer` has an LM of DSPy (`tests.t9_live`), DSPy
    tells the diary of every attempt and LiteLLM of every raw reply, until this is closed. A
    stand-in without one tells the diary itself (`begin`, `reply`, `end`), or not at all."""

    def __init__(self, writer: Any, diary: Diary) -> None:
        self._writer, self.diary = writer, diary
        self._undo: List[Callable[[], None]] = []
        lm = getattr(writer, "lm", None)
        if lm is not None:
            try:
                self._attach(lm)
            except Exception as error:
                diary.turn_off(error)

    @property
    def records(self) -> List[Any]:
        return self._writer.records                       # type: ignore[no-any-return]

    def complete(self, request: Any, sample: int, /) -> str:
        self.diary.called(request, sample)
        return self._writer.complete(request, sample)     # type: ignore[no-any-return]

    def _attach(self, lm: Any) -> None:
        import litellm                                    # which the writer has loaded, with DSPy
        from litellm.integrations.custom_logger import CustomLogger
        diary = self.diary

        class Replies(CustomLogger):                      # type: ignore[misc]
            def log_post_api_call(self, kwargs: Mapping[str, Any], *_: Any, **__: Any) -> None:
                """`kwargs` has the messages and the key too: nothing but the raw reply is read."""
                diary.reply(kwargs.get("original_response"))
        lists: List[Tuple[List[Any], Any]] = [(litellm.input_callback, Replies()),
                                              (lm.callbacks, _Calls(diary))]
        for listed, observer in lists:
            listed.append(observer)
            self._undo.append(functools.partial(listed.remove, observer))

    def close(self) -> None:
        while self._undo:
            with contextlib.suppress(Exception):
                self._undo.pop()()
        self.diary.close()

    def __enter__(self) -> "Observed":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ── 4. the reader ───────────────────────────────────────────────────────────────────────────
def read(path: Path) -> Json:
    """For a report: the attempts in the order of the file, each with what its two lines say, the
    openings, and the number of lines that were cut. An attempt without its second line has the
    status "interrupted" and no `ended`."""
    lines, cut = _lines(path.read_bytes())
    attempts: Dict[str, Json] = {}
    for line in lines:
        if line.get("event") in ("begin", "end"):
            attempts.setdefault(line["id"], {"ended": None, "status": "interrupted"}).update(
                {k: v for k, v in line.items() if k != "event"})
    return {"attempts": list(attempts.values()), "cut lines": cut,
            "openings": [line for line in lines if line.get("event") == "opened"]}
