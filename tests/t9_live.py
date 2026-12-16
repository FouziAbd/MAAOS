"""Phase T9: the opt-in DSPy writer for model generation (not a test module).

ADR `docs/decisions/T9_GENERATION.md`, decisions 3 and 8. OPT-IN: building a writer needs
`MAAOS_LIVE_LM=1` and a local Ollama daemon. dspy is imported lazily, inside the functions that
need it and after the opt-in check, so importing this module never needs the framework and the
default suite never loads it. This is the only file of `tests/` with a dspy import; the AST guard
of `tests/test_p3_nl.py` exempts it, and `tests/test_t9_pilot.py` pins that the import is not at
module scope.

    ModelStructureGenerator      a dspy.Module with two typed signatures, `WriteModelStructure` and
                                 `ReviseModelStructure`, one `dspy.Predict` each; the signature's
                                 instructions are the request's `instructions` (prompt part 1);
                                 the other parts are input fields; the one output field `model`
                                 is the model as free text
    OneMessageAdapter            the layout of ADR T9 Amendment 3: `format` rebuilds the request
                                 from the signature's instructions and the input fields and
                                 returns `pomdp.generation.messages_of(request)` (one user message;
                                 a revise request adds the previous answer and the problems);
                                 `parse` returns the WHOLE completion as the field `model`
    LiveWriter                   a `pomdp.generation.ModelWriter`: one LLM call per round

One LLM call per round (dspy 3.1.0, read in the source):

- `dspy.Predict.forward` calls the adapter once (`dspy/predict/predict.py`);
- `Adapter.__call__` (`dspy/adapters/base.py`) runs `_call_preprocess` (it changes the signature
  only for native function calling, off by default, or for native response types such as
  `Citations`, which the str field `model` is not), then `format` once, then the LM once with the
  formatted messages as they are, then `_call_postprocess`, which calls `parse` (an empty
  completion gives `model = None`, and the raw completion is then the answer). `parse` never
  raises, so there is no fallback call and nothing is added to the messages;
- after every call the writer checks that the messages the LM received (its history entry) equal
  `messages_of(request)` and raises `LayoutMismatch` if they do not;
- the layout of `pilot1` (`dspy.ChatAdapter(use_json_adapter_fallback=False)`, DSPy's field
  markers) stays available as `layout="chat"`, the record of how `diag1`'s `compact` arm was made;
- LiteLLM's own retries are off (`num_retries=0`, recorded in the options). A transport error
  (an exception from the LM call) is retried here at most twice; every attempt is recorded. An
  empty completion or one cut at the token limit is an answer: recorded, not retried.

Per call the writer keeps: the sha256 of the request key, the kind, the sample, the messages dspy
sent, the raw completion, the answer handed to the core, the length of the thinking text (Ollama's
`thinking`, which LiteLLM returns as `reasoning_content`; it is never part of the answer), the
model, the options, the seconds, the token counts and any error.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from pomdp.generation import Request, ReviseRequest, WriteRequest, messages_of

OLLAMA = "http://localhost:11434"
LIVE_ENV = "MAAOS_LIVE_LM"
TEMPERATURE = 0.7
MAX_TOKENS = 32768               # ADR T9 Amendment 3, item 4 (pilot1 and diag1: 16384)
NUM_CTX = 65536                  # (pilot1 and diag1: 32768)
NUM_RETRIES = 0                  # LiteLLM's retries: off; transport retries are done here
TRANSPORT_RETRIES = 2            # at most two more attempts after a transport error

FIELD_DESCRIPTIONS = {
    "example_interface": "the INTERFACE of the example (a different domain)",
    "example_model": "the model of the example, written for its INTERFACE",
    "interface": "the INTERFACE of the target domain: copy its fields unchanged",
    "description": "the ENVIRONMENT DESCRIPTION of the target domain",
    "previous_model": "your previous answer for this ENVIRONMENT DESCRIPTION and INTERFACE",
    "problems": "the problems a deterministic checker found in your previous answer",
    "model": 'the complete JSON object {"domain": {...}, "problem": {...}} and nothing else',
}


class LiveDisabled(RuntimeError):
    """The live writer was requested without the opt-in."""


#: The adapters by layout name.
LAYOUTS = {"one_message": "OneMessageAdapter (tests/t9_live.py): pomdp.generation.messages_of, "
                          "the whole completion is the answer",
           "chat": "ChatAdapter(use_json_adapter_fallback=False)"}


class LayoutMismatch(AssertionError):
    """The messages the LM received are not `messages_of(request)`."""


def options(layout: str = "one_message") -> Dict[str, Any]:
    """The LM options, the same for every model (ADR decision 8, Amendment 3); the seed is the
    sample."""
    return {"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "num_ctx": NUM_CTX,
            "cache": False, "num_retries": NUM_RETRIES, "transport_retries": TRANSPORT_RETRIES,
            "seed": "the sample number", "adapter": LAYOUTS[layout],
            "thinking": "service default"}


def _require_opt_in() -> None:
    if os.environ.get(LIVE_ENV) != "1":
        raise LiveDisabled(f"the live DSPy writer is opt-in: set {LIVE_ENV}=1 (with a local Ollama "
                           f"daemon at {OLLAMA})")


def _dspy() -> Any:
    _require_opt_in()
    import dspy
    return dspy


def _request_of(instructions: str, inputs: Dict[str, Any]) -> Request:
    """The request a signature's instructions and input fields stand for."""
    write = WriteRequest(instructions=instructions,
                         example_interface=inputs["example_interface"],
                         example_model=inputs["example_model"],
                         interface=inputs["interface"], description=inputs["description"])
    if "previous_model" in inputs:
        return ReviseRequest(write, inputs["previous_model"], inputs["problems"])
    return write


def _classes(dspy: Any) -> Tuple[Any, Any, Any, Any]:
    """The two signatures, the module and the one-message adapter, built on the given dspy."""
    d = FIELD_DESCRIPTIONS

    class WriteModelStructure(dspy.Signature):
        """(The instructions are set per request: prompt part 1.)"""
        example_interface: str = dspy.InputField(desc=d["example_interface"])
        example_model: str = dspy.InputField(desc=d["example_model"])
        interface: str = dspy.InputField(desc=d["interface"])
        description: str = dspy.InputField(desc=d["description"])
        model: str = dspy.OutputField(desc=d["model"])

    class ReviseModelStructure(dspy.Signature):
        """(The instructions are set per request: prompt part 1.)"""
        example_interface: str = dspy.InputField(desc=d["example_interface"])
        example_model: str = dspy.InputField(desc=d["example_model"])
        interface: str = dspy.InputField(desc=d["interface"])
        description: str = dspy.InputField(desc=d["description"])
        previous_model: str = dspy.InputField(desc=d["previous_model"])
        problems: str = dspy.InputField(desc=d["problems"])
        model: str = dspy.OutputField(desc=d["model"])

    class ModelStructureGenerator(dspy.Module):
        def __init__(self) -> None:
            super().__init__()
            self.write = dspy.Predict(WriteModelStructure)
            self.revise = dspy.Predict(ReviseModelStructure)

        def forward(self, request: Request) -> Any:
            write = request.write if isinstance(request, ReviseRequest) else request
            inputs = {"example_interface": write.example_interface,
                      "example_model": write.example_model,
                      "interface": write.interface, "description": write.description}
            if isinstance(request, ReviseRequest):
                self.revise.signature = ReviseModelStructure.with_instructions(write.instructions)
                return self.revise(previous_model=request.previous_answer,
                                   problems=request.problems, **inputs)
            self.write.signature = WriteModelStructure.with_instructions(write.instructions)
            return self.write(**inputs)

    class OneMessageAdapter(dspy.Adapter):
        """`format`: `messages_of` of the request the signature and inputs stand for, nothing
        else (no system message, no field markers, no demos). `parse`: the whole completion is
        the field `model`; it never raises."""

        def format(self, signature: Any, demos: List[Dict[str, Any]],
                   inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
            if demos:
                raise ValueError("the one-message layout has no demos")
            return messages_of(_request_of(signature.instructions, inputs))

        def parse(self, signature: Any, completion: str) -> Dict[str, Any]:
            return {"model": completion}

    return WriteModelStructure, ReviseModelStructure, ModelStructureGenerator, OneMessageAdapter


@dataclass
class CallRecord:
    """One call of the writer (one round), as stored."""
    request_sha256: str
    kind: str
    sample: int
    model: str
    options: Dict[str, Any]
    problems: Optional[str] = None           # a revise request's problems text
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    messages: Optional[List[Dict[str, Any]]] = None
    raw_completion: Optional[str] = None
    answer: Optional[str] = None
    thinking_chars: Optional[int] = None
    finish_reason: Optional[str] = None
    cut: Optional[bool] = None
    seconds: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    parse_error: Optional[str] = None
    error: Optional[str] = None

    def to_json(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class LiveWriter:
    """The DSPy writer over a local Ollama daemon (`ollama_chat/<model>`)."""

    def __init__(self, model: str, *, api_base: str = OLLAMA,
                 layout: str = "one_message") -> None:
        dspy = _dspy()
        if layout not in LAYOUTS:
            raise ValueError(f"no layout {layout!r}; known: {sorted(LAYOUTS)}")
        self._dspy = dspy
        self.model = model
        self.layout = layout
        self.lm = dspy.LM(f"ollama_chat/{model}", api_base=api_base, api_key="ollama",
                          temperature=TEMPERATURE, max_tokens=MAX_TOKENS, cache=False,
                          num_retries=NUM_RETRIES, num_ctx=NUM_CTX)
        classes = _classes(dspy)
        self.adapter = (classes[3]() if layout == "one_message"
                        else dspy.ChatAdapter(use_json_adapter_fallback=False))
        self.program = classes[2]()
        self.records: List[CallRecord] = []

    def messages(self, request: Request) -> List[Dict[str, Any]]:
        """The messages the adapter formats for `request` (no LLM call)."""
        if self.layout == "one_message":
            return messages_of(request)
        write_sig, revise_sig, _, _ = _classes(self._dspy)
        write = request.write if isinstance(request, ReviseRequest) else request
        inputs: Dict[str, Any] = {"example_interface": write.example_interface,
                                  "example_model": write.example_model,
                                  "interface": write.interface, "description": write.description}
        if isinstance(request, ReviseRequest):
            sig = revise_sig.with_instructions(write.instructions)
            inputs.update(previous_model=request.previous_answer, problems=request.problems)
        else:
            sig = write_sig.with_instructions(write.instructions)
        return list(self.adapter.format(sig, [], inputs))

    def complete(self, request: Request, sample: int, /) -> str:
        record = CallRecord(
            request_sha256=hashlib.sha256(request.key().encode("utf-8")).hexdigest(),
            kind="revise" if isinstance(request, ReviseRequest) else "write",
            sample=sample, model=self.model, options=options(self.layout),
            problems=request.problems if isinstance(request, ReviseRequest) else None)
        self.records.append(record)
        from dspy.utils.exceptions import AdapterParseError
        for attempt in range(1 + TRANSPORT_RETRIES):
            lm = self.lm.copy(seed=sample)
            start = time.time()
            prediction = None
            try:
                with self._dspy.context(lm=lm, adapter=self.adapter):
                    prediction = self.program(request=request)
                parse_error = None
            except AdapterParseError as e:
                parse_error = repr(e)[:500]
            except Exception as e:  # transport: an exception from the LM call
                seconds = round(time.time() - start, 2)
                record.attempts.append({"attempt": attempt, "seconds": seconds,
                                        "error": f"{type(e).__name__}: {e}"[:1000]})
                record.error = record.attempts[-1]["error"]
                continue
            record.seconds = round(time.time() - start, 2)
            record.attempts.append({"attempt": attempt, "seconds": record.seconds,
                                    "error": None})
            record.error = None
            if len(lm.history) != 1:
                raise LayoutMismatch(f"{len(lm.history)} LM calls in one round")
            _read_entry(record, lm.history[-1])
            if self.layout == "one_message" and record.messages != messages_of(request):
                raise LayoutMismatch("the messages the LM received are not messages_of(request)")
            record.parse_error = parse_error
            field_value = getattr(prediction, "model", None) if prediction is not None else None
            record.answer = field_value if field_value else record.raw_completion
            return record.answer
        raise TransportError(record)

    def complete_messages(self, messages: List[Dict[str, Any]], sample: int) -> CallRecord:
        """One call of the same LM with the given messages and no adapter (the T9 diagnostic,
        `tests/t9_diagnostic.py`). The answer is the raw completion. Transport errors are
        retried as in `complete`; when every attempt fails, `TransportError` is raised."""
        record = CallRecord(
            request_sha256=hashlib.sha256(json.dumps(messages, sort_keys=True).encode(
                "utf-8")).hexdigest(),
            kind="messages", sample=sample, model=self.model,
            options=dict(options(self.layout), adapter="none (messages sent as given)"))
        self.records.append(record)
        for attempt in range(1 + TRANSPORT_RETRIES):
            lm = self.lm.copy(seed=sample)
            start = time.time()
            try:
                lm(messages=messages)
            except Exception as e:  # transport: an exception from the LM call
                record.attempts.append({"attempt": attempt,
                                        "seconds": round(time.time() - start, 2),
                                        "error": f"{type(e).__name__}: {e}"[:1000]})
                record.error = record.attempts[-1]["error"]
                continue
            record.seconds = round(time.time() - start, 2)
            record.attempts.append({"attempt": attempt, "seconds": record.seconds,
                                    "error": None})
            record.error = None
            _read_entry(record, lm.history[-1])
            record.answer = record.raw_completion
            return record
        raise TransportError(record)


def _read_entry(record: CallRecord, entry: Dict[str, Any]) -> None:
    """Fill a record from one dspy LM history entry."""
    output = entry["outputs"][0]
    text = output.get("text") if isinstance(output, dict) else output
    thinking = output.get("reasoning_content") if isinstance(output, dict) else None
    record.messages = entry["messages"]
    record.raw_completion = text or ""
    record.thinking_chars = len(thinking) if thinking else 0
    usage = entry.get("usage") or {}
    record.prompt_tokens = usage.get("prompt_tokens")
    record.completion_tokens = usage.get("completion_tokens")
    choices = getattr(entry.get("response"), "choices", None) or []
    record.finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
    # LiteLLM reports "stop" for every non-streamed Ollama reply, so a cut is read from the
    # token count: Ollama's eval_count counts thinking and answer tokens.
    record.cut = (record.finish_reason == "length"
                  or (record.completion_tokens or 0) >= MAX_TOKENS)


class TransportError(RuntimeError):
    """Every attempt of one call failed at the transport level."""

    def __init__(self, record: CallRecord) -> None:
        super().__init__(f"{record.model} sample {record.sample} {record.kind}: "
                         f"{len(record.attempts)} attempts failed; last: {record.error}")
        self.record = record


def build_writer(model: str, *, api_base: str = OLLAMA,
                 layout: str = "one_message") -> LiveWriter:
    """The live writer. Raises `LiveDisabled` before importing dspy unless MAAOS_LIVE_LM=1."""
    _require_opt_in()
    return LiveWriter(model, api_base=api_base, layout=layout)


def versions() -> Dict[str, str]:
    """dspy's and the Ollama daemon's versions (opt-in: imports dspy, asks the daemon)."""
    dspy = _dspy()
    import urllib.request
    with urllib.request.urlopen(f"{OLLAMA}/api/version", timeout=10) as resp:
        ollama = json.load(resp).get("version", "")
    return {"dspy": str(dspy.__version__), "ollama": str(ollama)}


__all__ = ["CallRecord", "LAYOUTS", "LayoutMismatch", "LiveDisabled", "LiveWriter", "OLLAMA",
           "TransportError",
           "WriteRequest", "build_writer", "options", "versions"]
