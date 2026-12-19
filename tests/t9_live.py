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
- an `Arm` (the diagnostic run `diag2`, ADR T9 Amendment 5; `tests/t9_diagnostic.py` builds them)
  changes one thing: `think` passes `reasoning_effort` on the LM, which LiteLLM 1.80.11 sends to
  Ollama as `think: true`; `module="chain_of_thought"` puts `dspy.ChainOfThought` in place of
  `dspy.Predict` (its inner `Predict` has the extended signature, output `reasoning` before
  `model`, and calls the adapter exactly as `Predict` does); `demo` sets one DSPy demo on both
  predictors with `dspy.LabeledFewShot(k=1)`, which `Predict` hands to the adapter's `format`
  as `demos`. The arm's `render` (request, demos) and `split` (completion) replace the default
  layout and parse; after every call the messages the LM received must equal the arm's
  `expected(request)`. With no arm the writer is the adopted configuration;
- the adopted configuration (ADR T9 Amendment 5, "What follows"): pilot2's prompt, adapter and
  options with thinking switched on for every model (`reasoning_effort` on the LM, as the arm
  `think` of `diag2`); `temperature` is a parameter (0.7; 0 for the one temperature-0 sample);
- LiteLLM's own retries are off (`num_retries=0`, recorded in the options). A transport error
  (an exception from the LM call) is retried here at most twice; every attempt is recorded. An
  empty completion or one cut at the token limit is an answer: recorded, not retried.

Per call the writer keeps: the sha256 of the request key, the kind, the sample, the messages dspy
sent, the raw completion, the answer handed to the core, the length of the thinking text (Ollama's
`thinking`, which LiteLLM returns as `reasoning_content`; it is never part of the answer), the
model, the options, the seconds, the token counts and any error.

Phase T10 (ADR `docs/decisions/T10_REPAIR.md`, decision 5) adds, without changing anything
above, the repair binding:

    ModelHypothesisGenerator     a dspy.Module with two typed signatures, `ProposeModelPatch` and
                                 `ReviseModelPatch`, one `dspy.Predict` each; the instructions are
                                 the request's `instructions`; the one output field `patch` is
                                 the answer as free text
    RepairOneMessageAdapter      `format` rebuilds the repair request from the signature's
                                 instructions and the input fields and returns
                                 `pomdp.repair.repair_messages_of(request)` (ONE user message);
                                 `parse` returns the whole completion as `patch`; it never raises
    LiveRepairWriter             a `pomdp.repair.RepairWriter`: one LLM call per round,
                                 transport retries, layout check and `CallRecord` (kind "repair"
                                 or "repair_revise"); the options are `repair_options()`, T9's
                                 with the adapter `REPAIR_LAYOUT` (`LAYOUTS` is unchanged)
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pomdp.generation import Request, ReviseRequest, WriteRequest, messages_of
from pomdp.repair import AnyRepairRequest, RepairRequest, RepairReviseRequest, repair_messages_of

OLLAMA = "http://localhost:11434"
LIVE_ENV = "MAAOS_LIVE_LM"
TEMPERATURE = 0.7
MAX_TOKENS = 32768               # ADR T9 Amendment 3, item 4 (pilot1 and diag1: 16384)
NUM_CTX = 65536                  # (pilot1 and diag1: 32768)
REASONING_EFFORT = "high"       # thinking on: LiteLLM sends Ollama `think: true`
THINK = True                     # the adopted default (Amendment 5); pilot1, diag1, pilot2: off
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


Messages = List[Dict[str, Any]]


@dataclass(frozen=True)
class Arm:
    """One configuration of the diagnostic run `diag2` (ADR T9 Amendment 5); each field that is
    not its default is the arm's one difference from pilot2."""
    name: str
    think: bool = False
    module: str = "predict"                       # or "chain_of_thought"
    demo_id: Optional[str] = None
    demo: Optional[Dict[str, str]] = None         # {"interface", "description", "model"}
    render: Optional[Callable[[Request, Sequence[Mapping[str, Any]]], Messages]] = None
    split: Optional[Callable[[str], Dict[str, Any]]] = None
    expected: Optional[Callable[[Request], Messages]] = None


MODULES = {"predict": "dspy.Predict", "chain_of_thought": "dspy.ChainOfThought"}


THINKING_ON = f"on: reasoning_effort={REASONING_EFFORT!r}, sent to Ollama as think: true"
THINKING_DEFAULT = "service default"


def _thinks(arm: Optional["Arm"]) -> bool:
    """With no arm, the adopted default; an arm of `diag2` keeps its own setting."""
    return THINK if arm is None else arm.think


def options(layout: str = "one_message", arm: Optional[Arm] = None,
            temperature: float = TEMPERATURE, num_ctx: int = NUM_CTX) -> Dict[str, Any]:
    """The LM options, the same for every model (ADR decision 8, Amendments 3 and 5); the seed
    is the sample. With an arm (`diag2`), also the module and the demo."""
    out = {"temperature": temperature, "max_tokens": MAX_TOKENS, "num_ctx": num_ctx,
           "cache": False, "num_retries": NUM_RETRIES, "transport_retries": TRANSPORT_RETRIES,
           "seed": "the sample number", "adapter": LAYOUTS[layout],
           "thinking": THINKING_ON if _thinks(arm) else THINKING_DEFAULT}
    if arm is not None:
        out.update({"arm": arm.name, "module": MODULES[arm.module], "demo": arm.demo_id})
    return out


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


def _default_render(request: Request, demos: Sequence[Mapping[str, Any]]) -> Messages:
    if demos:
        raise ValueError("the one-message layout has no demos")
    return messages_of(request)


def _default_split(completion: str) -> Dict[str, Any]:
    return {"model": completion}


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
        """`module="predict"` (pilot2) or `"chain_of_thought"` (`diag2` arm `cot`)."""

        def __init__(self, module: str = "predict") -> None:
            super().__init__()
            make = dspy.ChainOfThought if module == "chain_of_thought" else dspy.Predict
            self.write = make(WriteModelStructure)
            self.revise = make(ReviseModelStructure)

        @staticmethod
        def _instruct(module: Any, instructions: str) -> None:
            predict = module.predict if hasattr(module, "predict") else module
            predict.signature = predict.signature.with_instructions(instructions)

        def forward(self, request: Request) -> Any:
            write = request.write if isinstance(request, ReviseRequest) else request
            inputs = {"example_interface": write.example_interface,
                      "example_model": write.example_model,
                      "interface": write.interface, "description": write.description}
            if isinstance(request, ReviseRequest):
                self._instruct(self.revise, write.instructions)
                return self.revise(previous_model=request.previous_answer,
                                   problems=request.problems, **inputs)
            self._instruct(self.write, write.instructions)
            return self.write(**inputs)

    class OneMessageAdapter(dspy.Adapter):
        """`format`: the layout of the request the signature and inputs stand for, nothing else
        (no system message, no field markers): `messages_of` by default, an arm's `render` with
        the demos dspy hands over. `parse`: the whole completion is the field `model` by
        default, or the arm's `split`; it never raises."""

        def __init__(self, render: Optional[Callable[..., Messages]] = None,
                     split: Optional[Callable[[str], Dict[str, Any]]] = None) -> None:
            super().__init__()
            self._render = render or _default_render
            self._split = split or _default_split

        def format(self, signature: Any, demos: List[Any],
                   inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
            shown = [{k: d[k] for k in ("interface", "description", "model")} for d in demos]
            return self._render(_request_of(signature.instructions, inputs), shown)

        def parse(self, signature: Any, completion: str) -> Dict[str, Any]:
            return self._split(completion)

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
    reasoning: Optional[str] = None          # an arm with a reasoning part (`diag2` cot)
    model_line: Optional[bool] = None        # ... and whether its completion had the MODEL line

    def to_json(self) -> Dict[str, Any]:
        out = dict(self.__dict__)
        for key in ("reasoning", "model_line"):     # pilot2's records do not carry them
            if out[key] is None:
                del out[key]
        return out


class LiveWriter:
    """The DSPy writer over a local Ollama daemon (`ollama_chat/<model>`)."""

    def __init__(self, model: str, *, api_base: str = OLLAMA,
                 layout: str = "one_message", arm: Optional[Arm] = None,
                 temperature: float = TEMPERATURE, num_ctx: int = NUM_CTX) -> None:
        dspy = _dspy()
        if layout not in LAYOUTS:
            raise ValueError(f"no layout {layout!r}; known: {sorted(LAYOUTS)}")
        if arm is not None and layout != "one_message":
            raise ValueError("an arm uses the one-message adapter")
        self._dspy = dspy
        self.model = model
        self.layout = layout
        self.arm = arm
        self.temperature = temperature
        self.num_ctx = num_ctx
        extra = {"reasoning_effort": REASONING_EFFORT} if _thinks(arm) else {}
        self.lm = dspy.LM(f"ollama_chat/{model}", api_base=api_base, api_key="ollama",
                          temperature=temperature, max_tokens=MAX_TOKENS, cache=False,
                          num_retries=NUM_RETRIES, num_ctx=num_ctx, **extra)
        classes = _classes(dspy)
        if layout == "chat":
            self.adapter = dspy.ChatAdapter(use_json_adapter_fallback=False)
        elif arm is None:
            self.adapter = classes[3]()
        else:
            self.adapter = classes[3](arm.render, arm.split)
        self.program = classes[2](arm.module if arm is not None else "predict")
        if arm is not None and arm.demo is not None:
            example = dspy.Example(**arm.demo).with_inputs("interface", "description")
            self.program = dspy.LabeledFewShot(k=1).compile(self.program, trainset=[example])
        self.records: List[CallRecord] = []

    def expected(self, request: Request) -> Messages:
        """The messages a call for `request` must send."""
        if self.arm is not None and self.arm.expected is not None:
            return self.arm.expected(request)
        return messages_of(request)

    def messages(self, request: Request) -> List[Dict[str, Any]]:
        """The messages the adapter formats for `request` (no LLM call)."""
        if self.layout == "one_message":
            return self.expected(request)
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
            sample=sample, model=self.model, options=options(self.layout, self.arm, self.temperature, self.num_ctx),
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
            if self.layout == "one_message" and record.messages != self.expected(request):
                raise LayoutMismatch("the messages the LM received are not the layout's")
            record.parse_error = parse_error
            field_value = getattr(prediction, "model", None) if prediction is not None else None
            record.answer = field_value if field_value else record.raw_completion
            if self.arm is not None and self.arm.split is not None:
                parts = self.arm.split(record.raw_completion or "")
                record.answer = parts["model"]
                record.reasoning = parts.get("reasoning")
                record.model_line = parts.get("model_line")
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
            options=dict(options(self.layout, temperature=self.temperature,
                                 num_ctx=self.num_ctx),
                         adapter="none (messages sent as given)"))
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


# ── T10: the repair binding (ADR T10, decision 5) ──────────────────────────────────────────
REPAIR_FIELD_DESCRIPTIONS = {
    "interface": "the INTERFACE of the domain: fixed, no operation can change it",
    "current_model": "the CURRENT MODEL, written from an incomplete description",
    "fit_report": "the FIT REPORT: each parameter and its flags",
    "evidence": "the EVIDENCE: where data recorded in the real environment disagree",
    "history": "the HISTORY of this model's earlier patches and their verdicts (may be empty)",
    "previous_answer": "your previous answer for this request",
    "problems": "the problems a deterministic checker found in your previous answer",
    "patch": 'the JSON object {"diagnosis": [...], "patch": [...]} and nothing else',
}


def _repair_request_of(instructions: str, inputs: Dict[str, Any]) -> AnyRepairRequest:
    """The repair request a signature's instructions and input fields stand for. The arm is not
    part of the messages, so it is not an input; the rebuilt request carries ""."""
    request = RepairRequest(instructions=instructions, interface=inputs["interface"],
                            model=inputs["current_model"], arm="",
                            evidence=inputs["evidence"], fit_report=inputs["fit_report"],
                            history=inputs["history"])
    if "previous_answer" in inputs:
        return RepairReviseRequest(request, inputs["previous_answer"], inputs["problems"])
    return request


def _repair_classes(dspy: Any) -> Tuple[Any, Any, Any, Any]:
    """The two repair signatures, the module and the one-message adapter, on the given dspy."""
    d = REPAIR_FIELD_DESCRIPTIONS

    class ProposeModelPatch(dspy.Signature):
        """(The instructions are set per request: `pomdp.repair.REPAIR_INSTRUCTIONS`.)"""
        interface: str = dspy.InputField(desc=d["interface"])
        current_model: str = dspy.InputField(desc=d["current_model"])
        fit_report: str = dspy.InputField(desc=d["fit_report"])
        evidence: str = dspy.InputField(desc=d["evidence"])
        history: str = dspy.InputField(desc=d["history"])
        patch: str = dspy.OutputField(desc=d["patch"])

    class ReviseModelPatch(dspy.Signature):
        """(The instructions are set per request: `pomdp.repair.REPAIR_INSTRUCTIONS`.)"""
        interface: str = dspy.InputField(desc=d["interface"])
        current_model: str = dspy.InputField(desc=d["current_model"])
        fit_report: str = dspy.InputField(desc=d["fit_report"])
        evidence: str = dspy.InputField(desc=d["evidence"])
        history: str = dspy.InputField(desc=d["history"])
        previous_answer: str = dspy.InputField(desc=d["previous_answer"])
        problems: str = dspy.InputField(desc=d["problems"])
        patch: str = dspy.OutputField(desc=d["patch"])

    class ModelHypothesisGenerator(dspy.Module):
        """Propose a typed patch (`propose`) or revise one (`revise`); one `dspy.Predict`
        each."""

        def __init__(self) -> None:
            super().__init__()
            self.propose = dspy.Predict(ProposeModelPatch)
            self.revise = dspy.Predict(ReviseModelPatch)

        def forward(self, request: AnyRepairRequest) -> Any:
            base = request.request if isinstance(request, RepairReviseRequest) else request
            inputs = {"interface": base.interface, "current_model": base.model,
                      "fit_report": base.fit_report, "evidence": base.evidence,
                      "history": base.history}
            predict = self.revise if isinstance(request, RepairReviseRequest) else self.propose
            predict.signature = predict.signature.with_instructions(base.instructions)
            if isinstance(request, RepairReviseRequest):
                return predict(previous_answer=request.previous_answer,
                               problems=request.problems, **inputs)
            return predict(**inputs)

    class RepairOneMessageAdapter(dspy.Adapter):
        """`format`: `repair_messages_of` of the request the signature and inputs stand for;
        `parse`: the whole completion is the field `patch`; it never raises."""

        def format(self, signature: Any, demos: List[Any],
                   inputs: Dict[str, Any]) -> List[Dict[str, Any]]:
            if demos:
                raise ValueError("the repair layout has no demos")
            return repair_messages_of(_repair_request_of(signature.instructions, inputs))

        def parse(self, signature: Any, completion: str) -> Dict[str, Any]:
            return {"patch": completion}

    return ProposeModelPatch, ReviseModelPatch, ModelHypothesisGenerator, RepairOneMessageAdapter


#: The repair layout (only `LiveRepairWriter` uses it; T9's `LAYOUTS` is unchanged).
REPAIR_LAYOUT = ("RepairOneMessageAdapter (tests/t9_live.py): pomdp.repair.repair_messages_of, "
                 "the whole completion is the answer")


def repair_options(temperature: float = TEMPERATURE, num_ctx: int = NUM_CTX) -> Dict[str, Any]:
    """T9's options (thinking on) with the repair layout."""
    return dict(options(temperature=temperature, num_ctx=num_ctx), adapter=REPAIR_LAYOUT)


class LiveRepairWriter:
    """The DSPy repair writer over a local Ollama daemon (`ollama_chat/<model>`); dspy is
    imported after the opt-in check. Any exception of the call is a transport error (the
    adapter's `parse` never raises)."""

    def __init__(self, model: str, *, api_base: str = OLLAMA, temperature: float = TEMPERATURE,
                 num_ctx: int = NUM_CTX) -> None:
        dspy = _dspy()
        self._dspy = dspy
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.lm = dspy.LM(f"ollama_chat/{model}", api_base=api_base, api_key="ollama",
                          temperature=temperature, max_tokens=MAX_TOKENS, cache=False,
                          num_retries=NUM_RETRIES, num_ctx=num_ctx,
                          reasoning_effort=REASONING_EFFORT)
        classes = _repair_classes(dspy)
        self.adapter = classes[3]()
        self.program = classes[2]()
        self.records: List[CallRecord] = []

    def complete(self, request: AnyRepairRequest, sample: int, /) -> str:
        revise = isinstance(request, RepairReviseRequest)
        record = CallRecord(
            request_sha256=hashlib.sha256(request.key().encode("utf-8")).hexdigest(),
            kind="repair_revise" if revise else "repair", sample=sample, model=self.model,
            options=repair_options(self.temperature, self.num_ctx),
            problems=request.problems if isinstance(request, RepairReviseRequest) else None)
        self.records.append(record)
        for attempt in range(1 + TRANSPORT_RETRIES):
            lm = self.lm.copy(seed=sample)
            start = time.time()
            try:
                with self._dspy.context(lm=lm, adapter=self.adapter):
                    prediction = self.program(request=request)
            except Exception as e:  # transport: the adapter's parse never raises
                record.attempts.append({"attempt": attempt,
                                        "seconds": round(time.time() - start, 2),
                                        "error": f"{type(e).__name__}: {e}"[:1000]})
                record.error = record.attempts[-1]["error"]
                if lm.history:
                    # The LM answered before the exception: not a transport error. The reply
                    # is kept in the record (the whole completion is the answer), then raised.
                    with contextlib.suppress(Exception):     # an unreadable entry: no answer
                        _read_entry(record, lm.history[-1])
                    record.answer = record.raw_completion
                    raise LayoutMismatch(f"the program raised after the LM answered: "
                                         f"{record.error}") from e
                continue
            record.seconds = round(time.time() - start, 2)
            record.attempts.append({"attempt": attempt, "seconds": record.seconds,
                                    "error": None})
            record.error = None
            # The record (raw completion and answer) is filled before any check that can raise,
            # so that a reply is never lost: the harness stores it, then the error is raised.
            entry_error: Optional[str] = None
            if lm.history:
                try:
                    _read_entry(record, lm.history[-1])
                except Exception as e:  # a malformed history entry
                    entry_error = f"{type(e).__name__}: {e}"[:1000]
            field_value = getattr(prediction, "patch", None)
            record.answer = field_value if field_value else record.raw_completion
            if len(lm.history) != 1:
                raise LayoutMismatch(f"{len(lm.history)} LM calls in one round")
            if entry_error is not None:
                raise LayoutMismatch(f"the LM history entry cannot be read: {entry_error}")
            if record.messages != repair_messages_of(request):
                raise LayoutMismatch("the messages the LM received are not "
                                     "repair_messages_of(request)")
            return record.answer
        raise TransportError(record)


def build_repair_writer(model: str, *, api_base: str = OLLAMA,
                        temperature: float = TEMPERATURE,
                        num_ctx: int = NUM_CTX) -> LiveRepairWriter:
    """The live repair writer. Raises `LiveDisabled` before importing dspy unless
    MAAOS_LIVE_LM=1."""
    _require_opt_in()
    return LiveRepairWriter(model, api_base=api_base, temperature=temperature, num_ctx=num_ctx)


def build_writer(model: str, *, api_base: str = OLLAMA,
                 layout: str = "one_message", arm: Optional[Arm] = None,
                 temperature: float = TEMPERATURE, num_ctx: int = NUM_CTX) -> LiveWriter:
    """The live writer. Raises `LiveDisabled` before importing dspy unless MAAOS_LIVE_LM=1."""
    _require_opt_in()
    return LiveWriter(model, api_base=api_base, layout=layout, arm=arm,
                      temperature=temperature, num_ctx=num_ctx)


def versions() -> Dict[str, str]:
    """dspy's and the Ollama daemon's versions (opt-in: imports dspy, asks the daemon)."""
    dspy = _dspy()
    import urllib.request
    with urllib.request.urlopen(f"{OLLAMA}/api/version", timeout=10) as resp:
        ollama = json.load(resp).get("version", "")
    return {"dspy": str(dspy.__version__), "ollama": str(ollama)}


__all__ = ["Arm", "CallRecord", "LAYOUTS", "MODULES", "LayoutMismatch", "LiveDisabled", "LiveWriter", "OLLAMA",
           "TransportError",
           "WriteRequest", "build_writer", "options", "versions",
           "LiveRepairWriter", "REPAIR_FIELD_DESCRIPTIONS", "REPAIR_LAYOUT", "build_repair_writer",
           "repair_options"]
