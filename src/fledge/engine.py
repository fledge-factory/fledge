"""Runs workflow functions by replay.

A workflow function is called from the top every time its run can advance.
Each step or wait it calls is looked up in the run's journal by its branch
and its position within the branch: a call with a recorded result returns it,
and the first call of a branch without one suspends that branch by raising
through it. A workflow that does not call `parallel` has one branch. Nothing
of a suspended run is kept in memory.
"""

import importlib
import inspect
import logging
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import FunctionType
from typing import Concatenate, Literal, Protocol, overload
from uuid import UUID

from pydantic import JsonValue, TypeAdapter

from fledge.core import NO_SANDBOX, PullRequestState, Run, Sandbox, StepContext
from fledge.triggers import TriggerSpec

logger = logging.getLogger(__name__)

CallKind = Literal["step", "wait"]

WaitPoll = Callable[
    [
        datetime,
        Callable[[datetime], None],
        Callable[[str, PullRequestState, str], None],
    ],
    JsonValue,
]
"""Evaluates a wait once, given when the wait began, what to call with the time
the run's pull request merged, and what to call with a pull request's URL and
state, if the wait finds those out."""


class StepFailed(Exception):  # noqa: N818 - named for what a workflow author catches
    """A step raised in its container, timed out, or its container died."""


class NondeterminismError(Exception):
    """A replay reached a different call than the one recorded at that position."""


class RunStopped(BaseException):
    """Ends the run as cancelled.

    A BaseException so that `except Exception` in a workflow cannot swallow it.
    """


@dataclass(frozen=True)
class Workflow:
    name: str
    trigger: TriggerSpec
    fn: Callable[[Run], None]


class JournalEntry(Protocol):
    """One recorded call of a run, as the engine reads it from the journal."""

    @property
    def id(self) -> UUID: ...

    @property
    def branch(self) -> str:
        """Which branch of the run made the call. See `PendingCall.branch`."""
        ...

    @property
    def position(self) -> int: ...

    @property
    def function(self) -> str: ...

    @property
    def status(self) -> str:
        """`running`, `succeeded`, `failed` or `cancelled`."""
        ...

    @property
    def result(self) -> JsonValue: ...

    @property
    def error(self) -> str | None: ...

    @property
    def started_at(self) -> datetime: ...

    @property
    def finished_at(self) -> datetime | None: ...


@dataclass(frozen=True)
class PendingCall:
    """A call a suspended run is waiting on."""

    position: int
    kind: CallKind
    name: str
    function: str
    args: dict[str, JsonValue]
    sandbox: Sandbox
    entry: JournalEntry | None
    """The journal row if the call has already been started."""
    poll: WaitPoll | None
    """For a wait: evaluates it once. None means it is still pending."""
    poll_interval: timedelta | None = None
    """For a wait: how often to poll it, if not the control plane's interval."""
    handles: Sequence[str] = ()
    """For a wait: the handles of the session waiting, whose guidance answers it."""
    branch: str = ""
    """Which branch of the run makes the call; `position` counts within it.

    Empty for the workflow function itself. Branch `i` of a `parallel` call at
    position `p` is `p.i`, after its own branch's name and a `/` if that is
    not empty: `2.0/1.1` is branch 1 of the `parallel` at position 1 of branch
    0 of the `parallel` at position 2 of the workflow function.
    """
    stage: str = ""
    """The innermost `stage` the call was made in, or empty."""


class _Suspend(BaseException):
    def __init__(self, calls: Sequence[PendingCall]) -> None:
        super().__init__()
        self.calls = calls


@dataclass(frozen=True)
class Succeeded:
    pass


@dataclass(frozen=True)
class Failed:
    error: str


@dataclass(frozen=True)
class Cancelled:
    pass


@dataclass(frozen=True)
class Suspended:
    calls: tuple[PendingCall, ...]
    """The call each suspended branch is waiting on."""

    @property
    def call(self) -> PendingCall:
        """The pending call of a run that is waiting on exactly one."""
        (call,) = self.calls
        return call


Outcome = Succeeded | Failed | Cancelled | Suspended


@dataclass
class _Replay:
    """Where one branch of a run has got to."""

    run: Run
    journal: Mapping[tuple[str, int], JournalEntry]
    clock: datetime
    branch: str = ""
    cursor: int = 0
    handles: Sequence[str] = ()
    stage: str = ""


_current: ContextVar[_Replay] = ContextVar("fledge_replay")


def _state() -> _Replay:
    state = _current.get(None)
    if state is None:
        raise RuntimeError("steps, agents and checks can only be called in a workflow")
    return state


def replay(
    workflow: Workflow,
    run: Run,
    started_at: datetime,
    journal: Sequence[JournalEntry],
) -> Outcome:
    """Call the workflow function against the journal, in whatever order it is."""
    entries = {(entry.branch, entry.position): entry for entry in journal}
    token = _current.set(_Replay(run, entries, started_at))
    try:
        workflow.fn(run)
    except _Suspend as suspend:
        return Suspended(tuple(suspend.calls))
    except RunStopped:
        return Cancelled()
    except Exception as err:
        # Workflow code failing is an outcome of the run, not of the engine.
        logger.exception("workflow %s failed in run %s", workflow.name, run.id)
        return Failed(f"{type(err).__name__}: {err}")
    finally:
        _current.reset(token)
    return Succeeded()


def current_run() -> Run:
    return _state().run


def clock() -> datetime:
    """When the latest call the current branch has passed finished.

    A branch that has passed no call has the clock of the code that called
    `parallel`, and the workflow function starts with the time the run started.
    Workflow code must not read the real clock; this is the same on every replay.
    """
    return _state().clock


def record(  # noqa: PLR0913 - one argument per journal column
    kind: CallKind,
    name: str,
    function: str,
    args: dict[str, JsonValue],
    *,
    sandbox: Sandbox = NO_SANDBOX,
    poll: WaitPoll | None = None,
    poll_interval: timedelta | None = None,
) -> JsonValue:
    """The recorded result of the branch's next call, or suspend the branch on it."""
    state = _state()
    position = state.cursor
    state.cursor += 1
    entry = state.journal.get((state.branch, position))
    if entry is not None:
        if entry.function != function:
            raise NondeterminismError(
                f"call {_call_ref(state.branch, position)} was recorded as "
                f"{entry.function} but the workflow "
                f"now calls {function}; workflow code must be deterministic"
            )
        if entry.finished_at is not None:
            state.clock = entry.finished_at
        if entry.status == "succeeded":
            return entry.result
        if entry.status == "failed":
            raise StepFailed(entry.error or f"{name} failed")
    raise _Suspend(
        [
            PendingCall(
                position,
                kind,
                name,
                function,
                args,
                sandbox,
                entry,
                poll,
                poll_interval,
                state.handles,
                state.branch,
                state.stage,
            )
        ]
    )


def _call_ref(branch: str, position: int) -> str:
    return f"{branch}/{position}" if branch else str(position)


@overload
def parallel[A](a: Callable[[], A], /) -> tuple[A]: ...


@overload
def parallel[A, B](a: Callable[[], A], b: Callable[[], B], /) -> tuple[A, B]: ...


@overload
def parallel[A, B, C](
    a: Callable[[], A], b: Callable[[], B], c: Callable[[], C], /
) -> tuple[A, B, C]: ...


@overload
def parallel[A, B, C, D](
    a: Callable[[], A], b: Callable[[], B], c: Callable[[], C], d: Callable[[], D], /
) -> tuple[A, B, C, D]: ...


@overload
def parallel[T](*branches: Callable[[], T]) -> tuple[T, ...]: ...


def parallel(*branches: Callable[[], object]) -> tuple[object, ...]:
    """Run each branch as far as its recorded calls allow, and return what the
    branches returned, in argument order, once every branch has returned.

    A branch is workflow code: it may call steps, waits and `parallel`. The
    control plane has the pending steps of all branches running in containers
    at the same time.

    If a branch raises, `parallel` raises that exception without waiting for
    the other branches, and the control plane stops their running calls. If
    several branches have raised, it is the one whose `clock()` was earliest
    when it raised, and the earliest argument among equals.
    """
    state = _state()
    position = state.cursor
    state.cursor += 1
    prefix = f"{state.branch}/" if state.branch else ""
    results: list[object] = []
    pending: list[PendingCall] = []
    raised: list[tuple[datetime, BaseException]] = []
    clock = state.clock
    for index, branch in enumerate(branches):
        child = _Replay(
            state.run,
            state.journal,
            state.clock,
            branch=f"{prefix}{position}.{index}",
            handles=state.handles,
            stage=state.stage,
        )
        token = _current.set(child)
        try:
            results.append(branch())
        except _Suspend as suspend:
            pending.extend(suspend.calls)
        except (Exception, RunStopped) as err:  # noqa: BLE001 - not swallowed: one of the caught exceptions is raised below
            # Raised below, once every branch has been replayed: which branch's
            # exception `parallel` raises must not depend on argument order
            # alone, or it could change between replays as later branches fail.
            raised.append((child.clock, err))
        finally:
            _current.reset(token)
        clock = max(clock, child.clock)
    if raised:
        at, err = min(raised, key=lambda pair: pair[0])
        state.clock = max(state.clock, at)
        raise err
    if pending:
        raise _Suspend(pending)
    state.clock = clock
    return tuple(results)


@contextmanager
def answered_by(handles: Sequence[str]) -> Generator[None]:
    """Within the block, a wait is also answered by guidance on `handles`."""
    state = _state()
    previous = state.handles
    state.handles = handles
    try:
        yield
    finally:
        state.handles = previous


@contextmanager
def stage(name: str) -> Generator[None]:
    """Within the block, calls belong to the stage `name`, which the run page groups
    them under. A nested stage replaces the outer one."""
    state = _state()
    previous = state.stage
    state.stage = name
    try:
        yield
    finally:
        state.stage = previous


def named(obj: Callable[..., object]) -> FunctionType | type:
    """The function or class itself, which is what has a `__name__`."""
    if not isinstance(obj, FunctionType | type):
        raise TypeError(f"{obj!r} must be a function or a class")
    return obj


def ref(obj: Callable[..., object]) -> str:
    """Where a module-level function or class can be imported from."""
    obj = named(obj)
    if "<locals>" in obj.__qualname__:
        raise TypeError(
            f"{obj.__qualname__} must be defined at module level, so that a "
            "step container can import it"
        )
    return f"{obj.__module__}:{obj.__qualname__}"


def resolve(reference: str) -> object:
    module_name, _, qualname = reference.partition(":")
    obj: object = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def resolve_type(reference: str) -> type:
    obj = resolve(reference)
    if not isinstance(obj, type):
        raise TypeError(f"{reference} is not a class")
    return obj


def dump_args(
    fn: Callable[..., object], args: tuple[object, ...], kwargs: Mapping[str, object]
) -> dict[str, JsonValue]:
    """The call's arguments after `fn`'s context parameter, as JSON by name."""
    signature = inspect.signature(fn, eval_str=True)
    bound = signature.bind(None, *args, **kwargs)
    bound.apply_defaults()
    context, *names = bound.arguments
    del context
    dumped: dict[str, JsonValue] = {}
    for name in names:
        adapter: TypeAdapter[object] = TypeAdapter(
            signature.parameters[name].annotation
        )
        dumped[name] = adapter.dump_python(bound.arguments[name], mode="json")
    return dumped


def check_signature(fn: Callable[..., object]) -> None:
    name = named(fn).__qualname__
    signature = inspect.signature(fn, eval_str=True)
    context, *parameters = signature.parameters.values()
    del context
    for parameter in parameters:
        if parameter.kind in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}:
            raise TypeError(f"{name} cannot take *args or **kwargs")
        if parameter.annotation is parameter.empty:
            raise TypeError(
                f"{name} parameter {parameter.name!r} needs a type annotation"
            )
    if signature.return_annotation is signature.empty:
        raise TypeError(f"{name} needs a return annotation")


@dataclass(frozen=True)
class Step[**P, R]:
    """A function that runs in its own container when a workflow calls it."""

    fn: Callable[Concatenate[StepContext, P], R]
    sandbox: Sandbox = NO_SANDBOX

    def __post_init__(self) -> None:
        ref(self.fn)
        check_signature(self.fn)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.call_as(named(self.fn).__name__, self.sandbox, *args, **kwargs)

    def call_as(
        self, name: str, sandbox: Sandbox, /, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        """Call the step under another display name and sandbox."""
        result = record(
            "step",
            name,
            ref(self.fn),
            dump_args(self.fn, args, kwargs),
            sandbox=sandbox,
        )
        return self._result_adapter().validate_python(result)

    def execute(self, ctx: StepContext, args: dict[str, JsonValue]) -> JsonValue:
        """Run the function in this process, from and to the journal's JSON."""
        signature = inspect.signature(self.fn, eval_str=True)
        kwargs = {
            name: TypeAdapter(signature.parameters[name].annotation).validate_python(
                value
            )
            for name, value in args.items()
        }
        result = self.fn(ctx, **kwargs)  # type: ignore[call-arg]  # kwargs are built from the signature at run time, which P cannot express
        dumped: JsonValue = self._result_adapter().dump_python(result, mode="json")
        return dumped

    def _result_adapter(self) -> TypeAdapter[R]:
        signature = inspect.signature(self.fn, eval_str=True)
        return TypeAdapter(signature.return_annotation)


def resolve_step(reference: str) -> Step[..., object]:
    obj = resolve(reference)
    # A @check is called to build a check, and carries its step.
    candidate = getattr(obj, "step", obj)
    if not isinstance(candidate, Step):
        raise TypeError(f"{reference} is not a step")
    return candidate


@overload
def step[**P, R](fn: Callable[Concatenate[StepContext, P], R], /) -> Step[P, R]: ...


@overload
def step[**P, R](
    *, sandbox: Sandbox
) -> Callable[[Callable[Concatenate[StepContext, P], R]], Step[P, R]]: ...


def step[**P, R](
    fn: Callable[Concatenate[StepContext, P], R] | None = None,
    /,
    *,
    sandbox: Sandbox = NO_SANDBOX,
) -> Step[P, R] | Callable[[Callable[Concatenate[StepContext, P], R]], Step[P, R]]:
    """Make a function a step: `@step` or `@step(sandbox=...)`.

    The function takes a StepContext first. A workflow calls it without one.
    """
    if fn is not None:
        return Step(fn)
    return lambda decorated: Step(decorated, sandbox)


def workflow(*, trigger: TriggerSpec) -> Callable[[Callable[[Run], None]], Workflow]:
    """Make a function a workflow, named after the function."""
    return lambda fn: Workflow(name=named(fn).__name__, trigger=trigger, fn=fn)
