"""Checks, and the `until` gate that loops on their feedback."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Annotated, Concatenate, Literal, Protocol, overload

from pydantic import Field, JsonValue, TypeAdapter

from fledge import engine
from fledge.core import NO_SANDBOX, PullRequestState, Run, Sandbox, StepContext
from fledge.engine import RunStopped, Step
from fledge.handles import Event


@dataclass(frozen=True)
class FeedbackItem:
    author: str
    body: str
    handle: str | None = None
    """The key of the handle it came from, if a reply can be posted there."""
    sender: str | None = None
    """The name of the session that wrote it, if one of Fledge's agents did."""


# The `kind` fields let a verdict be told apart once it is stored as JSON.
@dataclass(frozen=True)
class Passed:
    kind: Literal["passed"] = "passed"


@dataclass(frozen=True)
class Feedback:
    items: Sequence[FeedbackItem]
    kind: Literal["feedback"] = "feedback"
    keep_since: bool = False
    """Set when the wait was answered without being run, so the loop looks from
    where it did before: what the wait would have reported is still to come."""


@dataclass(frozen=True)
class Pending:
    kind: Literal["pending"] = "pending"


@dataclass(frozen=True)
class Stopped:
    kind: Literal["stopped"] = "stopped"


type Source = Callable[[datetime], Sequence[FeedbackItem]]
"""Reports what was said after the given time. Called by the control plane
while it polls, so it may do I/O."""


def _heard(sources: Sequence[Source], since: datetime) -> list[FeedbackItem]:
    return [item for source in sources for item in source(since)]


Verdict = Passed | Feedback | Pending | Stopped
Settled = Passed | Feedback | Stopped

_SETTLED: TypeAdapter[Settled] = TypeAdapter(
    Annotated[Settled, Field(discriminator="kind")]
)


class RoundsExhausted(Exception):  # noqa: N818 - named for what a workflow author catches
    """A check still had feedback after the last round `until` allows."""


class Check(Protocol):
    def evaluate(self, since: datetime) -> Settled:
        """Evaluate once, from a workflow. `since` is when the surrounding
        `until` loop last received feedback, or when it started."""
        ...


def until(check: Check, *, max_rounds: int) -> Iterator[Feedback]:
    """Yield the check's feedback until it passes.

    Raises RoundsExhausted if it still has feedback after `max_rounds` rounds,
    and RunStopped if the check says the run should stop.
    """
    since = engine.clock()
    rounds = 0
    while True:
        verdict = check.evaluate(since)
        if isinstance(verdict, Passed):
            return
        if isinstance(verdict, Stopped):
            raise RunStopped
        if rounds == max_rounds:
            raise RoundsExhausted(f"still not passing after {max_rounds} rounds")
        rounds += 1
        if not verdict.keep_since:
            since = engine.clock()
        yield verdict


def render_feedback(feedback: Feedback) -> str:
    """Feedback as a prompt for an agent."""
    findings = "\n\n".join(
        f"From {item.author}:\n{item.body}" for item in feedback.items
    )
    return "Address these findings, then summarise what you did.\n\n" + findings


def inbox_verdict(events: Sequence[Event], polled: JsonValue = None) -> JsonValue:
    """What a wait records when a person sent guidance while the run was in it.

    With no `polled` result the wait was not run, so that one that acts when
    polled does not act before the agent has seen the guidance. Whatever the
    poll found is answered with the guidance, which the loop must act on before
    the wait may pass. A stop is not overridden.

    Unless feedback from the poll comes with it, the loop keeps its `since`:
    what the wait would have reported is still to come."""
    items = [
        FeedbackItem("a person overseeing this work", event.body, event.handle)
        for event in events
    ]
    settled = None if polled is None else _SETTLED.validate_python(polled)
    if isinstance(settled, Stopped):
        return polled
    if isinstance(settled, Feedback):
        items += settled.items
    feedback = Feedback(items, keep_since=not isinstance(settled, Feedback))
    dumped: JsonValue = _SETTLED.dump_python(feedback, mode="json")
    return dumped


@dataclass(frozen=True)
class _StepCheck:
    run: Callable[[], Passed | Feedback]

    def evaluate(self, since: datetime) -> Settled:
        del since
        return self.run()


@dataclass(frozen=True)
class ContainerCheck[**P]:
    """What `@check` makes: call it with the check's arguments to get a Check."""

    step: Step[P, Passed | Feedback]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Check:
        return _StepCheck(lambda: self.step(*args, **kwargs))

    def within(self, sandbox: Sandbox) -> "ContainerCheck[P]":
        """The same check, run with another sandbox."""
        return ContainerCheck(Step(self.step.fn, sandbox))


@overload
def check[**P](
    fn: Callable[Concatenate[StepContext, P], Passed | Feedback], /
) -> ContainerCheck[P]: ...


@overload
def check[**P](
    *, sandbox: Sandbox
) -> Callable[
    [Callable[Concatenate[StepContext, P], Passed | Feedback]], ContainerCheck[P]
]: ...


def check[**P](
    fn: Callable[Concatenate[StepContext, P], Passed | Feedback] | None = None,
    /,
    *,
    sandbox: Sandbox = NO_SANDBOX,
) -> (
    ContainerCheck[P]
    | Callable[
        [Callable[Concatenate[StepContext, P], Passed | Feedback]], ContainerCheck[P]
    ]
):
    """Make a function a check that runs in a container, like a step."""
    if fn is not None:
        return ContainerCheck(Step(fn))
    return lambda decorated: ContainerCheck(Step(decorated, sandbox))


@dataclass(frozen=True)
class WaitContext:
    run: Run
    since: datetime
    """When the surrounding `until` loop last received feedback, or started."""
    started_at: datetime
    """When this wait began. Later than `since` by however long the loop
    body took to act on the feedback."""
    record_merge: Callable[[datetime], None]
    """Call with when the run's pull request merged, to record it on the run."""
    record_pull_request: Callable[[str, PullRequestState, str], None]
    """Call with a pull request's URL, state and latest commit, to record it on
    the run."""


@dataclass(frozen=True)
class _WaitCheck:
    fn: Callable[..., Verdict]
    args: tuple[object, ...]
    kwargs: Mapping[str, object]
    poll_interval: timedelta | None

    def evaluate(
        self,
        since: datetime,
        sources: Sequence[Source] = (),
        *,
        hear_when_passed: bool = False,
    ) -> Settled:
        """With `sources`, what they report is feedback too, until the wait settles.

        A wait that passes settles regardless, unless `hear_when_passed`: the
        caller has not heard them since before the wait's last answer."""
        run = engine.current_run()

        def poll(
            started_at: datetime,
            record_merge: Callable[[datetime], None],
            record_pull_request: Callable[[str, PullRequestState, str], None],
        ) -> JsonValue:
            ctx = WaitContext(run, since, started_at, record_merge, record_pull_request)
            verdict = self.fn(ctx, *self.args, **self.kwargs)
            if not isinstance(verdict, Stopped) and (
                hear_when_passed or not isinstance(verdict, Passed)
            ):
                heard = _heard(sources, since)
                if isinstance(verdict, Feedback):
                    heard += verdict.items
                if heard:
                    verdict = Feedback(heard)
                elif not isinstance(verdict, Passed):
                    verdict = Pending()
            if isinstance(verdict, Pending):
                return None
            dumped: JsonValue = _SETTLED.dump_python(verdict, mode="json")
            return dumped

        recorded = {
            **engine.dump_args(self.fn, self.args, self.kwargs),
            "since": since.isoformat(),
        }
        result = engine.record(
            "wait",
            engine.named(self.fn).__name__,
            engine.ref(self.fn),
            recorded,
            poll=poll,
            poll_interval=self.poll_interval,
        )
        return _SETTLED.validate_python(result)


def events(ctx: WaitContext) -> Verdict:
    """Names the wait that `evaluate_with` records to ask sources what is new."""
    del ctx
    return Passed()


def evaluate_with(
    check: Check,
    since: datetime,
    sources: Sequence[Source],
    *,
    hear_when_passed: bool = False,
) -> Settled:
    """Evaluate `check` once, with what `sources` report since `since` as
    feedback too.

    A check the control plane polls is polled together with the sources, and
    settles on whichever has something first. Any other check takes a step to
    evaluate, so the sources are asked once beforehand, and the check is
    evaluated only if they have nothing.
    """
    if not sources:
        return check.evaluate(since)
    if isinstance(check, _WaitCheck):
        return check.evaluate(since, sources, hear_when_passed=hear_when_passed)

    def poll(
        started_at: datetime,
        record_merge: Callable[[datetime], None],
        record_pull_request: Callable[[str, PullRequestState, str], None],
    ) -> JsonValue:
        del started_at, record_merge, record_pull_request
        heard = _heard(sources, since)
        verdict = Feedback(heard) if heard else Passed()
        dumped: JsonValue = _SETTLED.dump_python(verdict, mode="json")
        return dumped

    result = engine.record(
        "wait", "events", engine.ref(events), {"since": since.isoformat()}, poll=poll
    )
    heard = _SETTLED.validate_python(result)
    if isinstance(heard, Feedback):
        return heard
    return check.evaluate(since)


type WaitFunction[**P] = Callable[Concatenate[WaitContext, P], Verdict]


@overload
def wait[**P](fn: WaitFunction[P], /) -> Callable[P, Check]: ...


@overload
def wait[**P](
    *, poll_interval: timedelta
) -> Callable[[WaitFunction[P]], Callable[P, Check]]: ...


def wait[**P](
    fn: WaitFunction[P] | None = None,
    /,
    *,
    poll_interval: timedelta | None = None,
) -> Callable[P, Check] | Callable[[WaitFunction[P]], Callable[P, Check]]:
    """Make a function a check that the control plane polls, with no container.

    The function takes a WaitContext first and is called again each poll
    until it returns something other than Pending. It may do I/O. It is polled
    every `poll_interval` if given, else every FLEDGE_POLL_INTERVAL_SECONDS.
    """

    def decorate(decorated: WaitFunction[P]) -> Callable[P, Check]:
        engine.ref(decorated)
        engine.check_signature(decorated)

        def build(*args: P.args, **kwargs: P.kwargs) -> Check:
            return _WaitCheck(decorated, args, kwargs, poll_interval)

        return build

    if fn is not None:
        return decorate(fn)
    return decorate
