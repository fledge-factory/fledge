import asyncio
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import JsonValue

from fledge import core, engine
from fledge.agents import Agent
from fledge.checks import (
    Feedback,
    FeedbackItem,
    Passed,
    Pending,
    Stopped,
    Verdict,
    WaitContext,
    render_feedback,
    until,
    wait,
)
from fledge.control.orchestrator import Orchestrator, WorkflowLoadError
from fledge.control.runner.base import ContainerState, StepSpec
from fledge.control.settings import Settings
from fledge.control.store import CallRow, RunRow, Store, WorkflowRef, hash_token
from fledge.core import Repo, Sandbox, Service, StepContext, WorkItem
from fledge.engine import StepFailed, parallel, ref, step, workflow
from fledge.handles import Event
from fledge.harnesses import Turn, TurnResult
from fledge.sessions import Session
from fledge.tools import Tool
from fledge.triggers import Source, Trigger
from fledge.wire import API_URL_ENV, READY_PORTS_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV

pytestmark = pytest.mark.anyio


SNAPSHOT_HASH = "snapshot-under-test"


class _NoTrigger:
    source = Source("test.none", "No trigger")
    description = "no trigger"

    def start(self) -> Trigger:
        raise AssertionError("not started in these tests")


@step
def make_branch(ctx: StepContext, issue: str) -> str:
    raise AssertionError("steps run in a container, not in the control plane")


@step
def open_pr(ctx: StepContext, branch: str) -> str:
    raise AssertionError("steps run in a container, not in the control plane")


@step
def fix(ctx: StepContext, findings: str) -> None:
    raise AssertionError("steps run in a container, not in the control plane")


DB = Service("db", "postgres:16", env={"POSTGRES_PASSWORD": "x"}, ready_port=5432)
CACHE = Service("cache", "redis:7")
SEARCH = Service("search", "opensearch:2", ready_port=9200)


@step(sandbox=Sandbox(services=(DB, CACHE, SEARCH), env={"MODE": "test"}))
def integration_tests(ctx: StepContext) -> None:
    raise AssertionError("steps run in a container, not in the control plane")


VERDICTS: list[Verdict] = []
"""What the ci wait returns on its next polls; Pending once empty."""


POLL_ERRORS: list[Exception] = []


@wait
def ci(ctx: WaitContext) -> Verdict:
    if POLL_ERRORS:
        raise POLL_ERRORS.pop(0)
    return VERDICTS.pop(0) if VERDICTS else Pending()


@workflow(trigger=_NoTrigger())
def two_steps(run: core.Run) -> None:
    branch = make_branch(run.work.external_id)
    open_pr(branch)


@workflow(trigger=_NoTrigger())
def tolerant(run: core.Run) -> None:
    try:
        make_branch(run.work.external_id)
    except StepFailed:
        open_pr("fallback")


@workflow(trigger=_NoTrigger())
def until_green(run: core.Run) -> None:
    for feedback in until(ci(), max_rounds=3):
        fix(render_feedback(feedback))


TICKET = "test.issue:1"


@dataclass(frozen=True)
class _Harness:
    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        raise AssertionError("turns run in a container, not in the control plane")


@dataclass(frozen=True)
class _Ticket:
    key: str = TICKET

    def events(self, session: Session, since: datetime) -> list[FeedbackItem]:
        del session, since
        return []

    def before_turn(self, session: Session) -> None:
        del session

    def after_turn(self, session: Session) -> None:
        del session

    def tools(self, session: Session) -> Sequence[Tool]:
        del session
        return ()


PULL = "test.pull:1"
PULL_COMMENTS: list[tuple[datetime, FeedbackItem]] = []


@dataclass(frozen=True)
class _Pull(_Ticket):
    key: str = PULL

    def events(self, session: Session, since: datetime) -> list[FeedbackItem]:
        del session
        return [item for at, item in PULL_COMMENTS if at > since]


@workflow(trigger=_NoTrigger())
def session_on_ticket_and_pull(run: core.Run) -> None:
    repo = Repo(run.work.repo_url, Path("/w/repo"), "fledge/abc", "main")
    session = Agent("fixer", _Harness()).session(repo)
    session.connect(_Ticket())
    session.connect(_Pull())
    session.run(until=ci(), max_rounds=3)


@workflow(trigger=_NoTrigger())
def session_until_green(run: core.Run) -> None:
    repo = Repo(run.work.repo_url, Path("/w/repo"), "fledge/abc", "main")
    session = Agent("fixer", _Harness()).session(repo)
    session.connect(_Ticket())
    session.run(until=ci(), max_rounds=3)


@wait(poll_interval=timedelta(0))
def eager_ci(ctx: WaitContext) -> Verdict:
    return VERDICTS.pop(0) if VERDICTS else Pending()


@workflow(trigger=_NoTrigger())
def until_eager_green(run: core.Run) -> None:
    for feedback in until(eager_ci(), max_rounds=3):
        fix(render_feedback(feedback))


@workflow(trigger=_NoTrigger())
def sandboxed(run: core.Run) -> None:
    integration_tests()


MERGED_AT = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
MERGE_POLLS: list[datetime] = []


@wait(poll_interval=timedelta(0))
def landed(ctx: WaitContext) -> Verdict:
    MERGE_POLLS.append(ctx.started_at)
    ctx.record_merge(MERGED_AT)
    return Passed()


@workflow(trigger=_NoTrigger())
def merge_then_tidy(run: core.Run) -> None:
    for _ in until(landed(), max_rounds=1):
        pass
    open_pr("tidy")


@workflow(trigger=_NoTrigger())
def two_branches(run: core.Run) -> None:
    branch, url = parallel(lambda: make_branch("a"), lambda: open_pr("b"))
    fix(f"{branch} {url}")


@workflow(trigger=_NoTrigger())
def long_and_short_branch(run: core.Run) -> None:
    parallel(lambda: open_pr(make_branch("a")), lambda: fix("b"))


@workflow(trigger=_NoTrigger())
def tolerant_branches(run: core.Run) -> None:
    try:
        parallel(lambda: make_branch("a"), lambda: open_pr("b"))
    except StepFailed:
        fix("fallback")


def _session_until_green(run: core.Run) -> None:
    repo = Repo(run.work.repo_url, Path("/w/repo"), "fledge/abc", "main")
    session = Agent("fixer", _Harness()).session(repo)
    session.connect(_Ticket())
    session.run(until=ci(), max_rounds=3)


REVIEWS: list[tuple[datetime, str]] = []


@wait(poll_interval=timedelta(0))
def reviews(ctx: WaitContext) -> Verdict:
    new = [FeedbackItem("bob", body) for at, body in REVIEWS if at > ctx.since]
    return Feedback(new) if new else Pending()


@workflow(trigger=_NoTrigger())
def until_reviewed(run: core.Run) -> None:
    for feedback in until(reviews(), max_rounds=5):
        fix(render_feedback(feedback))


POLL_ENTERED = threading.Event()
POLL_RELEASE = threading.Event()


@wait
def slow_green(ctx: WaitContext) -> Verdict:
    POLL_ENTERED.set()
    POLL_RELEASE.wait(5)
    return Passed()


@step
def merge_it(ctx: StepContext) -> None:
    raise AssertionError("steps run in a container, not in the control plane")


@workflow(trigger=_NoTrigger())
def merge_when_green(run: core.Run) -> None:
    repo = Repo(run.work.repo_url, Path("/w/repo"), "fledge/abc", "main")
    session = Agent("fixer", _Harness()).session(repo)
    session.connect(_Ticket())
    session.run(until=slow_green(), max_rounds=3)
    merge_it()


CI_GREEN: list[bool] = []


@wait(poll_interval=timedelta(0))
def green_when_told(ctx: WaitContext) -> Verdict:
    return Passed() if CI_GREEN else Pending()


@workflow(trigger=_NoTrigger())
def review_until_green(run: core.Run) -> None:
    repo = Repo(run.work.repo_url, Path("/w/repo"), "fledge/abc", "main")
    session = Agent("fixer", _Harness()).session(repo)
    session.connect(_Ticket())
    session.connect(_Pull())
    session.run(until=green_when_told(), max_rounds=5)


@workflow(trigger=_NoTrigger())
def review_one_round(run: core.Run) -> None:
    repo = Repo(run.work.repo_url, Path("/w/repo"), "fledge/abc", "main")
    session = Agent("fixer", _Harness()).session(repo)
    session.connect(_Ticket())
    session.connect(_Pull())
    session.run(until=green_when_told(), max_rounds=1)


@workflow(trigger=_NoTrigger())
def session_and_step(run: core.Run) -> None:
    parallel(lambda: _session_until_green(run), lambda: make_branch("a"))


WORKFLOWS = {
    wf.name: wf
    for wf in [
        two_branches,
        long_and_short_branch,
        tolerant_branches,
        session_and_step,
        two_steps,
        tolerant,
        until_green,
        until_eager_green,
        until_reviewed,
        merge_when_green,
        review_until_green,
        review_one_round,
        session_until_green,
        session_on_ticket_and_pull,
        sandboxed,
        merge_then_tidy,
    ]
}


async def load_workflow(snapshot_hash: str, name: str) -> engine.Workflow:
    assert snapshot_hash == SNAPSHOT_HASH
    return WORKFLOWS[name]


@pytest.fixture(autouse=True)
def _no_leftover_verdicts() -> Iterator[None]:
    VERDICTS.clear()
    POLL_ERRORS.clear()
    yield
    VERDICTS.clear()
    POLL_ERRORS.clear()


@dataclass
class FakeRunner:
    workspaces: set[UUID] = field(default_factory=set)
    deleted_workspaces: set[UUID] = field(default_factory=set)
    failing_workspaces: set[UUID] = field(default_factory=set)
    started: list[StepSpec] = field(default_factory=list)
    stopped: set[UUID] = field(default_factory=set)
    states: dict[UUID, ContainerState] = field(default_factory=dict)
    before_state: Callable[[UUID], Awaitable[None]] | None = None

    async def create_workspace(self, run_id: UUID) -> None:
        if run_id in self.failing_workspaces:
            raise RuntimeError("volume could not be created")
        self.workspaces.add(run_id)

    async def start_step(self, spec: StepSpec) -> None:
        assert spec.run_id in self.workspaces
        self.started.append(spec)
        self.states[spec.step_run_id] = ContainerState.RUNNING

    async def step_state(self, step_run_id: UUID) -> ContainerState:
        if self.before_state is not None:
            await self.before_state(step_run_id)
        return self.states.get(step_run_id, ContainerState.MISSING)

    async def stop_step(self, step_run_id: UUID) -> None:
        self.stopped.add(step_run_id)
        self.states.pop(step_run_id, None)

    async def delete_workspace(self, run_id: UUID) -> None:
        self.deleted_workspaces.add(run_id)


def make_config(**overrides: object) -> Settings:
    return Settings.model_validate(
        {
            "image": "fledge:test",
            "api_url": "http://fledge:8000",
            "docker_network": "fledge",
            "max_concurrent_steps": 5,
            "poll_interval_seconds": 0,
            **overrides,
        }
    )


@pytest.fixture
async def store(database_url: str) -> AsyncIterator[Store]:
    async with Store(database_url) as store:
        await store.save_snapshot(SNAPSHOT_HASH, {})
        yield store


@pytest.fixture
def runner() -> FakeRunner:
    return FakeRunner()


def orchestrator(store: Store, runner: FakeRunner, **config: object) -> Orchestrator:
    return Orchestrator(store, runner, make_config(**config), load_workflow)


async def make_run(
    store: Store, workflow: engine.Workflow, external_id: str = "1"
) -> RunRow:
    work = WorkItem(
        external_id=external_id,
        title="Fix it",
        body="",
        url=f"https://example.test/{external_id}",
        repo_url="https://example.test/repo.git",
    )
    run = await store.create_run(
        WorkflowRef(workflow.name, SNAPSHOT_HASH), _NoTrigger.source, work
    )
    assert run is not None
    return run


async def get_run(store: Store, run: RunRow) -> RunRow:
    current = await store.get_run(run.id)
    assert current is not None
    return current


async def journal(store: Store, run: RunRow) -> list[CallRow]:
    return await store.list_journal(run.id)


async def latest_call(store: Store, run: RunRow) -> CallRow:
    return (await journal(store, run))[-1]


async def report(
    store: Store,
    runner: FakeRunner,
    step_run: CallRow,
    result: JsonValue = None,
    *,
    error: str | None = None,
) -> None:
    """Post a result as the internal API would, then let the container exit."""
    if error is None:
        assert await store.finish_call(step_run.id, "succeeded", result)
    else:
        assert await store.finish_call(step_run.id, "failed", error=error)
    runner.states[step_run.id] = ContainerState.EXITED


async def timeline(store: Store, run: RunRow) -> list[str]:
    return [event.message for event in await store.list_events(run.id)]


async def test_run_passes_results_between_steps_to_success(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_steps, "42")

    await orch.tick()
    assert (await get_run(store, run)).status == "running"
    assert runner.workspaces == {run.id}
    first = await latest_call(store, run)
    assert (first.position, first.kind, first.name) == (0, "step", "make_branch")
    assert first.function == ref(make_branch.fn)
    assert first.args == {"issue": "42"}

    await orch.tick()
    assert len(runner.started) == 1

    await report(store, runner, first, "fledge/42")
    await orch.tick()
    second = await latest_call(store, run)
    assert (second.position, second.name, second.args) == (
        1,
        "open_pr",
        {"branch": "fledge/42"},
    )
    assert first.id in runner.stopped
    assert (await get_run(store, run)).status == "running"

    await report(store, runner, second, "https://example.test/pr/1")
    await orch.tick()
    finished = await get_run(store, run)
    assert (finished.status, finished.error) == ("succeeded", None)
    assert second.id in runner.stopped
    assert runner.deleted_workspaces == {run.id}
    assert [s.step_run_id for s in runner.started] == [first.id, second.id]
    assert await timeline(store, run) == [
        "run started",
        "step make_branch started",
        "step open_pr started",
        "run succeeded",
    ]

    await orch.tick()
    assert len(runner.started) == 2


async def test_failed_step_fails_the_run_and_cleans_up(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_steps)
    await orch.tick()
    step_run = await latest_call(store, run)

    await report(store, runner, step_run, error="boom")
    await orch.tick()

    failed = await get_run(store, run)
    assert (failed.status, failed.error) == ("failed", "StepFailed: boom")
    assert step_run.id in runner.stopped
    assert runner.deleted_workspaces == {run.id}
    assert len(await journal(store, run)) == 1
    assert (await timeline(store, run))[-1] == "run failed: StepFailed: boom"


async def test_run_whose_workflow_cannot_load_fails_with_the_reason(
    store: Store, runner: FakeRunner
) -> None:
    async def unloadable(snapshot_hash: str, name: str) -> engine.Workflow:
        raise WorkflowLoadError("no module named 'gone'")

    run = await make_run(store, two_steps)
    orch = Orchestrator(store, runner, make_config(), unloadable)

    await orch.tick()

    failed = await get_run(store, run)
    assert (failed.status, failed.error) == ("failed", "no module named 'gone'")
    assert runner.deleted_workspaces == {run.id}
    assert (await timeline(store, run))[-1] == "run failed: no module named 'gone'"


async def test_workflow_that_catches_a_failed_step_carries_on(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, tolerant)
    await orch.tick()
    await report(store, runner, await latest_call(store, run), error="boom")

    await orch.tick()

    assert (await get_run(store, run)).status == "running"
    fallback = await latest_call(store, run)
    assert (fallback.name, fallback.args) == ("open_pr", {"branch": "fallback"})

    await report(store, runner, fallback, "url")
    await orch.tick()
    assert (await get_run(store, run)).status == "succeeded"


@pytest.mark.parametrize(
    ("timeout_minutes", "state", "error"),
    [
        (0, ContainerState.RUNNING, "step timed out after 0 minutes"),
        (60, ContainerState.EXITED, "step container exited without reporting a result"),
        (
            60,
            ContainerState.MISSING,
            "step container exited without reporting a result",
        ),
    ],
)
async def test_step_that_times_out_or_loses_its_container_fails(
    store: Store,
    runner: FakeRunner,
    timeout_minutes: int,
    state: ContainerState,
    error: str,
) -> None:
    orch = orchestrator(store, runner, step_timeout_minutes=timeout_minutes)
    run = await make_run(store, two_steps)
    await orch.tick()
    step_run = await latest_call(store, run)
    runner.states[step_run.id] = state

    await orch.tick()

    current = await store.get_call(step_run.id)
    assert current is not None
    assert (current.status, current.error) == ("failed", error)
    assert runner.states.get(step_run.id) is not ContainerState.RUNNING
    # The workflow gets a chance to catch the failure on the next replay.
    assert (await get_run(store, run)).status == "running"
    assert (await timeline(store, run))[-1] == f"step make_branch failed: {error}"

    await orch.tick()

    failed = await get_run(store, run)
    assert (failed.status, failed.error) == ("failed", f"StepFailed: {error}")
    assert runner.deleted_workspaces == {run.id}


async def test_step_within_its_timeout_keeps_running(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner, step_timeout_minutes=60)
    run = await make_run(store, two_steps)
    await orch.tick()
    await orch.tick()
    assert (await latest_call(store, run)).status == "running"
    assert runner.stopped == set()


async def test_result_posted_just_before_exit_is_honoured(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_steps)
    await orch.tick()
    step_run = await latest_call(store, run)

    async def post_then_exit(step_run_id: UUID) -> None:
        # The result lands after the tick listed the step runs as running.
        assert await store.finish_call(step_run_id, "succeeded", "fledge/1")
        runner.states[step_run_id] = ContainerState.EXITED

    runner.before_state = post_then_exit
    await orch.tick()

    current = await store.get_call(step_run.id)
    assert current is not None
    assert (current.status, current.result) == ("succeeded", "fledge/1")

    runner.before_state = None
    await orch.tick()
    assert (await latest_call(store, run)).name == "open_pr"


async def test_cancel_while_pending(store: Store, runner: FakeRunner) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_steps)
    assert await store.request_cancel(run.id)

    await orch.tick()

    assert (await get_run(store, run)).status == "cancelled"
    assert runner.workspaces == set()
    assert runner.started == []
    assert await timeline(store, run) == ["run cancelled"]


async def test_cancel_while_a_step_runs(store: Store, runner: FakeRunner) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_steps)
    await orch.tick()
    step_run = await latest_call(store, run)
    assert await store.request_cancel(run.id)

    await orch.tick()

    assert (await get_run(store, run)).status == "cancelled"
    assert (await latest_call(store, run)).status == "cancelled"
    assert step_run.id in runner.stopped
    assert runner.deleted_workspaces == {run.id}
    assert (await timeline(store, run))[-2:] == [
        "step make_branch cancelled",
        "run cancelled",
    ]


async def test_cancel_while_waiting(store: Store, runner: FakeRunner) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_green)
    await orch.tick()
    waiting = await latest_call(store, run)
    assert (waiting.kind, waiting.status) == ("wait", "running")
    assert await store.request_cancel(run.id)

    await orch.tick()

    assert (await get_run(store, run)).status == "cancelled"
    assert (await latest_call(store, run)).status == "cancelled"
    assert runner.stopped == set()
    assert runner.deleted_workspaces == {run.id}
    assert (await timeline(store, run))[-2:] == ["ci cancelled", "run cancelled"]


async def test_step_limit_defers_steps_but_not_waits(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner, max_concurrent_steps=1)
    first = await make_run(store, two_steps, "1")
    second = await make_run(store, two_steps, "2")
    waiting = await make_run(store, until_green, "3")

    await orch.tick()

    statuses = {(await get_run(store, run)).status for run in [first, second, waiting]}
    assert statuses == {"running"}
    assert len(await journal(store, first)) == 1
    assert await journal(store, second) == []
    assert (await latest_call(store, waiting)).kind == "wait"
    assert await store.count_running_steps() == 1

    await orch.tick()
    assert await journal(store, second) == []

    await report(store, runner, await latest_call(store, first), "fledge/1")
    await orch.tick()
    # The oldest run takes the freed slot for its next step.
    assert len(await journal(store, first)) == 2
    assert await journal(store, second) == []

    await report(store, runner, await latest_call(store, first), "url")
    await orch.tick()
    assert (await get_run(store, first)).status == "succeeded"
    assert len(await journal(store, second)) == 1


async def test_wait_is_polled_until_it_settles(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_green)

    await orch.tick()
    waiting = await latest_call(store, run)
    assert (waiting.position, waiting.name, waiting.status) == (0, "ci", "running")
    assert waiting.function == f"{__name__}:ci"

    VERDICTS.append(Passed())
    await orch.tick()
    passed = await latest_call(store, run)
    assert (passed.status, passed.result) == ("succeeded", {"kind": "passed"})

    await orch.tick()
    assert (await get_run(store, run)).status == "succeeded"
    assert runner.started == []
    assert await timeline(store, run) == [
        "run started",
        "waiting on ci",
        "ci finished",
        "run succeeded",
    ]


async def test_wait_whose_poll_raises_shows_on_the_timeline_and_is_retried(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_green)
    POLL_ERRORS.append(PermissionError("token cannot read checks"))

    await orch.tick()
    assert (await latest_call(store, run)).status == "running"
    assert await timeline(store, run) == [
        "run started",
        "waiting on ci",
        "ci could not be checked, will retry: "
        "PermissionError: token cannot read checks",
    ]

    VERDICTS.append(Passed())
    await orch.tick()
    assert (await latest_call(store, run)).status == "succeeded"


async def test_wait_polls_at_most_every_interval(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner, poll_interval_seconds=3600)
    run = await make_run(store, until_green)
    VERDICTS.extend([Pending(), Passed()])

    await orch.tick()
    await orch.tick()
    assert [Passed()] == VERDICTS

    # A restarted control plane does not know when it last polled.
    await orchestrator(store, runner, poll_interval_seconds=3600).tick()
    assert VERDICTS == []
    assert (await latest_call(store, run)).status == "succeeded"


async def test_a_wait_with_its_own_poll_interval_ignores_the_configured_one(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner, poll_interval_seconds=3600)
    run = await make_run(store, until_eager_green)
    VERDICTS.extend([Pending(), Passed()])

    await orch.tick()
    await orch.tick()
    assert VERDICTS == []
    assert (await latest_call(store, run)).status == "succeeded"


async def test_guidance_during_a_wait_becomes_feedback(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_green)
    await orch.tick()
    assert await store.add_to_inbox(run.id, Event("web", "w1", "alice", "add tests"))

    await orch.tick()
    waited = await latest_call(store, run)
    assert waited.status == "succeeded"
    assert waited.result == {
        "kind": "feedback",
        "keep_since": True,
        "items": [
            {
                "author": "a person overseeing this work",
                "body": "add tests",
                "handle": "web",
                "sender": None,
            }
        ],
    }

    await orch.tick()
    fixing = await latest_call(store, run)
    assert fixing.name == "fix"
    assert "add tests" in str(fixing.args["findings"])

    await report(store, runner, fixing)
    await orch.tick()
    second_wait = await latest_call(store, run)
    assert (second_wait.position, second_wait.kind) == (2, "wait")

    VERDICTS.append(Passed())
    await orch.tick()
    await orch.tick()
    assert (await get_run(store, run)).status == "succeeded"


async def test_a_sessions_wait_is_answered_by_guidance_on_its_handles(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, session_until_green)
    await orch.tick()
    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "use tabs"))

    await orch.tick()

    waited = await latest_call(store, run)
    assert waited.result == {
        "kind": "feedback",
        "keep_since": True,
        "items": [
            {
                "author": "a person overseeing this work",
                "body": "use tabs",
                "handle": TICKET,
                "sender": None,
            }
        ],
    }
    # The handle is now the session's: nothing else in the run takes its guidance.
    await store.add_to_inbox(run.id, Event(TICKET, "c2", "ann", "and docs"))
    assert await store.claim_inbox(run.id, []) == []
    assert [g.body for g in await store.claim_inbox(run.id, [TICKET])] == ["and docs"]


async def test_guidance_is_delivered_before_a_wait_can_act(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, session_until_green)
    await orch.tick()
    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "wait, no"))
    VERDICTS.append(Passed())

    await orch.tick()

    waited = await latest_call(store, run)
    assert [Passed()] == VERDICTS
    VERDICTS.clear()
    assert waited.result == {
        "kind": "feedback",
        "keep_since": True,
        "items": [
            {
                "author": "a person overseeing this work",
                "body": "wait, no",
                "handle": TICKET,
                "sender": None,
            }
        ],
    }


async def test_what_a_wait_reports_is_not_lost_to_guidance_answering_it_first(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_reviewed)
    await orch.tick()
    REVIEWS.append((datetime.now(UTC), "first review"))
    await orch.tick()
    await orch.tick()
    await report(store, runner, await latest_call(store, run))
    # Both arrive while the fix runs, so before the next wait begins.
    REVIEWS.append((datetime.now(UTC), "please rename foo"))
    await store.add_to_inbox(run.id, Event("web", "w1", "ann", "use tabs"))
    await orch.tick()
    await orch.tick()
    await report(store, runner, await latest_call(store, run))
    await orch.tick()
    await orch.tick()

    REVIEWS.clear()
    results = [str(call.result) for call in await journal(store, run)]
    assert sum("use tabs" in result for result in results) == 1
    assert sum("please rename foo" in result for result in results) == 1


async def test_a_pull_request_comment_with_guidance_is_delivered_once(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, session_on_ticket_and_pull)
    await orch.tick()
    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "use tabs"))
    PULL_COMMENTS.append((datetime.now(UTC), FeedbackItem("bob", "rename it", PULL)))

    await orch.tick()
    await orch.tick()
    await report(
        store,
        runner,
        await latest_call(store, run),
        {"message": "done", "structured": None, "evidence": {}},
    )
    await orch.tick()
    await orch.tick()

    PULL_COMMENTS.clear()
    results = [str(call.result) for call in await journal(store, run)]
    assert sum("use tabs" in result for result in results) == 1
    assert sum("rename it" in result for result in results) == 1


async def test_guidance_sent_during_a_poll_is_seen_before_the_wait_passes(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, merge_when_green)
    POLL_ENTERED.clear()
    POLL_RELEASE.clear()
    tick = asyncio.create_task(orch.tick())
    assert await asyncio.to_thread(POLL_ENTERED.wait, 5)
    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "do not merge yet"))
    POLL_RELEASE.set()
    await tick

    await orch.tick()

    assert (await latest_call(store, run)).name != "merge_it"
    assert "do not merge yet" in str((await journal(store, run))[0].result)


async def test_a_pull_request_comment_is_delivered_before_the_wait_passes(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, review_until_green)
    await orch.tick()
    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "use tabs"))
    PULL_COMMENTS.append(
        (datetime.now(UTC), FeedbackItem("bob", "this deletes user data", PULL))
    )
    await orch.tick()
    await orch.tick()
    CI_GREEN.append(True)
    await report(
        store,
        runner,
        await latest_call(store, run),
        {"message": "done", "structured": None, "evidence": {}},
    )
    await orch.tick()
    await orch.tick()

    PULL_COMMENTS.clear()
    CI_GREEN.clear()
    results = [str(call.result) for call in await journal(store, run)]
    assert sum("this deletes user data" in result for result in results) == 1


async def test_a_wait_that_passes_ends_the_loop_despite_a_comment_on_a_handle(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, review_until_green)
    PULL_COMMENTS.append((datetime.now(UTC), FeedbackItem("bob", "LGTM", PULL)))
    CI_GREEN.append(True)

    await orch.tick()
    await orch.tick()

    PULL_COMMENTS.clear()
    CI_GREEN.clear()
    assert [call.kind for call in await journal(store, run)] == ["wait"]
    assert (await get_run(store, run)).status == "succeeded"


async def test_a_comment_after_guidance_does_not_fail_a_run_whose_check_passes(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, review_one_round)
    await orch.tick()
    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "use tabs"))
    await orch.tick()
    await orch.tick()
    CI_GREEN.append(True)
    PULL_COMMENTS.append((datetime.now(UTC), FeedbackItem("bob", "LGTM", PULL)))
    await report(
        store,
        runner,
        await latest_call(store, run),
        {"message": "done", "structured": None, "evidence": {}},
    )
    await orch.tick()
    await orch.tick()

    PULL_COMMENTS.clear()
    CI_GREEN.clear()
    assert (await get_run(store, run)).status == "succeeded"
    assert [call.name for call in await journal(store, run)].count("fixer") == 1


async def test_a_wait_answered_by_guidance_records_when_it_was_answered(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_green)
    await orch.tick()
    await store.add_to_inbox(run.id, Event("web", "w1", "ann", "add tests"))
    answered = datetime.now(UTC)

    await orch.tick()

    waited = await latest_call(store, run)
    assert waited.finished_at is not None
    assert waited.finished_at >= answered


async def test_wait_that_stops_the_run_cancels_it(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, until_green)
    VERDICTS.append(Stopped())

    await orch.tick()
    await orch.tick()

    assert (await get_run(store, run)).status == "cancelled"
    assert runner.deleted_workspaces == {run.id}
    assert (await timeline(store, run))[-1] == "run cancelled"


async def test_restarted_orchestrator_continues_from_the_journal(
    store: Store, runner: FakeRunner
) -> None:
    run = await make_run(store, two_steps, "42")
    await orchestrator(store, runner).tick()
    first = await latest_call(store, run)
    await report(store, runner, first, "fledge/42")

    await orchestrator(store, runner).tick()

    assert [s.step_run_id for s in runner.started] == [
        first.id,
        (await latest_call(store, run)).id,
    ]
    assert (await latest_call(store, run)).args == {"branch": "fledge/42"}


async def test_sandbox_reaches_the_step_spec(store: Store, runner: FakeRunner) -> None:
    orch = orchestrator(store, runner)
    await make_run(store, sandboxed)

    await orch.tick()

    [spec] = runner.started
    assert spec.services == (DB, CACHE, SEARCH)
    assert spec.env["MODE"] == "test"
    assert spec.env[READY_PORTS_ENV] == "db:5432,search:9200"


async def test_step_env_carries_wire_settings_and_secrets(
    store: Store, runner: FakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured = "gh-value"
    monkeypatch.setenv("GH_TOKEN", configured)
    monkeypatch.setenv("UNRELATED", "nope")
    orch = orchestrator(store, runner, step_secrets=["GH_TOKEN"])
    run = await make_run(store, two_steps)

    await orch.tick()

    [spec] = runner.started
    step_run = await latest_call(store, run)
    assert spec.step_run_id == step_run.id
    assert spec.run_id == run.id
    assert spec.image == "fledge:test"
    assert spec.services == ()
    assert set(spec.env) == {API_URL_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV, "GH_TOKEN"}
    assert spec.env[API_URL_ENV] == "http://fledge:8000"
    assert spec.env[STEP_RUN_ID_ENV] == str(step_run.id)
    assert hash_token(spec.env[STEP_TOKEN_ENV]) == step_run.token_hash
    assert spec.env["GH_TOKEN"] == configured


async def test_unset_secret_is_not_passed_and_is_logged(
    store: Store,
    runner: FakeRunner,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    configured = "gh-value"
    monkeypatch.setenv("GH_TOKEN", configured)
    monkeypatch.delenv("FLEDGE_TEST_ABSENT", raising=False)
    orch = orchestrator(store, runner, step_secrets=["GH_TOKEN", "FLEDGE_TEST_ABSENT"])
    await make_run(store, two_steps)

    await orch.tick()

    [spec] = runner.started
    assert spec.env["GH_TOKEN"] == configured
    assert "FLEDGE_TEST_ABSENT" not in spec.env
    assert "FLEDGE_TEST_ABSENT" in caplog.text


async def test_one_broken_run_does_not_block_others(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    broken = await make_run(store, two_steps, "1")
    healthy = await make_run(store, two_steps, "2")
    runner.failing_workspaces.add(broken.id)

    await orch.tick()

    assert (await get_run(store, broken)).status == "running"
    assert await journal(store, broken) == []
    assert (await latest_call(store, healthy)).status == "running"


async def test_a_wait_records_the_merge_time_and_a_restart_keeps_it(
    store: Store, runner: FakeRunner
) -> None:
    MERGE_POLLS.clear()
    run = await make_run(store, merge_then_tidy)
    assert (await get_run(store, run)).merged_at is None

    await orchestrator(store, runner).tick()

    assert (await latest_call(store, run)).status == "succeeded"
    assert (await get_run(store, run)).merged_at == MERGED_AT

    # A restarted control plane replays the run from its journal: the wait's
    # verdict is read from there, and the merge time from the run.
    await orchestrator(store, runner).tick()

    assert (await latest_call(store, run)).name == "open_pr"
    assert len(MERGE_POLLS) == 1
    assert (await get_run(store, run)).merged_at == MERGED_AT


async def calls_by_name(store: Store, run: RunRow) -> dict[str, CallRow]:
    return {call.name: call for call in await journal(store, run)}


async def test_parallel_branches_have_their_steps_started_in_one_tick(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_branches)

    await orch.tick()

    calls = await journal(store, run)
    assert [(c.branch, c.position, c.name, c.status) for c in calls] == [
        ("0.0", 0, "make_branch", "running"),
        ("0.1", 0, "open_pr", "running"),
    ]
    assert {spec.step_run_id for spec in runner.started} == {c.id for c in calls}
    assert await store.count_running_steps() == 2


@pytest.mark.parametrize("first", ["make_branch", "open_pr"])
async def test_parallel_passes_on_results_in_argument_order(
    store: Store, runner: FakeRunner, first: str
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_branches)
    await orch.tick()
    calls = await calls_by_name(store, run)
    second = "open_pr" if first == "make_branch" else "make_branch"

    await report(store, runner, calls[first], first)
    await orch.tick()
    # The other branch is still running, so the run has not moved past parallel.
    assert set(await calls_by_name(store, run)) == {"make_branch", "open_pr"}
    assert calls[first].id in runner.stopped
    assert calls[second].id not in runner.stopped

    await report(store, runner, calls[second], second)
    await orch.tick()

    fixing = (await calls_by_name(store, run))["fix"]
    assert (fixing.branch, fixing.position) == ("", 1)
    assert fixing.args == {"findings": "make_branch open_pr"}
    await report(store, runner, fixing)
    await orch.tick()
    assert (await get_run(store, run)).status == "succeeded"


async def test_a_branch_makes_its_next_call_while_another_is_on_its_first(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, long_and_short_branch)
    await orch.tick()

    await report(store, runner, (await calls_by_name(store, run))["make_branch"], "x")
    await orch.tick()

    calls = await calls_by_name(store, run)
    assert (calls["open_pr"].branch, calls["open_pr"].position) == ("0.0", 1)
    assert (calls["open_pr"].status, calls["fix"].status) == ("running", "running")


async def test_step_limit_runs_parallel_branches_one_after_the_other(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner, max_concurrent_steps=1)
    run = await make_run(store, two_branches)

    await orch.tick()
    await orch.tick()
    assert [call.name for call in await journal(store, run)] == ["make_branch"]

    await report(store, runner, await latest_call(store, run), "fledge/1")
    await orch.tick()
    assert [call.name for call in await journal(store, run)] == [
        "make_branch",
        "open_pr",
    ]
    assert await store.count_running_steps() == 1

    await report(store, runner, await latest_call(store, run), "url")
    await orch.tick()
    await report(store, runner, (await calls_by_name(store, run))["fix"])
    await orch.tick()
    assert (await get_run(store, run)).status == "succeeded"


async def test_a_failure_in_one_branch_stops_the_other_and_can_be_caught(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, tolerant_branches)
    await orch.tick()
    calls = await calls_by_name(store, run)

    await report(store, runner, calls["make_branch"], error="boom")
    await orch.tick()

    after = await calls_by_name(store, run)
    assert after["open_pr"].status == "cancelled"
    assert calls["open_pr"].id in runner.stopped
    assert runner.states.get(calls["open_pr"].id) is None
    assert "step open_pr cancelled" in await timeline(store, run)
    assert (after["fix"].status, after["fix"].args) == (
        "running",
        {"findings": "fallback"},
    )

    await report(store, runner, after["fix"])
    await orch.tick()
    assert (await get_run(store, run)).status == "succeeded"


async def test_an_uncaught_failure_in_one_branch_fails_the_run_and_stops_the_other(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_branches)
    await orch.tick()
    calls = await calls_by_name(store, run)

    await report(store, runner, calls["open_pr"], error="boom")
    await orch.tick()

    failed = await get_run(store, run)
    assert (failed.status, failed.error) == ("failed", "StepFailed: boom")
    assert (await calls_by_name(store, run))["make_branch"].status == "cancelled"
    assert runner.stopped == {call.id for call in calls.values()}
    assert await store.count_running_steps() == 0
    assert runner.deleted_workspaces == {run.id}


async def test_a_wait_and_a_step_are_in_flight_together_and_guidance_answers_the_wait(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, session_and_step)
    await orch.tick()
    calls = await calls_by_name(store, run)
    assert (calls["ci"].kind, calls["ci"].status) == ("wait", "running")
    assert (calls["make_branch"].kind, calls["make_branch"].status) == (
        "step",
        "running",
    )

    await store.add_to_inbox(run.id, Event(TICKET, "c1", "ann", "use tabs"))
    await orch.tick()

    after = await calls_by_name(store, run)
    assert after["ci"].result == {
        "kind": "feedback",
        "keep_since": True,
        "items": [
            {
                "author": "a person overseeing this work",
                "body": "use tabs",
                "handle": TICKET,
                "sender": None,
            }
        ],
    }
    assert after["make_branch"].status == "running"

    await orch.tick()
    # The session's branch has gone on to the agent's turn.
    turn = (await calls_by_name(store, run))["fixer"]
    assert (turn.branch, turn.position, turn.status) == ("0.0", 1, "running")


async def test_a_wait_whose_poll_raises_does_not_hold_up_another_branch(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, session_and_step)
    POLL_ERRORS.append(PermissionError("token cannot read checks"))

    await orch.tick()

    calls = await calls_by_name(store, run)
    assert calls["make_branch"].status == "running"
    assert any("could not be checked" in line for line in await timeline(store, run))


async def test_cancel_with_two_steps_in_flight_stops_both(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, two_branches)
    await orch.tick()
    calls = await journal(store, run)
    assert await store.request_cancel(run.id)

    await orch.tick()

    assert (await get_run(store, run)).status == "cancelled"
    assert [call.status for call in await journal(store, run)] == [
        "cancelled",
        "cancelled",
    ]
    assert runner.stopped == {call.id for call in calls}
    assert runner.states == {}
    assert (await timeline(store, run))[-3:] == [
        "step make_branch cancelled",
        "step open_pr cancelled",
        "run cancelled",
    ]


async def test_one_of_two_steps_losing_its_container_fails_only_that_step(
    store: Store, runner: FakeRunner
) -> None:
    orch = orchestrator(store, runner)
    run = await make_run(store, long_and_short_branch)
    await orch.tick()
    calls = await calls_by_name(store, run)
    runner.states[calls["fix"].id] = ContainerState.EXITED

    await orch.tick()

    after = await calls_by_name(store, run)
    assert (after["fix"].status, after["fix"].error) == (
        "failed",
        "step container exited without reporting a result",
    )
    assert after["make_branch"].status == "running"
    assert (await get_run(store, run)).status == "running"

    await orch.tick()

    failed = await get_run(store, run)
    assert failed.status == "failed"
    assert (await calls_by_name(store, run))["make_branch"].status == "cancelled"
    assert calls["make_branch"].id in runner.stopped
