from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter

from fledge import engine
from fledge.agents import Agent
from fledge.builtin.github.pulls import PullRequest
from fledge.builtin.triggers import GitHubIssues
from fledge.checks import FeedbackItem, Pending, Verdict, WaitContext, wait
from fledge.control.store import CallRow
from fledge.core import Repo, Run, StepContext, WorkItem
from fledge.engine import (
    Cancelled,
    Failed,
    Outcome,
    PendingCall,
    Succeeded,
    Suspended,
    Workflow,
    step,
    workflow,
)
from fledge.harnesses import Turn, TurnResult
from fledge.sessions import Session
from fledge.tools import Tool, ToolResult, bind

START = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
WORK = WorkItem(
    external_id="12",
    title="Add a greeting",
    body="Say hi.",
    url="https://github.com/acme/api/issues/12",
    repo_url="https://github.com/acme/api",
)
TRIGGER = GitHubIssues("acme/api", "fledge")
REPO = Repo("https://github.com/acme/api", Path("/w/repos/api"), "fledge/abc", "main")
PASSED: JsonValue = {"kind": "passed"}
STOPPED: JsonValue = {"kind": "stopped"}
ISSUE = "linear.issue:7"
PULL = "github.pull_request:5"


@dataclass(frozen=True)
class UnusedHarness:
    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        raise NotImplementedError


fixer = Agent("fixer", UnusedHarness())


@step
def acted(ctx: StepContext, handle: str, action: str) -> None:
    """Stands for what a real handle does in a step, so the journal shows it."""
    del ctx, handle, action


def note(where: str, text: str) -> ToolResult:
    return ToolResult(f"noted {text!r} on {where}")


@dataclass(frozen=True)
class FakeHandle:
    key: str
    said: tuple[FeedbackItem, ...] = ()
    tool: str | None = None
    """The name of the one tool the handle gives, if it gives any."""

    def tools(self, session: Session) -> Sequence[Tool]:
        del session
        if self.tool is None:
            return []
        return [
            bind(
                note,
                handle=self.key,
                name=self.tool,
                description="Leave a note.",
                where=self.key,
            )
        ]

    def events(self, session: Session, since: datetime) -> Sequence[FeedbackItem]:
        del session, since
        return self.said

    def before_turn(self, session: Session) -> None:
        del session

    def after_turn(self, session: Session) -> None:
        acted(self.key, f"after a turn of {session.agent.name}")


@wait
def approved(ctx: WaitContext) -> Verdict:
    del ctx
    return Pending()


def feedback(
    body: str, handle: str | None = None, sender: str | None = None
) -> JsonValue:
    return {
        "kind": "feedback",
        "keep_since": False,
        "items": [{"author": "ann", "body": body, "handle": handle, "sender": sender}],
    }


def turn(message: str, structured: JsonValue = None) -> JsonValue:
    return {"message": message, "structured": structured}


def finished_at(position: int) -> datetime:
    return START + timedelta(minutes=position + 1)


def drive(
    flow: Workflow, results: Sequence[JsonValue]
) -> tuple[Outcome, list[PendingCall]]:
    """Replay `flow`, recording each result for the call it suspends on."""
    run = Run(uuid4(), WORK)
    journal: list[CallRow] = []
    calls: list[PendingCall] = []
    for result in results:
        outcome = engine.replay(flow, run, START, journal)
        assert isinstance(outcome, Suspended), outcome
        call = outcome.call
        calls.append(call)
        journal.append(
            CallRow(
                id=uuid4(),
                run_id=run.id,
                position=call.position,
                kind=call.kind,
                name=call.name,
                function=call.function,
                args=call.args,
                status="succeeded",
                result=result,
                error=None,
                token_hash="",
                started_at=finished_at(call.position) - timedelta(seconds=30),
                finished_at=finished_at(call.position),
            )
        )
    return engine.replay(flow, run, START, journal), calls


def summary(calls: Sequence[PendingCall]) -> list[tuple[str, ...]]:
    """Each call as its name, then for a handle's step the handle and action."""
    return [
        (call.name, str(call.args["handle"]), str(call.args["action"]))
        if call.name == "acted"
        else (call.name,)
        for call in calls
    ]


def test_run_prompts_with_each_round_of_feedback_until_the_check_passes() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(ISSUE), FakeHandle(PULL))
        session.run(until=approved(), max_rounds=2)

    outcome, calls = drive(
        flow,
        [
            feedback("rename it", PULL),
            turn("renamed"),
            None,
            None,
            feedback("tests fail"),
            turn("fixed"),
            None,
            None,
            PASSED,
        ],
    )

    assert outcome == Succeeded()
    assert summary(calls) == [
        ("approved",),
        ("fixer",),
        ("acted", ISSUE, "after a turn of fixer"),
        ("acted", PULL, "after a turn of fixer"),
        ("approved",),
        ("fixer",),
        ("acted", ISSUE, "after a turn of fixer"),
        ("acted", PULL, "after a turn of fixer"),
        ("approved",),
    ]
    prompt = calls[1].args["prompt"]
    assert isinstance(prompt, str)
    assert "From ann:\nrename it" in prompt
    # The session's handles are what its waits and turns claim guidance for.
    assert [list(call.handles) for call in calls if call.kind == "wait"] == [
        [ISSUE, PULL]
    ] * 3
    assert [call.args["handles"] for call in calls if call.name == "fixer"] == [
        [ISSUE, PULL]
    ] * 2


def test_the_final_message_goes_to_the_workflow_and_is_posted_nowhere() -> None:
    answers: list[str] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(ISSUE), FakeHandle(PULL))
        answers.append(session.prompt("fix the bug"))

    outcome, calls = drive(flow, [turn("used tabs"), None, None])

    assert outcome == Succeeded()
    assert answers[-1] == "used tabs"
    assert summary(calls) == [
        ("fixer",),
        ("acted", ISSUE, "after a turn of fixer"),
        ("acted", PULL, "after a turn of fixer"),
    ]


def poll_of(call: PendingCall) -> JsonValue:
    assert call.poll is not None
    return call.poll(START, lambda at: None, lambda url, state, head: None)


def test_a_wait_reports_what_others_said_on_the_sessions_handles() -> None:
    heard = FakeHandle(
        PULL,
        (
            FeedbackItem("fixer", "I renamed it", PULL, "fixer"),
            FeedbackItem("reviewer", "looks wrong", PULL, "reviewer"),
            FeedbackItem("ann", "and add a test", PULL),
        ),
    )

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(heard, FakeHandle(ISSUE))
        session.run(until=approved(), max_rounds=1)

    outcome = engine.replay(flow, Run(uuid4(), WORK), START, [])

    # `approved` is still pending, and the session's own words are left out.
    assert isinstance(outcome, Suspended)
    assert outcome.call.name == "approved"
    assert poll_of(outcome.call) == {
        "kind": "feedback",
        "keep_since": False,
        "items": [
            {
                "author": "reviewer",
                "body": "looks wrong",
                "handle": PULL,
                "sender": "reviewer",
            },
            {
                "author": "ann",
                "body": "and add a test",
                "handle": PULL,
                "sender": None,
            },
        ],
    }


def test_a_wait_with_nothing_said_stays_pending() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(PULL))
        session.run(until=approved(), max_rounds=1)

    outcome = engine.replay(flow, Run(uuid4(), WORK), START, [])

    assert isinstance(outcome, Suspended)
    assert poll_of(outcome.call) is None


def test_handles_are_asked_before_a_check_that_takes_a_step() -> None:
    reviewer = Agent("reviewer", UnusedHarness())
    approval: JsonValue = {
        "message": "",
        "structured": {"approved": True, "comments": []},
    }

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(PULL))
        session.run(until=reviewer.approves("Is it right?", REPO), max_rounds=2)

    outcome, calls = drive(
        flow,
        [
            feedback("stop and rename it", PULL),
            turn("renamed"),
            None,
            PASSED,
            approval,
        ],
    )

    # What was said came first and took the round; the reviewer was asked
    # only once the handles had nothing new.
    assert outcome == Succeeded()
    assert [call.name for call in calls] == [
        "events",
        "fixer",
        "acted",
        "events",
        "reviewer",
    ]


def test_feedback_lets_a_workflow_decide_what_each_round_does() -> None:
    seen: list[str] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO, name="triage")
        rounds = session.feedback(until=approved(), max_rounds=2)
        for attempt, found in enumerate(rounds):
            if attempt == 0:
                seen.append(found.items[0].body)
                continue
            session.prompt(found)

    outcome, calls = drive(
        flow, [feedback("first"), feedback("second"), turn("did it"), PASSED]
    )

    assert outcome == Succeeded()
    assert seen[-1] == "first"
    assert [call.name for call in calls] == [
        "approved",
        "approved",
        "fixer",
        "approved",
    ]
    assert calls[2].args["session"] == "triage"


def test_run_fails_when_the_check_has_not_passed_after_max_rounds() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        fixer.session(REPO).run(until=approved(), max_rounds=1)

    outcome, _ = drive(flow, [feedback("one"), turn("did one"), feedback("two")])

    assert outcome == Failed("RoundsExhausted: still not passing after 1 rounds")


def test_run_cancels_the_run_when_the_check_says_stop() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        fixer.session(REPO).run(until=approved(), max_rounds=1)

    outcome, _ = drive(flow, [STOPPED])

    assert outcome == Cancelled()


def test_a_later_run_asks_again_for_what_a_passing_check_may_have_missed() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.run(until=approved(), max_rounds=1)
        acted("review", "took a while")
        session.run(until=approved(), max_rounds=1)

    outcome, calls = drive(flow, [PASSED, None, PASSED])

    assert outcome == Succeeded()
    assert [call.args["since"] for call in calls if call.kind == "wait"] == [
        START.isoformat(),
        START.isoformat(),
    ]


def test_a_later_wait_skips_feedback_the_session_was_already_given() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.run(until=approved(), max_rounds=1)
        session.run(until=approved(), max_rounds=1)

    outcome, calls = drive(flow, [feedback("first"), turn("did it"), PASSED, PASSED])

    assert outcome == Succeeded()
    assert [call.args["since"] for call in calls if call.kind == "wait"] == [
        START.isoformat(),
        finished_at(0).isoformat(),
        finished_at(0).isoformat(),
    ]


def test_a_turn_is_given_the_tools_of_the_sessions_handles() -> None:
    pull = PullRequest(REPO, 5, "https://github.com/acme/api/pull/5")

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        fixer.session(REPO).prompt("no handles")
        session = fixer.session(REPO)
        session.connect(pull)
        session.prompt("one pull request")

    _, calls = drive(flow, [turn("ok"), "c" * 40, turn("ok")])

    alone, _, connected = calls
    assert alone.args["tools"] == []
    [tool] = TypeAdapter(list[Tool]).validate_python(connected.args["tools"])
    assert (tool.name, tool.handle) == ("comment", PULL)
    assert tool.input_schema["required"] == ["body"]
    assert tool.bound == {
        "pr": TypeAdapter(PullRequest).dump_python(pull, mode="json"),
        "agent": "fixer",
    }


def test_a_session_refuses_two_tools_of_the_same_name() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(ISSUE, tool="note"), FakeHandle(PULL, tool="note"))
        session.prompt("fix the bug")

    outcome, _ = drive(flow, [])

    assert isinstance(outcome, Failed)
    assert "two tools the same name" in outcome.error


@dataclass(frozen=True)
class Plan:
    steps: list[str]


def test_prompt_returns_a_typed_result() -> None:
    plans: list[Plan] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(ISSUE))
        plans.append(session.prompt("plan it", returns=Plan))

    result = turn("{}", {"steps": ["a"]})
    outcome, calls = drive(flow, [result, None])

    assert outcome == Succeeded()
    assert plans[-1] == Plan(["a"])
    assert summary(calls) == [("fixer",), ("acted", ISSUE, "after a turn of fixer")]


def test_two_sessions_work_on_one_handle_at_the_same_time() -> None:
    general = Agent("general", UnusedHarness())
    security = Agent("security", UnusedHarness())

    def review(agent: Agent) -> None:
        session = agent.session(REPO)
        session.connect(FakeHandle(PULL))
        session.prompt("Review it.")
        session.run(until=approved(), max_rounds=3)

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        engine.parallel(lambda: review(general), lambda: review(security))

    run = Run(uuid4(), WORK)
    journal: list[CallRow] = []
    rounds: list[list[str]] = []
    results: dict[str, JsonValue] = {"acted": None, "approved": PASSED}
    outcome = engine.replay(flow, run, START, journal)
    while isinstance(outcome, Suspended):
        rounds.append([call.name for call in outcome.calls])
        journal.extend(
            CallRow(
                id=uuid4(),
                run_id=run.id,
                branch=call.branch,
                position=call.position,
                kind=call.kind,
                name=call.name,
                function=call.function,
                args=call.args,
                status="succeeded",
                result=results.get(call.name, turn("reviewed")),
                error=None,
                token_hash="",
                started_at=finished_at(call.position) - timedelta(seconds=30),
                finished_at=finished_at(call.position),
            )
            for call in outcome.calls
        )
        outcome = engine.replay(flow, run, START, journal)

    # Both agents' turns are pending at once, and so is each later call.
    assert outcome == Succeeded()
    assert rounds == [
        ["general", "security"],
        ["acted", "acted"],
        ["approved", "approved"],
    ]
