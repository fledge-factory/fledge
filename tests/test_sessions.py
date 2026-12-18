from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from pydantic import JsonValue

from fledge import engine
from fledge.agents import Agent
from fledge.builtin.triggers import GitHubIssues
from fledge.checks import Pending, Verdict, WaitContext, wait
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


@dataclass(frozen=True)
class FakeHandle:
    key: str

    def after_turn(self, session: Session) -> None:
        acted(self.key, f"after a turn of {session.agent.name}")

    def respond(self, session: Session, message: str) -> None:
        acted(self.key, f"reply from {session.agent.name}: {message}")


@wait
def approved(ctx: WaitContext) -> Verdict:
    del ctx
    return Pending()


def feedback(
    body: str, handle: str | None = None, sender: str | None = None
) -> JsonValue:
    return {
        "kind": "feedback",
        "items": [{"author": "ann", "body": body, "handle": handle, "sender": sender}],
    }


def turn(message: str, delivered: Sequence[str] = ()) -> JsonValue:
    return {"message": message, "structured": None, "delivered": list(delivered)}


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
        ("acted", PULL, "reply from fixer: renamed"),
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


def test_guidance_delivered_during_a_turn_is_answered_on_its_handle() -> None:
    answers: list[str] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(ISSUE), FakeHandle(PULL))
        answers.append(session.prompt("fix the bug"))

    outcome, calls = drive(flow, [turn("used tabs", [ISSUE, "web"]), None, None, None])

    assert outcome == Succeeded()
    assert answers[-1] == "used tabs"
    assert summary(calls) == [
        ("fixer",),
        ("acted", ISSUE, "after a turn of fixer"),
        ("acted", PULL, "after a turn of fixer"),
        ("acted", ISSUE, "reply from fixer: used tabs"),
    ]


def test_run_does_not_prompt_an_agent_with_its_own_words() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.connect(FakeHandle(PULL))
        session.run(until=approved(), max_rounds=1)

    outcome, calls = drive(
        flow,
        [
            feedback("I renamed it", PULL, sender="fixer"),
            feedback("looks wrong", PULL, sender="reviewer"),
            turn("fixed"),
            None,
            None,
            PASSED,
        ],
    )

    # The agent's own comment used no round and started no turn.
    assert outcome == Succeeded()
    assert [call.name for call in calls] == [
        "approved",
        "approved",
        "fixer",
        "acted",
        "acted",
        "approved",
    ]
    assert [call.args["since"] for call in calls if call.kind == "wait"] == [
        START.isoformat(),
        finished_at(0).isoformat(),
        finished_at(1).isoformat(),
    ]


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


def test_a_later_run_asks_for_feedback_since_the_earlier_one_returned() -> None:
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
        finished_at(0).isoformat(),
    ]
