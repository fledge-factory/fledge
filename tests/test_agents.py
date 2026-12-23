from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import JsonValue, TypeAdapter

from fledge import engine, toolcall
from fledge.agents import Agent, Review, run_turn
from fledge.builtin.triggers import GitHubIssues
from fledge.checks import Feedback, FeedbackItem, until
from fledge.control.store import CallRow
from fledge.core import PullRequestState, Repo, Run, Sandbox, WorkItem
from fledge.engine import (
    Failed,
    Outcome,
    PendingCall,
    Succeeded,
    Suspended,
    Workflow,
    workflow,
)
from fledge.git import git
from fledge.handles import Event
from fledge.harnesses import Turn, TurnResult, Usage
from fledge.tools import Tool
from fledge.wire import API_URL_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV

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
REPO_JSON: JsonValue = {
    "url": "https://github.com/acme/api",
    "path": "/w/repos/api",
    "branch": "fledge/abc",
    "base": "main",
}


@dataclass(frozen=True)
class Decision:
    docs_only: bool
    reason: str


def usage_of(turn_number: int) -> Usage:
    return Usage(
        model="claude-test",
        input_tokens=100 * turn_number,
        cached_input_tokens=10 * turn_number,
        output_tokens=turn_number,
        cost_usd=Decimal("0.25") * turn_number,
    )


# A step rebuilds the harness from its fields, so what the turns were asked is
# recorded here rather than on the instance.
TURNS: list[Turn] = []


@dataclass(frozen=True)
class FakeHarness:
    """Answers each turn in order; records what it was asked in TURNS."""

    structured: JsonValue = None
    fails_on_turn: int | None = None

    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        TURNS.append(turn)
        number = len(TURNS)
        if number == self.fails_on_turn:
            raise RuntimeError(f"turn {number} failed")
        on_event(f"turn {number}")
        return TurnResult(
            f"session-{number}", f"done {number}", self.structured, usage_of(number)
        )


def agent_json(
    name: str, structured: JsonValue = None, fails_on_turn: int | None = None
) -> JsonValue:
    return {
        "name": name,
        "harness_type": "test_agents:FakeHarness",
        "harness": {
            "structured": structured,
            "fails_on_turn": fails_on_turn,
        },
    }


def local_harness() -> FakeHarness:
    @dataclass(frozen=True)
    class Local(FakeHarness):
        pass

    return Local()


sandbox = Sandbox(env={"A": "1"})
implementer = Agent("implementer", FakeHarness(), sandbox=sandbox)
reviewer = Agent("reviewer", FakeHarness())


def turn_output(
    message: str,
    structured: JsonValue = None,
) -> dict[str, JsonValue]:
    return {"message": message, "structured": structured, "evidence": {}}


def comment(body: str, handle: str = "web") -> Event:
    return Event(handle, body, "ann", body)


def finished_at(position: int) -> datetime:
    return START + timedelta(minutes=position + 1)


def entry(run: Run, call: PendingCall, result: JsonValue) -> CallRow:
    return CallRow(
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
        calls.append(outcome.call)
        journal.append(entry(run, outcome.call, result))
    return engine.replay(flow, run, START, journal), calls


def test_prompt_runs_a_turn_step_and_returns_the_final_message() -> None:
    answers: list[str] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        answers.append(implementer.prompt("do it", REPO))

    outcome, [call] = drive(flow, [turn_output("did it")])

    assert outcome == Succeeded()
    assert answers[-1] == "did it"
    assert (call.kind, call.name, call.function, call.sandbox) == (
        "step",
        "implementer",
        "fledge.agents:run_turn",
        sandbox,
    )
    assert call.args == {
        "agent": agent_json("implementer"),
        "prompt": "do it",
        "repo": REPO_JSON,
        "schema": None,
        "handles": [],
        "session": "implementer",
        "tools": [],
        "evidence": [],
    }


def test_an_agent_refuses_a_harness_a_step_container_could_not_rebuild() -> None:
    class Opaque:
        def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
            raise NotImplementedError

    with pytest.raises(TypeError, match="module level"):
        Agent("local", local_harness())
    with pytest.raises(TypeError, match="dataclass or Pydantic model"):
        Agent("opaque", Opaque())


def test_prompt_with_feedback_renders_it() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        implementer.prompt(Feedback([FeedbackItem("ci", "tests fail")]), REPO)

    outcome = engine.replay(flow, Run(uuid4(), WORK), START, [])

    assert isinstance(outcome, Suspended)
    prompt = outcome.call.args["prompt"]
    assert isinstance(prompt, str)
    assert prompt.startswith("Address these findings")
    assert "From ci:\ntests fail" in prompt


def test_prompt_with_returns_gives_back_a_validated_value() -> None:
    decisions: list[Decision] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        decisions.append(implementer.prompt("decide", REPO, returns=Decision))

    outcome, [call] = drive(
        flow, [turn_output("{}", {"docs_only": True, "reason": "README only"})]
    )

    assert outcome == Succeeded()
    assert decisions[-1] == Decision(docs_only=True, reason="README only")
    assert call.args["schema"] == TypeAdapter(Decision).json_schema()


def test_prompt_with_returns_fails_the_run_on_a_value_of_the_wrong_shape() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        implementer.prompt("decide", REPO, returns=Decision)

    outcome, _ = drive(flow, [turn_output("{}", {"docs_only": "maybe"})])

    assert isinstance(outcome, Failed)
    assert outcome.error.startswith("ValidationError")


def test_approves_maps_comments_to_feedback_and_approval_to_passed() -> None:
    received: list[Feedback] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        received.clear()
        for found in until(reviewer.approves("review it", REPO), max_rounds=2):
            received.append(found)
            implementer.prompt(found, REPO)

    outcome, calls = drive(
        flow,
        [
            turn_output("no", {"approved": False, "comments": ["rename", "test"]}),
            turn_output("fixed"),
            turn_output("yes", {"approved": True, "comments": []}),
        ],
    )

    assert outcome == Succeeded()
    assert received == [
        Feedback([FeedbackItem("reviewer", "rename"), FeedbackItem("reviewer", "test")])
    ]
    assert [c.name for c in calls] == ["reviewer", "implementer", "reviewer"]
    assert calls[0].args["schema"] == TypeAdapter(Review).json_schema()
    assert calls[0].args["prompt"] == "review it"
    assert calls[0].sandbox == Sandbox()


@dataclass
class FakeContext:
    workspace: Path
    pending_inbox: list[list[Event]] = field(default_factory=list)
    claims: list[list[str]] = field(default_factory=list)
    work: WorkItem = WORK
    run_id: UUID = field(default_factory=uuid4)
    workflow: str = "tickets"
    run_url: str | None = None
    logs: list[str] = field(default_factory=list)
    agent_events: list[str] = field(default_factory=list)
    usages: list[tuple[str, Usage]] = field(default_factory=list)
    evidence: list[dict[str, JsonValue]] = field(default_factory=list)
    commits: list[str] = field(default_factory=list)

    def record_usage(self, agent: str, usage: Usage) -> None:
        self.usages.append((agent, usage))

    def record_evidence(
        self,
        name: str,
        value: JsonValue,
        schema: dict[str, JsonValue],
        commit: str | None,
    ) -> None:
        raise NotImplementedError

    def recorded_evidence(self, commit: str) -> Mapping[str, JsonValue]:
        self.commits.append(commit)
        return self.evidence.pop(0)

    def record_evidence_post(self, name: str, pull_request_url: str) -> None:
        raise NotImplementedError

    def record_merge(self, at: datetime) -> None:
        del at

    def record_pull_request(
        self, url: str, state: PullRequestState, head: str | None = None
    ) -> None:
        del url, state, head

    def log(self, message: str) -> None:
        self.logs.append(message)

    def agent_event(self, message: str) -> None:
        self.agent_events.append(message)

    def claim_inbox(self, handles: Sequence[str]) -> list[Event]:
        self.claims.append(list(handles))
        return self.pending_inbox.pop(0) if self.pending_inbox else []


def turn_args(
    workspace: Path,
    prompt: str,
    schema: JsonValue = None,
    structured: JsonValue = None,
) -> dict[str, JsonValue]:
    return {
        "agent": agent_json("dev", structured),
        "prompt": prompt,
        "repo": {
            "url": "https://github.com/acme/api",
            "path": str(workspace / "repos" / "api"),
            "branch": "fledge/abc",
            "base": "main",
        },
        "schema": schema,
        "handles": [],
        "session": "dev",
        "tools": [],
        "evidence": [],
    }


@pytest.fixture
def ctx(tmp_path: Path) -> FakeContext:
    TURNS.clear()
    return FakeContext(tmp_path)


def test_run_turn_starts_a_session_and_resumes_it_next_time(ctx: FakeContext) -> None:
    first = run_turn.execute(ctx, turn_args(ctx.workspace, "start"))
    second = run_turn.execute(ctx, turn_args(ctx.workspace, "continue"))

    home = ctx.workspace / "agents" / "dev"
    assert first == turn_output("done 1")
    assert second == turn_output("done 2")
    assert [(t.prompt, t.session_id) for t in TURNS] == [
        ("start", None),
        ("continue", "session-1"),
    ]
    assert (home / "session").read_text() == "session-2"
    assert all(t.state_dir == home / "state" for t in TURNS)
    assert (home / "state").is_dir()
    assert all(t.workdir == ctx.workspace / "repos" / "api" for t in TURNS)
    assert all(t.output_schema is None for t in TURNS)
    assert ctx.agent_events == ["turn 1", "turn 2"]


def test_run_turn_delivers_guidance_as_more_turns_in_the_session(
    ctx: FakeContext,
) -> None:
    issue = "linear.issue:1"
    ctx.pending_inbox = [
        [comment("use tabs"), comment("add a test", issue)],
        [comment("and docs")],
        [],
        [comment("later")],
    ]
    args = turn_args(ctx.workspace, "start")
    args["handles"] = [issue]

    result = run_turn.execute(ctx, args)

    assert result == turn_output("done 3")
    assert ctx.claims == [[issue]] * 3
    assert [t.session_id for t in TURNS] == [None, "session-1", "session-2"]
    assert "Message 1:\nuse tabs\n\nMessage 2:\nadd a test" in TURNS[1].prompt
    assert "Message 1:\nand docs" in TURNS[2].prompt
    assert ctx.pending_inbox == [[comment("later")]]


def test_run_turn_gives_the_harness_the_schema_and_returns_its_answer(
    ctx: FakeContext,
) -> None:
    schema = TypeAdapter(Decision).json_schema()
    answer: JsonValue = {"docs_only": False, "reason": "code"}

    result = run_turn.execute(ctx, turn_args(ctx.workspace, "decide", schema, answer))

    assert result == turn_output("done 1", answer)
    [turn] = TURNS
    assert turn.output_schema == schema


def test_run_turn_fails_without_a_structured_result(ctx: FakeContext) -> None:
    schema = TypeAdapter(Review).json_schema()
    with pytest.raises(RuntimeError, match="without a structured result"):
        run_turn.execute(ctx, turn_args(ctx.workspace, "review", schema))


def test_run_turn_records_the_usage_of_every_turn(ctx: FakeContext) -> None:
    ctx.pending_inbox = [[comment("use tabs")]]

    run_turn.execute(ctx, turn_args(ctx.workspace, "start"))

    assert ctx.usages == [("dev", usage_of(1)), ("dev", usage_of(2))]


def test_run_turn_keeps_the_usage_of_earlier_turns_when_a_later_one_fails(
    ctx: FakeContext,
) -> None:
    ctx.pending_inbox = [[comment("use tabs")]]
    args = turn_args(ctx.workspace, "start")
    args["agent"] = agent_json("dev", fails_on_turn=2)

    with pytest.raises(RuntimeError, match="turn 2 failed"):
        run_turn.execute(ctx, args)

    assert ctx.usages == [("dev", usage_of(1))]


def checked_out(ctx: FakeContext) -> str:
    """Make the turns' repository a real one, and return its commit."""
    path = ctx.workspace / "repos" / "api"
    path.mkdir(parents=True)
    git(path, "init")
    identity = ("-c", "user.name=Seeder", "-c", "user.email=seed@example.com")
    git(path, *identity, "commit", "--allow-empty", "--message", "one")
    return git(path, "rev-parse", "HEAD")


def demo_args(ctx: FakeContext, *, required: bool) -> dict[str, JsonValue]:
    demo: JsonValue = {"name": "Demo", "tool": "record_demo", "required": required}
    return turn_args(ctx.workspace, "start") | {"evidence": [demo]}


def demo(body: str) -> dict[str, JsonValue]:
    return {"Demo": {"body": body}}


def test_run_turn_returns_what_the_agent_recorded_with_the_commit_it_ended_on(
    ctx: FakeContext,
) -> None:
    head = checked_out(ctx)
    ctx.pending_inbox = [[comment("use tabs")]]
    ctx.evidence = [demo("It works."), {}]

    output = run_turn.execute(ctx, demo_args(ctx, required=False))

    assert output == turn_output("done 2") | {
        "evidence": {"Demo": {"value": {"body": "It works."}, "commit": head}}
    }
    assert ctx.commits == [head, head]


def test_run_turn_asks_again_for_required_evidence_the_agent_left_out(
    ctx: FakeContext,
) -> None:
    checked_out(ctx)
    ctx.evidence = [{}, demo("It works.")]

    output = run_turn.execute(ctx, demo_args(ctx, required=True))

    assert isinstance(output, dict)
    assert output["message"] == "done 2"
    assert "Before you finish, record 'Demo' with record_demo" in TURNS[0].prompt
    assert "You finished without recording 'Demo'" in TURNS[1].prompt
    assert TURNS[1].session_id == "session-1"


def test_run_turn_fails_when_reminders_do_not_get_the_evidence(
    ctx: FakeContext,
) -> None:
    checked_out(ctx)
    ctx.evidence = [{}, {}, {}]

    with pytest.raises(RuntimeError, match="without recording 'Demo'"):
        run_turn.execute(ctx, demo_args(ctx, required=True))

    assert len(TURNS) == 3


def test_run_turn_requires_the_evidence_again_after_guidance(ctx: FakeContext) -> None:
    checked_out(ctx)
    ctx.pending_inbox = [[comment("use tabs")]]
    ctx.evidence = [demo("spaces"), {}, demo("tabs")]

    output = run_turn.execute(ctx, demo_args(ctx, required=True))

    assert isinstance(output, dict)
    assert output["message"] == "done 3"
    assert "use tabs" in TURNS[1].prompt
    assert "You finished without recording 'Demo'" in TURNS[2].prompt
    assert "tabs" in str(output["evidence"])


def tool_json(name: str, handle: str) -> JsonValue:
    tool = Tool(name, f"The {name} tool.", {"type": "object"}, handle, "x:y", {})
    return TypeAdapter(Tool).dump_python(tool, mode="json")


def test_run_turn_tells_the_agent_its_tools_commands_in_every_turn(
    monkeypatch: pytest.MonkeyPatch, ctx: FakeContext
) -> None:
    monkeypatch.setenv(API_URL_ENV, "http://control-plane")
    monkeypatch.setenv(STEP_RUN_ID_ENV, str(uuid4()))
    monkeypatch.setenv(STEP_TOKEN_ENV, "step-credential")
    ctx.pending_inbox = [[comment("add tests")]]
    args = turn_args(ctx.workspace, "start") | {
        "tools": [tool_json("comment", "github.pull_request:5")],
    }

    output = run_turn.execute(ctx, args)

    state_dir = ctx.workspace / "agents" / "dev" / "state"
    command = f"{toolcall.command_path()} tool {state_dir} comment"
    assert [command in turn.prompt for turn in TURNS] == [True, True]
    assert TURNS[0].prompt.startswith("start\n\n")
    assert output == turn_output("done 2")
    # The step's credential does not stay in the workspace after the step.
    assert not (state_dir / "fledge_toolcall.json").exists()
