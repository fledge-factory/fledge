"""Agents: a harness with a sandbox and a session that lasts the run."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import overload

from pydantic import JsonValue, PydanticSchemaGenerationError, TypeAdapter

from fledge import engine, toolcall
from fledge.checks import (
    Check,
    Feedback,
    FeedbackItem,
    Passed,
    Settled,
    render_feedback,
)
from fledge.core import NO_SANDBOX, Repo, Sandbox, StepContext
from fledge.engine import step
from fledge.evidence import Collected, Recorded
from fledge.git import git, prepare_agent_git
from fledge.handles import Event
from fledge.harnesses import Harness, Turn
from fledge.sessions import Session
from fledge.tools import Tool

# How often an agent is asked again for evidence it left out.
MAX_REMINDERS = 2


@dataclass(frozen=True)
class Review:
    """What `Agent.approves` asks the agent to finish with."""

    approved: bool
    comments: list[str]


@dataclass(frozen=True)
class TurnOutput:
    message: str
    structured: JsonValue
    evidence: dict[str, Recorded] = field(default_factory=dict)
    """What the turn recorded, by name."""


@dataclass(frozen=True)
class AgentRef:
    """An agent as a step container receives it: enough to rebuild its harness."""

    name: str
    harness_type: str
    """`module:qualname` of the harness class."""
    harness: JsonValue
    """The harness instance, dumped by pydantic."""


@dataclass(frozen=True)
class Agent:
    """A named harness. The name keys the agent's session, so two agents that
    one run prompts need different names.

    The harness must be an instance of a module-level dataclass or Pydantic
    model: the step container rebuilds it from its fields.
    """

    name: str
    harness: Harness
    sandbox: Sandbox = NO_SANDBOX

    def __post_init__(self) -> None:
        self._ref()

    def _ref(self) -> AgentRef:
        harness_type = type(self.harness)
        try:
            adapter: TypeAdapter[object] = TypeAdapter(harness_type)
        except PydanticSchemaGenerationError as err:
            raise TypeError(
                f"the harness of agent {self.name!r} must be a dataclass or "
                f"Pydantic model so that a step container can rebuild it, "
                f"got {harness_type.__qualname__}"
            ) from err
        return AgentRef(
            self.name,
            engine.ref(harness_type),
            adapter.dump_python(self.harness, mode="json"),
        )

    @overload
    def prompt(self, prompt: str | Feedback, repo: Repo) -> str: ...

    @overload
    def prompt[T](
        self, prompt: str | Feedback, repo: Repo, *, returns: type[T]
    ) -> T: ...

    def prompt[T](
        self, prompt: str | Feedback, repo: Repo, *, returns: type[T] | None = None
    ) -> str | T:
        """Run the agent in `repo` until it yields.

        Returns its final message, or with `returns` (a dataclass or Pydantic
        model) the value of that type it finished with.
        """
        text = render_feedback(prompt) if isinstance(prompt, Feedback) else prompt
        schema = None if returns is None else TypeAdapter(returns).json_schema()
        output = self.turn(text, repo, schema, (), session=self.name)
        if returns is None:
            return output.message
        return TypeAdapter(returns).validate_python(output.structured)

    def turn(  # noqa: PLR0913 - one argument per thing a turn is given
        self,
        prompt: str,
        repo: Repo,
        schema: dict[str, JsonValue] | None,
        handles: Sequence[str],
        *,
        session: str,
        tools: Sequence[Tool] = (),
        evidence: Sequence[Collected] = (),
    ) -> TurnOutput:
        """Run the agent in `repo` until it yields, as the session named
        `session` and connected to `handles` does, with their `tools`.
        `evidence` is what some of the tools record.
        `schema` is the JSON Schema of its final answer, if any."""
        return run_turn.call_as(
            self.name,
            self.sandbox,
            self._ref(),
            prompt,
            repo,
            schema,
            handles=list(handles),
            session=session,
            tools=list(tools),
            evidence=list(evidence),
        )

    def session(self, repo: Repo, *, name: str | None = None) -> Session:
        """The agent at work in `repo`, to connect to the places it answers on.

        `name` defaults to the agent's name. A second session of the same
        agent in a run needs its own, or the two share one conversation.
        """
        return Session(self, repo, name or self.name, engine.clock())

    def approves(self, prompt: str, repo: Repo) -> Check:
        """A check that passes when the agent approves, with its comments as feedback."""
        return _Approval(self, prompt, repo)


@dataclass(frozen=True)
class _Approval:
    agent: Agent
    prompt: str
    repo: Repo

    def evaluate(self, since: datetime) -> Settled:
        del since
        review = self.agent.prompt(self.prompt, self.repo, returns=Review)
        if review.approved:
            return Passed()
        return Feedback([FeedbackItem(self.agent.name, c) for c in review.comments])


def _required_prompt(evidence: Sequence[Collected]) -> str:
    listed = ", ".join(f"{one.name!r} with {one.tool}" for one in evidence)
    return (
        f"\n\nBefore you finish, record {listed}, even if you have recorded it "
        "in an earlier turn. The turn fails without it."
    )


def _reminder(missing: Sequence[Collected]) -> str:
    listed = ", ".join(f"{one.name!r} with {one.tool}" for one in missing)
    return f"You finished without recording {listed}. Record it now."


def _inbox_prompt(events: list[Event]) -> str:
    messages = "\n\n".join(
        f"Message {number}:\n{event.body}"
        for number, event in enumerate(events, start=1)
    )
    return (
        "A person overseeing this work sent the following guidance. "
        "Take it into account and continue.\n\n" + messages
    )


@step
def run_turn(  # noqa: PLR0913 - one argument per thing a turn is given
    ctx: StepContext,
    agent: AgentRef,
    prompt: str,
    repo: Repo,
    schema: dict[str, JsonValue] | None,
    *,
    handles: list[str],
    session: str,
    tools: list[Tool],
    evidence: list[Collected],
) -> TurnOutput:
    """Prompt the agent, then keep going while guidance is waiting.

    `schema` is the JSON Schema its final answer must satisfy, if any.
    `session` names the conversation the turn continues, `handles` are the
    keys of the handles that session is connected to, and `tools` what those
    handles let the agent do. The agent is told the command that calls each
    one, so a harness needs no support for tools. The control plane runs a
    tool only if it is among the `tools` recorded for this step. `evidence`
    is what some of them record. If guidance arrives after the agent recorded
    what is required, it has to record it again: the guidance may have changed
    the work.
    """
    adapter: TypeAdapter[object] = TypeAdapter(engine.resolve_type(agent.harness_type))
    harness = adapter.validate_python(agent.harness)
    if not isinstance(harness, Harness):
        raise TypeError(f"{agent.harness_type} is not a harness")
    # Outside every repository, so an agent's session never ends up in a commit.
    home = ctx.workspace / "agents" / session
    state_dir = home / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    session_file = home / "session"
    session_id = session_file.read_text() if session_file.exists() else None
    prepare_agent_git()
    commands = f"\n\n{toolcall.offer(state_dir, tools)}" if tools else ""
    required = [one for one in evidence if one.required]
    if required:
        commands += _required_prompt(required)
    recorded: dict[str, Recorded] = {}
    missing = required
    reminders = 0
    try:
        while True:
            turn = harness.run_turn(
                Turn(prompt + commands, repo.path, state_dir, session_id, schema),
                ctx.agent_event,
            )
            session_id = turn.session_id
            session_file.write_text(session_id)
            # Recorded turn by turn, so that what earlier turns consumed is
            # kept if a later one fails the step.
            if turn.usage is not None:
                ctx.record_usage(agent.name, turn.usage)
            if evidence:
                new = _recorded(ctx, repo)
                recorded |= new
                missing = [one for one in missing if one.name not in new]
            guidance = ctx.claim_inbox(handles)
            if guidance:
                ctx.log(f"delivering {len(guidance)} guidance message(s) to the agent")
                prompt = _inbox_prompt(guidance)
                missing = required
                reminders = 0
            elif not missing:
                break
            elif reminders == MAX_REMINDERS:
                names = ", ".join(repr(one.name) for one in missing)
                raise RuntimeError(
                    f"agent {agent.name} finished without recording {names}"
                )
            else:
                prompt = _reminder(missing)
                reminders += 1
                ctx.log(f"reminding the agent: {prompt}")
    finally:
        toolcall.withdraw(state_dir)
    if schema is not None and turn.structured is None:
        raise RuntimeError(f"agent {agent.name} finished without a structured result")
    return TurnOutput(turn.final_message, turn.structured, recorded)


def _recorded(ctx: StepContext, repo: Repo) -> dict[str, Recorded]:
    """What was recorded since this was last called."""
    commit = git(repo.path, "rev-parse", "HEAD")
    return {
        name: Recorded(value, commit)
        for name, value in ctx.recorded_evidence(commit).items()
    }
