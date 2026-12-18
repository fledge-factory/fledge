"""Agents: a harness with a sandbox and a session that lasts the run."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import overload

from pydantic import JsonValue, PydanticSchemaGenerationError, TypeAdapter

from fledge import engine, toolserver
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
from fledge.git import prepare_agent_git
from fledge.handles import Event
from fledge.harnesses import Harness, Turn
from fledge.sessions import Session
from fledge.tools import Tool


@dataclass(frozen=True)
class Review:
    """What `Agent.approves` asks the agent to finish with."""

    approved: bool
    comments: list[str]


@dataclass(frozen=True)
class TurnOutput:
    message: str
    structured: JsonValue
    delivered: list[str] = field(default_factory=list)
    """The handle keys of the guidance the agent was given during the turn."""
    used: list[str] = field(default_factory=list)
    """The key of the handle of each tool the agent called during the turn."""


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
    ) -> TurnOutput:
        """Run the agent in `repo` until it yields, as the session named
        `session` and connected to `handles` does, with their `tools`.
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


def _guidance_prompt(events: list[Event]) -> str:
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
) -> TurnOutput:
    """Prompt the agent, then keep going while guidance is waiting.

    `schema` is the JSON Schema its final answer must satisfy, if any.
    `session` names the conversation the turn continues, `handles` are the
    keys of the handles that session is connected to, and `tools` what those
    handles let the agent do. The control plane runs a tool only if it is
    among the `tools` recorded for this step.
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
    delivered: list[str] = []
    used: list[str] = []
    while True:
        toolserver.clear_calls(state_dir)
        turn = harness.run_turn(
            Turn(prompt, repo.path, state_dir, session_id, schema, tools),
            ctx.agent_event,
        )
        session_id = turn.session_id
        session_file.write_text(session_id)
        # Recorded turn by turn, so that what earlier turns consumed is kept
        # if a later one fails the step.
        if turn.usage is not None:
            ctx.record_usage(agent.name, turn.usage)
        used += [call.handle for call in toolserver.calls(state_dir)]
        guidance = ctx.claim_guidance(handles)
        if not guidance:
            break
        ctx.log(f"delivering {len(guidance)} guidance message(s) to the agent")
        delivered += [event.handle for event in guidance]
        prompt = _guidance_prompt(guidance)
    if schema is not None and turn.structured is None:
        raise RuntimeError(f"agent {agent.name} finished without a structured result")
    return TurnOutput(turn.final_message, turn.structured, delivered, used)
