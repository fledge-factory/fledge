"""Sessions: an agent at work in a repository, connected to where people respond."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Literal, overload

from pydantic import TypeAdapter

from fledge import engine
from fledge.checks import (
    Check,
    Feedback,
    FeedbackItem,
    Passed,
    RoundsExhausted,
    Stopped,
    evaluate_with,
    render_feedback,
)
from fledge.core import Repo
from fledge.engine import RunStopped
from fledge.evidence import Evidence, Note, RequiredEvidence, check_shape
from fledge.handles import Handle
from fledge.tools import Tool

if TYPE_CHECKING:
    from fledge.agents import Agent


@dataclass
class Session:
    """What `Agent.session` makes.

    What is said on a connected handle goes to this agent, which answers
    there with the handle's tools.
    """

    agent: "Agent"
    repo: Repo
    name: str
    """Names the conversation the agent keeps across turns, and what the
    session writes on its handles. Two sessions of a run need different names."""
    since: datetime
    """Up to when the session has been given what was said on its handles."""
    heard_since: datetime | None = None
    """Up to when the handles were heard, if later than `since`: a wait answered
    without being run keeps `since` but has heard the handles."""
    handles: list[Handle] = field(default_factory=list)
    seen: dict[str, str] = field(default_factory=dict)
    """What a handle last showed the session, by the handle's key. A handle
    sets it from a step's result, and reads it to tell what is new."""
    evidence: list[Evidence] = field(default_factory=list)

    def connect(self, *handles: Handle) -> None:
        self.handles.extend(handles)

    @overload
    def collect(
        self, name: str, *, required: Literal[False] = False
    ) -> Evidence[Note]: ...

    @overload
    def collect(
        self, name: str, *, required: Literal[True]
    ) -> RequiredEvidence[Note]: ...

    @overload
    def collect[T](
        self, name: str, shape: type[T], *, required: Literal[False] = False
    ) -> Evidence[T]: ...

    @overload
    def collect[T](
        self, name: str, shape: type[T], *, required: Literal[True]
    ) -> RequiredEvidence[T]: ...

    def collect(
        self, name: str, shape: type = Note, *, required: bool = False
    ) -> Evidence:
        """Let the agent record evidence called `name`, from its next turn on.

        `shape` is what it records: a dataclass or Pydantic model defined at
        module level. Without one it records a Note. Every version is shown on
        the run page.

        If it is `required`, every `prompt` and every round of `run` has to
        end with a new version. An agent that leaves it out is prompted again,
        and the turn fails if it still does.
        """
        check_shape(shape)
        kind = RequiredEvidence if required else Evidence
        collected = kind(name, shape)
        self.evidence.append(collected)
        return collected

    @overload
    def prompt(self, prompt: str | Feedback) -> str: ...

    @overload
    def prompt[T](self, prompt: str | Feedback, *, returns: type[T]) -> T: ...

    def prompt[T](
        self, prompt: str | Feedback, *, returns: type[T] | None = None
    ) -> str | T:
        """Run the agent until it yields, then let each connected handle act.

        The agent is given the tools of the connected handles, and what it
        says on a handle it says with them: its final message is returned to
        the workflow and posted nowhere.

        Returns what `Agent.prompt` returns.
        """
        text = render_feedback(prompt) if isinstance(prompt, Feedback) else prompt
        schema = None if returns is None else TypeAdapter(returns).json_schema()
        tools = self._named_once(
            [*self.tools(), *(evidence.tool() for evidence in self.evidence)]
        )
        for handle in self.handles:
            handle.before_turn(self)
        output = self.agent.turn(
            text,
            self.repo,
            schema,
            [handle.key for handle in self.handles],
            session=self.name,
            tools=tools,
            evidence=[evidence.collected() for evidence in self.evidence],
        )
        for evidence in self.evidence:
            evidence.recorded = output.evidence.get(evidence.name, evidence.recorded)
        for handle in self.handles:
            handle.after_turn(self)
        # After the handles, one of which may push the commit it is about.
        for evidence in self.evidence:
            if evidence.name in output.evidence:
                evidence.post()
        if returns is None:
            return output.message
        return TypeAdapter(returns).validate_python(output.structured)

    def tools(self) -> list[Tool]:
        """What the connected handles let the agent do in its next turn."""
        return self._named_once(
            [tool for handle in self.handles for tool in handle.tools(self)]
        )

    def _named_once(self, tools: list[Tool]) -> list[Tool]:
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError(
                f"this session gives its agent two tools the same name: {names}"
            )
        return tools

    def feedback(self, *, until: Check, max_rounds: int) -> Iterator[Feedback]:
        """Yield what the session should act on next, until the check passes:
        the check's feedback, and what was said on the connected handles.

        Raises RoundsExhausted if the check has not passed after `max_rounds`
        rounds, and RunStopped if it says the run should stop.
        """
        rounds = 0
        while True:
            with engine.answered_by([handle.key for handle in self.handles]):
                verdict = evaluate_with(
                    until,
                    self.since,
                    [self._hear(handle) for handle in self.handles],
                )
            if isinstance(verdict, Passed):
                return
            if isinstance(verdict, Stopped):
                raise RunStopped
            if verdict.keep_since:
                self.heard_since = engine.clock()
            else:
                self.since = engine.clock()
            if rounds == max_rounds:
                raise RoundsExhausted(f"still not passing after {max_rounds} rounds")
            rounds += 1
            yield verdict

    def run(self, *, until: Check, max_rounds: int) -> None:
        """Prompt the agent with each round of `feedback` until the check passes."""
        for feedback in self.feedback(until=until, max_rounds=max_rounds):
            self.prompt(feedback)

    def _hear(self, handle: Handle) -> "_Heard":
        return _Heard(self, handle)


@dataclass(frozen=True)
class _Heard:
    """What a handle reports to a session: everything but the session's own words,
    which other sessions on the same handle do receive."""

    session: Session
    handle: Handle

    def __call__(self, since: datetime) -> list[FeedbackItem]:
        if self.session.heard_since is not None:
            since = max(since, self.session.heard_since)
        return [
            item
            for item in self.handle.events(self.session, since)
            if item.sender != self.session.name
        ]
