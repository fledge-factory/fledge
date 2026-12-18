"""Sessions: an agent at work in a repository, connected to where people respond."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, overload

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
from fledge.handles import Handle

if TYPE_CHECKING:
    from fledge.agents import Agent


@dataclass
class Session:
    """What `Agent.session` makes.

    What is said on a connected handle goes to this agent, and its reply is
    posted back there.
    """

    agent: "Agent"
    repo: Repo
    name: str
    """Names the conversation the agent keeps across turns, and what the
    session writes on its handles. Two sessions of a run need different names."""
    since: datetime
    """Up to when the session has been given what was said on its handles."""
    handles: list[Handle] = field(default_factory=list)

    def connect(self, *handles: Handle) -> None:
        self.handles.extend(handles)

    @overload
    def prompt(self, prompt: str | Feedback) -> str: ...

    @overload
    def prompt[T](self, prompt: str | Feedback, *, returns: type[T]) -> T: ...

    def prompt[T](
        self, prompt: str | Feedback, *, returns: type[T] | None = None
    ) -> str | T:
        """Run the agent until it yields, then let each connected handle act.

        The agent is given the tools of the connected handles. Its final
        message is posted on each handle whose feedback or guidance the turn
        answered, unless the agent used one of that handle's tools during the
        turn, or `returns` is given: a typed result's final message is not
        written for a person.

        Returns what `Agent.prompt` returns.
        """
        if isinstance(prompt, Feedback):
            text = render_feedback(prompt)
            answered = {item.handle for item in prompt.items}
        else:
            text = prompt
            answered = set()
        schema = None if returns is None else TypeAdapter(returns).json_schema()
        tools = [tool for handle in self.handles for tool in handle.tools(self)]
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError(
                f"the handles of this session give two tools the same name: {names}"
            )
        output = self.agent.turn(
            text,
            self.repo,
            schema,
            [handle.key for handle in self.handles],
            session=self.name,
            tools=tools,
        )
        answered.update(output.delivered)
        if returns is None:
            answered.difference_update(output.used)
        else:
            answered.clear()
        # Every handle acts before any reply is posted, so a reply that says
        # the work is pushed is true by the time a person reads it.
        for handle in self.handles:
            handle.after_turn(self)
        for handle in self.handles:
            if handle.key in answered:
                handle.respond(self, output.message)
        if returns is None:
            return output.message
        return TypeAdapter(returns).validate_python(output.structured)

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
                    until, self.since, [self._hear(handle) for handle in self.handles]
                )
            self.since = engine.clock()
            if isinstance(verdict, Passed):
                return
            if isinstance(verdict, Stopped):
                raise RunStopped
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
        return [
            item
            for item in self.handle.events(self.session, since)
            if item.sender != self.session.name
        ]
