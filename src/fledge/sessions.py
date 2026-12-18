"""Sessions: an agent at work in a repository, connected to where people respond."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, overload

from pydantic import TypeAdapter

from fledge import engine
from fledge.checks import (
    Check,
    Feedback,
    Passed,
    RoundsExhausted,
    Stopped,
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

    Feedback and guidance that come from a connected handle go to this agent,
    and its reply is posted back there.
    """

    agent: "Agent"
    repo: Repo
    handles: list[Handle] = field(default_factory=list)
    since: datetime | None = None
    """When `run` last returned. The next `run` asks its check for feedback
    from then on, so nothing given in between is missed."""
    awaiting: bool = False
    """Whether the latest turn ended because a tool asked a person something."""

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
            text, self.repo, schema, [handle.key for handle in self.handles], tools
        )
        self.awaiting = output.awaiting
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

    def run(self, *, until: Check, max_rounds: int) -> None:
        """Prompt the agent with the check's feedback, and with guidance from
        the connected handles, until the check passes.

        Raises RoundsExhausted if it has not passed after `max_rounds` rounds,
        and RunStopped if the check says the run should stop.
        """
        since = engine.clock() if self.since is None else self.since
        rounds = 0
        while True:
            with engine.answered_by([handle.key for handle in self.handles]):
                verdict = until.evaluate(since)
            if isinstance(verdict, Passed):
                break
            if isinstance(verdict, Stopped):
                raise RunStopped
            # Other sessions see what this agent writes on a shared handle;
            # this one must not be prompted with its own words.
            items = [item for item in verdict.items if item.sender != self.agent.name]
            if not items:
                since = engine.clock()
                continue
            verdict = Feedback(items)
            if rounds == max_rounds:
                raise RoundsExhausted(f"still not passing after {max_rounds} rounds")
            rounds += 1
            since = engine.clock()
            self.prompt(verdict)
        self.since = engine.clock()
