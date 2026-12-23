"""The types and interfaces that workflow code and extensions use."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

from pydantic import JsonValue

from fledge.handles import Event
from fledge.harnesses import Usage

PullRequestState = Literal["draft", "open", "merged", "closed"]


@dataclass(frozen=True)
class WorkItem:
    external_id: str
    """Identifies the item to its trigger; never shown to people."""
    title: str
    body: str
    url: str | None
    repo_url: str
    ref: str | None = None
    """The short handle people use for the item, such as "acme/api#142"."""


@dataclass(frozen=True)
class Service:
    """A container started next to a step's container and removed with it.

    The step reaches it by `name`. With `ready_port` set, the step does not
    start until a TCP connection to that port succeeds.
    """

    name: str
    image: str
    command: Sequence[str] | None = None
    """Runs instead of the image's own command."""
    env: Mapping[str, str] = field(default_factory=dict)
    ready_port: int | None = None


@dataclass(frozen=True)
class Sandbox:
    """What a step's container gets besides the image: services and environment."""

    services: Sequence[Service] = ()
    env: Mapping[str, str] = field(default_factory=dict)


NO_SANDBOX = Sandbox()


@dataclass(frozen=True)
class Repo:
    url: str
    path: Path
    """A directory inside the run's workspace."""
    branch: str
    """The run's working branch, created by clone_repo."""
    base: str
    """The repository's default branch."""


@dataclass(frozen=True)
class Run:
    """What a workflow function is called with."""

    id: UUID
    work: WorkItem


class StepContext(Protocol):
    @property
    def run_id(self) -> UUID: ...

    @property
    def work(self) -> WorkItem: ...

    @property
    def workflow(self) -> str:
        """The name of the run's workflow."""
        ...

    @property
    def run_url(self) -> str | None:
        """The run's page, if the control plane knows its public address."""
        ...

    @property
    def workspace(self) -> Path:
        """Directory shared by all steps of the run."""
        ...

    def log(self, message: str) -> None: ...

    def agent_event(self, message: str) -> None: ...

    def claim_inbox(self, handles: Sequence[str]) -> list[Event]:
        """Undelivered guidance for a session connected to `handles`: what
        came from them, and from handles no session is connected to.
        Claiming marks it delivered."""
        ...

    def record_usage(self, agent: str, usage: Usage) -> None:
        """Add what one agent turn consumed to the run, against this step."""
        ...

    def record_evidence(
        self,
        name: str,
        value: JsonValue,
        schema: dict[str, JsonValue],
        commit: str | None,
    ) -> None:
        """Record evidence from the step itself, about `commit` if there is one."""
        ...

    def recorded_evidence(self, commit: str) -> Mapping[str, JsonValue]:
        """The last version of each piece of evidence recorded during this step
        since this was last called, by name. Marks them as being about `commit`."""
        ...

    def record_merge(self, at: datetime) -> None:
        """Record when the run's pull request merged."""
        ...

    def record_pull_request(
        self, url: str, state: PullRequestState, head: str | None = None
    ) -> None:
        """Record a pull request the run opened, or its new state, and its
        latest commit if that is known."""
        ...

    def record_evidence_post(self, name: str, pull_request_url: str) -> None:
        """Record that evidence called `name` is posted to a pull request."""
        ...
