"""Handles: the issues, pull requests and threads a session answers on."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from fledge.checks import FeedbackItem
    from fledge.sessions import Session
    from fledge.tools import Tool


@dataclass(frozen=True)
class Event:
    """Something a person did on a handle, as its integration reports it.

    However an integration learns of it, by polling or from a webhook, it
    reaches a run through `Store.add_guidance`.
    """

    handle: str
    """The key of the handle it happened on."""
    external_id: str
    """Identifies the event within its handle; the same event is stored once."""
    kind: str
    """Named by the integration, such as "comment"."""
    author: str
    body: str
    ref: str | None = None
    """What a reply to this event is addressed to, in the integration's terms."""
    answers: str | None = None
    """Set by the integration when the event answers a question an agent asked."""


def work_item_key(source_kind: str, external_id: str) -> str:
    """The handle key of a trigger's work item."""
    return f"{source_kind}:{external_id}"


class Handle(Protocol):
    """What a session needs from something it is connected to."""

    @property
    def key(self) -> str:
        """Stable for the resource, and equal to `Event.handle` of its events."""
        ...

    def events(self, session: "Session", since: "datetime") -> "Sequence[FeedbackItem]":
        """What was said on the handle after `since`, for the session to act on.

        Called by the control plane while the session waits, so it may do I/O.
        """
        ...

    def after_turn(self, session: "Session") -> None:
        """Called from a workflow after each of the session's turns."""
        ...

    def respond(self, session: "Session", message: str) -> None:
        """Post the session's reply to feedback that came from this handle."""
        ...

    def tools(self, session: "Session") -> "Sequence[Tool]":
        """What the session's agent can do on this handle during a turn."""
        ...
