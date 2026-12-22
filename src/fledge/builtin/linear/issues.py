"""Linear issues as handles: a session connected to one answers on the issue."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, Field

from fledge.builtin.linear.api import Answer, Linear
from fledge.checks import FeedbackItem
from fledge.core import WorkItem
from fledge.handles import work_item_key
from fledge.sessions import Session
from fledge.tools import Tool, ToolResult, bind

ISSUE_KIND = "linear.issue"
"""The source kind of the Linear issues trigger, and the prefix of an issue's
handle key."""

_COMMENT_CREATE = """
mutation($issue: String!, $body: String!) {
  commentCreate(input: {issueId: $issue, body: $body}) { success }
}
"""


class _Result(BaseModel):
    success: bool


class _CommentCreateData(BaseModel):
    comment_create: _Result = Field(alias="commentCreate")


@dataclass(frozen=True)
class LinearIssue:
    """A Linear issue, and a handle a session can be connected to."""

    id: str
    ref: str
    """The identifier people use for it, such as "ENG-123"."""
    url: str | None

    @property
    def key(self) -> str:
        # The same key the Linear issues trigger's work item has, so the
        # comments that trigger polls reach a session connected to this issue.
        return work_item_key(ISSUE_KIND, self.id)

    def events(self, session: Session, since: datetime) -> Sequence[FeedbackItem]:
        """Nothing: the trigger that started the run already polls the issue's
        comments, and they reach the session under this handle's key."""
        del session, since
        return []

    def before_turn(self, session: Session) -> None:
        """Nothing: an issue has no state in the session's checkout."""

    def after_turn(self, session: Session) -> None:
        """Nothing: an issue has no state in the session's checkout."""

    def tools(self, session: Session) -> Sequence[Tool]:
        del session
        return [
            bind(
                comment_tool,
                handle=self.key,
                name="comment_on_issue",
                description=(
                    f"Post a comment on Linear issue {self.ref}. Use it to ask "
                    "the people following the issue a question you need "
                    "answered, to answer what they wrote there, and to tell "
                    "them what you did and how you checked it. Nothing else "
                    "you write is posted to the issue."
                ),
                issue=self,
            )
        ]


def issue(work: WorkItem) -> LinearIssue:
    """The Linear issue a run of the `LinearIssues` trigger is working on."""
    return LinearIssue(work.external_id, work.ref or work.external_id, work.url)


def comment_tool(issue: LinearIssue, body: str) -> ToolResult:
    """The issue's `comment_on_issue` tool. It runs in the control plane."""
    data = Linear().query(
        _COMMENT_CREATE, {"issue": issue.id, "body": body}, Answer[_CommentCreateData]
    )
    if not data.comment_create.success:
        raise RuntimeError(f"Linear did not create the comment on {issue.ref}")
    return ToolResult(f"commented on {issue.ref}")
