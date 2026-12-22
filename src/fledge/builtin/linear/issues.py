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

_STATES = """
query($issue: String!) {
  issue(id: $issue) { team { states { nodes { id name } } } }
}
"""

_SET_STATE = """
mutation($issue: String!, $state: String!) {
  issueUpdate(id: $issue, input: {stateId: $state}) { success }
}
"""


class _Result(BaseModel):
    success: bool


class _CommentCreateData(BaseModel):
    comment_create: _Result = Field(alias="commentCreate")


class _State(BaseModel):
    id: str
    name: str


class _States(BaseModel):
    nodes: list[_State]


class _Team(BaseModel):
    states: _States


class _IssueTeam(BaseModel):
    team: _Team


class _StatesData(BaseModel):
    issue: _IssueTeam


class _IssueUpdateData(BaseModel):
    issue_update: _Result = Field(alias="issueUpdate")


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
            ),
            bind(
                set_status_tool,
                handle=self.key,
                name="set_issue_status",
                description=(
                    f"Move Linear issue {self.ref} to another status, named as "
                    'its team names it, such as "In Progress" or "In Review". '
                    "If the team has no status of that name the call fails "
                    "and lists the ones it has."
                ),
                issue=self,
            ),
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


def set_status_tool(issue: LinearIssue, status: str) -> ToolResult:
    """The issue's `set_issue_status` tool. It runs in the control plane."""
    linear = Linear()
    states = linear.query(
        _STATES, {"issue": issue.id}, Answer[_StatesData]
    ).issue.team.states.nodes
    wanted = [state for state in states if state.name.casefold() == status.casefold()]
    if not wanted:
        names = ", ".join(sorted(state.name for state in states))
        raise ValueError(
            f"the team of {issue.ref} has no status named {status!r}; it has: {names}"
        )
    data = linear.query(
        _SET_STATE,
        {"issue": issue.id, "state": wanted[0].id},
        Answer[_IssueUpdateData],
    )
    if not data.issue_update.success:
        raise RuntimeError(f"Linear did not move {issue.ref} to {wanted[0].name}")
    return ToolResult(f"moved {issue.ref} to {wanted[0].name}")
