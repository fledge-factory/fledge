"""A trigger for labelled Linear issues, worked on in one GitHub repository."""

from dataclasses import dataclass
from datetime import datetime

import httpx
from pydantic import BaseModel, Field, JsonValue

from fledge.builtin.github import api as github
from fledge.builtin.linear.api import CLIENT_ID_ENV, Answer, Linear
from fledge.builtin.linear.issues import ISSUE_KIND
from fledge.core import WorkItem
from fledge.triggers import Comment, Source, TriggerCheckError

_SOURCE = Source(kind=ISSUE_KIND, label="Linear issue")

_TEAM = """
query($team: String!) {
  viewer { id }
  teams(filter: {key: {eq: $team}}, first: 1) {
    nodes { id states(first: 250) { nodes { name } } }
  }
}
"""

_VIEWER = """
query { viewer { id } }
"""

_ISSUES = """
query(
  $team: String!
  $label: String!
  $state: WorkflowStateFilter!
  $after: String
) {
  issues(
    filter: {
      team: {key: {eq: $team}}
      labels: {name: {eq: $label}}
      state: $state
    }
    first: 100
    after: $after
  ) {
    pageInfo { hasNextPage endCursor }
    nodes { id identifier title description url }
  }
}
"""

_UNFINISHED: JsonValue = {"type": {"nin": ["completed", "canceled"]}}

_COMMENTS = """
query($id: String!, $since: DateTimeOrDuration!, $after: String) {
  issue(id: $id) {
    comments(filter: {createdAt: {gt: $since}}, first: 100, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes { id body user { id name } }
    }
  }
}
"""


class _PageInfo(BaseModel):
    has_next_page: bool = Field(alias="hasNextPage")
    end_cursor: str | None = Field(alias="endCursor")


class _Viewer(BaseModel):
    id: str


class _ViewerData(BaseModel):
    viewer: _Viewer


class _State(BaseModel):
    name: str


class _States(BaseModel):
    nodes: list[_State]


class _Team(BaseModel):
    id: str
    states: _States


class _Teams(BaseModel):
    nodes: list[_Team]


class _TeamData(BaseModel):
    viewer: _Viewer
    teams: _Teams


class _Issue(BaseModel):
    id: str
    identifier: str
    title: str
    description: str | None
    url: str


class _Issues(BaseModel):
    page_info: _PageInfo = Field(alias="pageInfo")
    nodes: list[_Issue]


class _IssuesData(BaseModel):
    issues: _Issues


class _User(BaseModel):
    id: str
    name: str


class _Comment(BaseModel):
    id: str
    body: str
    user: _User | None
    """Null for comments posted by integrations."""


class _Comments(BaseModel):
    page_info: _PageInfo = Field(alias="pageInfo")
    nodes: list[_Comment]


class _IssueComments(BaseModel):
    comments: _Comments


class _CommentsData(BaseModel):
    issue: _IssueComments


class LinearIssuesTrigger:
    """Unfinished issues of the Linear team with key `team` carrying `label`.
    With `status`, only the issues in the team's status of that name.

    Runs work in the GitHub repository `repo` ("owner/name"). It acts as the
    Linear OAuth app whose credentials are read from LINEAR_CLIENT_ID and
    LINEAR_CLIENT_SECRET when the trigger is constructed.

    `transport` exists so tests can replace the network; workflow code never
    passes it.
    """

    def __init__(
        self,
        team: str,
        label: str,
        repo: str,
        status: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._linear = Linear(transport)
        self._team = team
        self._label = label
        self._repo = repo
        self._status = status
        self._own_id: str | None = None

    def check(self) -> None:
        """Check the app's credentials are accepted, it can see the team, and the
        team has the status."""
        data = self._linear.query(_TEAM, {"team": self._team}, Answer[_TeamData])
        self._own_id = data.viewer.id
        if not data.teams.nodes:
            raise TriggerCheckError(
                f"the Linear app {CLIENT_ID_ENV} names cannot see a team with key "
                f"{self._team!r}. Check the key, and the app's team access."
            )
        names = sorted(state.name for state in data.teams.nodes[0].states.nodes)
        if self._status is not None and self._status not in names:
            raise TriggerCheckError(
                f"the Linear team {self._team} has no status named "
                f"{self._status!r}; it has: {', '.join(names)}"
            )

    def _is_own(self, user: _User) -> bool:
        if self._own_id is None:
            self._own_id = self._linear.query(
                _VIEWER, {}, Answer[_ViewerData]
            ).viewer.id
        return user.id == self._own_id

    def poll(self) -> list[WorkItem]:
        items: list[WorkItem] = []
        after: str | None = None
        state: JsonValue = (
            _UNFINISHED if self._status is None else {"name": {"eq": self._status}}
        )
        while True:
            page = self._linear.query(
                _ISSUES,
                {
                    "team": self._team,
                    "label": self._label,
                    "state": state,
                    "after": after,
                },
                Answer[_IssuesData],
            ).issues
            items += [
                WorkItem(
                    external_id=issue.id,
                    title=issue.title,
                    body=issue.description or "",
                    url=issue.url,
                    repo_url=f"https://github.com/{self._repo}.git",
                    ref=issue.identifier,
                )
                for issue in page.nodes
            ]
            if not page.page_info.has_next_page:
                return items
            after = page.page_info.end_cursor

    def poll_guidance(self, item_external_id: str, since: datetime) -> list[Comment]:
        if since.tzinfo is None:
            raise ValueError("since must be timezone-aware")
        comments: list[Comment] = []
        after: str | None = None
        while True:
            page = self._linear.query(
                _COMMENTS,
                {"id": item_external_id, "since": since.isoformat(), "after": after},
                Answer[_CommentsData],
            ).issue.comments
            # The run's own agents comment as the same app, and those comments
            # must not come back to them as a person's guidance.
            comments += [
                Comment(
                    external_id=comment.id,
                    author=comment.user.name,
                    body=comment.body,
                )
                for comment in page.nodes
                if comment.user is not None and not self._is_own(comment.user)
            ]
            if not page.page_info.has_next_page:
                return comments
            after = page.page_info.end_cursor


@dataclass(frozen=True)
class LinearIssues:
    """Declares a LinearIssuesTrigger in workflow code; see TriggerSpec."""

    team: str
    label: str
    repo: str
    status: str | None = None

    def __post_init__(self) -> None:
        github.check_repo(self.repo)
        if not self.team:
            raise ValueError("team must be non-empty")
        if not self.label:
            raise ValueError("label must be non-empty")
        if self.status == "":
            raise ValueError("status must be non-empty")

    @property
    def source(self) -> Source:
        return _SOURCE

    @property
    def description(self) -> str:
        in_status = f" in status {self.status}" if self.status is not None else ""
        return (
            f"watching Linear team {self.team} for issues "
            f"labelled {self.label}{in_status}"
        )

    def start(self) -> LinearIssuesTrigger:
        return LinearIssuesTrigger(self.team, self.label, self.repo, self.status)
