"""Triggers for one GitHub repository: labelled issues, and pull requests."""

from dataclasses import dataclass
from datetime import datetime

import httpx
from pydantic import BaseModel, Field, TypeAdapter

from fledge.builtin.github import api
from fledge.builtin.github.pulls import (
    PULL_REQUEST_KIND,
    Checks,
)
from fledge.core import WorkItem
from fledge.triggers import Comment, Source, TriggerCheckError


class _PullRequestLink(BaseModel):
    pass


class _Issue(BaseModel):
    number: int
    title: str
    body: str | None
    html_url: str
    pull_request: _PullRequestLink | None = None


class _CheckRollup(BaseModel):
    state: str


class _Commit(BaseModel):
    oid: str
    status_check_rollup: _CheckRollup | None = Field(alias="statusCheckRollup")


class _CommitNode(BaseModel):
    commit: _Commit


class _Commits(BaseModel):
    nodes: list[_CommitNode]


class _PullRequest(BaseModel):
    number: int
    title: str
    body: str
    url: str
    is_draft: bool = Field(alias="isDraft")
    commits: _Commits


class _PageInfo(BaseModel):
    has_next_page: bool = Field(alias="hasNextPage")
    end_cursor: str | None = Field(alias="endCursor")


class _PullRequests(BaseModel):
    page_info: _PageInfo = Field(alias="pageInfo")
    nodes: list[_PullRequest]


class _Repository(BaseModel):
    pull_requests: _PullRequests = Field(alias="pullRequests")


class _Data(BaseModel):
    repository: _Repository


class _GraphQLError(BaseModel):
    message: str


class _OpenPullRequests(BaseModel):
    data: _Data | None = None
    errors: list[_GraphQLError] = Field(default_factory=list)


_ISSUES = TypeAdapter(list[_Issue])
_COMMENTS = TypeAdapter(list[api.IssueComment])
_SOURCE = Source(kind="github.issue", label="GitHub issue")
_PULL_REQUEST_SOURCE = Source(kind=PULL_REQUEST_KIND, label="GitHub pull request")

# One request covers a page of pull requests with their CI state, where the
# REST API needs several requests per pull request.
_OPEN_PULL_REQUESTS = """
query($owner: String!, $name: String!, $labels: [String!], $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, labels: $labels, first: 100, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        title
        body
        url
        isDraft
        commits(last: 1) {
          nodes { commit { oid statusCheckRollup { state } } }
        }
      }
    }
  }
}
"""


def _check_label(label: str) -> None:
    # GitHub's REST API takes the labels filter as a comma-separated list, so
    # a comma would silently turn one label into several.
    if not label or "," in label:
        raise ValueError(f"label must be non-empty without commas, got {label!r}")


def _raise_for_access(response: httpx.Response, repo: str, action: str) -> None:
    if response.status_code == httpx.codes.UNAUTHORIZED:
        raise TriggerCheckError(
            "GitHub rejected GITHUB_TOKEN; it may be expired or revoked"
        )
    if response.status_code == httpx.codes.MOVED_PERMANENTLY:
        raise api.RepositoryMovedError(repo)
    # GitHub answers 404 rather than 403 for private repositories the
    # token cannot see, so a 404 cannot tell a typo from missing access.
    if response.status_code == httpx.codes.NOT_FOUND:
        raise TriggerCheckError(
            f"GitHub repository {repo} does not exist, or GITHUB_TOKEN cannot "
            f"{action} it (HTTP 404). Check the repo= in the workflow and "
            "the token's access to the repository."
        )
    if response.status_code == httpx.codes.FORBIDDEN:
        raise TriggerCheckError(
            f"GITHUB_TOKEN cannot {action} {repo} "
            f"(HTTP {response.status_code}). It needs Contents read/write, "
            "Issues read, Pull requests read/write and, to watch CI, Checks, "
            "Commit statuses and Actions read on the repository."
        )
    response.raise_for_status()


def _check_push(token: str, repo: str, transport: httpx.BaseTransport | None) -> None:
    with httpx.Client(
        base_url=api.GIT_URL,
        auth=httpx.BasicAuth("x-access-token", token),
        transport=transport,
    ) as client:
        # The ref advertisement git fetches before a push; GitHub answers
        # it only for credentials that may push.
        push = client.get(
            f"/{repo}.git/info/refs", params={"service": "git-receive-pack"}
        )
    _raise_for_access(push, repo, "push to")


def _human_comments(
    client: httpx.Client, repo: str, number: int, since: datetime
) -> list[Comment]:
    """Comments created after `since` by accounts that are not bots.

    `since` must be timezone-aware: GitHub timestamps are UTC.
    """
    if since.tzinfo is None:
        raise ValueError("since must be timezone-aware")
    # GitHub's `since` filters on updated_at, which still narrows the
    # transfer; created_at is checked below so edits to old comments
    # are not delivered again.
    pages = api.get_pages(
        client,
        f"/repos/{repo}/issues/{number}/comments",
        {"since": since.isoformat()},
    )
    return [
        Comment(
            external_id=str(comment.id),
            author=comment.user.login,
            body=comment.body,
        )
        for page in pages
        for comment in _COMMENTS.validate_json(page)
        if comment.created_at > since and comment.user.type != "Bot"
    ]


class GitHubIssuesTrigger:
    """Open issues in `repo` ("owner/name") carrying `label`.

    The token is read from GITHUB_TOKEN when the trigger is constructed; if it
    is unset or empty, construction raises MissingTokenError rather than
    falling back to unauthenticated requests, whose low rate limit and lack of
    private-repo access would surface later as confusing failures.

    `transport` exists so tests can replace the network; workflow code never
    passes it.
    """

    def __init__(
        self,
        repo: str,
        label: str,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = api.token()
        self._repo = repo
        self._label = label
        self._transport = transport

    def _client(self) -> httpx.Client:
        return api.client(self._token, self._transport)

    def _work_item(self, issue: _Issue) -> WorkItem:
        return WorkItem(
            external_id=str(issue.number),
            title=issue.title,
            body=issue.body or "",
            url=issue.html_url,
            repo_url=f"https://github.com/{self._repo}.git",
            ref=f"{self._repo}#{issue.number}",
        )

    def check(self) -> None:
        """Check GITHUB_TOKEN can read the repository and its issues and push.

        Pushing is checked because agents push and open pull requests with the
        same token; without it a run fails only after the agent has finished.
        Permission to open pull requests cannot be checked without opening one.
        """
        with self._client() as client:
            repo = client.get(f"/repos/{self._repo}")
            issues = client.get(f"/repos/{self._repo}/issues", params={"per_page": "1"})
        _raise_for_access(repo, self._repo, "see")
        _raise_for_access(issues, self._repo, "read the issues of")
        _check_push(self._token, self._repo, self._transport)

    def poll(self) -> list[WorkItem]:
        with self._client() as client:
            pages = api.get_pages(
                client,
                f"/repos/{self._repo}/issues",
                {"state": "open", "labels": self._label},
            )
        return [
            self._work_item(issue)
            for page in pages
            for issue in _ISSUES.validate_json(page)
            if issue.pull_request is None
        ]

    def poll_guidance(self, item_external_id: str, since: datetime) -> list[Comment]:
        with self._client() as client:
            return _human_comments(client, self._repo, int(item_external_id), since)


@dataclass(frozen=True)
class GitHubIssues:
    """Declares a GitHubIssuesTrigger in workflow code; see TriggerSpec."""

    repo: str
    label: str

    def __post_init__(self) -> None:
        api.check_repo(self.repo)
        _check_label(self.label)

    @property
    def source(self) -> Source:
        return _SOURCE

    @property
    def description(self) -> str:
        return f"watching {self.repo} for issues labelled {self.label}"

    def start(self) -> GitHubIssuesTrigger:
        return GitHubIssuesTrigger(self.repo, self.label)


class GitHubPullRequestsTrigger:
    """Open pull requests in `repo` that are out of draft, carrying `label` if given.

    Each work item is a whole pull request, so a push to one that already has
    a run is not new work. With `checks="passing"` a pull request qualifies
    once its head commit's checks pass. A head with no checks at all never
    qualifies: right after a push that is indistinguishable from CI not having
    registered yet. With `checks="any"` it qualifies whatever its checks say.

    The token and `transport` are as for GitHubIssuesTrigger.
    """

    def __init__(
        self,
        repo: str,
        label: str | None = None,
        checks: Checks = "passing",
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._token = api.token()
        self._repo = repo
        self._label = label
        self._checks: Checks = checks
        self._transport = transport

    def _client(self) -> httpx.Client:
        return api.client(self._token, self._transport)

    def check(self) -> None:
        """Check GITHUB_TOKEN can read the repository's pull requests and push.

        Pushing stands in for merging, which needs the same Contents write
        permission and cannot be checked without merging something.
        """
        with self._client() as client:
            repo = client.get(f"/repos/{self._repo}")
            pulls = client.get(f"/repos/{self._repo}/pulls", params={"per_page": "1"})
        _raise_for_access(repo, self._repo, "see")
        _raise_for_access(pulls, self._repo, "read the pull requests of")
        _check_push(self._token, self._repo, self._transport)

    def _page(self, client: httpx.Client, after: str | None) -> _PullRequests:
        owner, name = self._repo.split("/")
        response = client.post(
            "/graphql",
            json={
                "query": _OPEN_PULL_REQUESTS,
                "variables": {
                    "owner": owner,
                    "name": name,
                    "labels": None if self._label is None else [self._label],
                    "after": after,
                },
            },
        )
        response.raise_for_status()
        answer = _OpenPullRequests.model_validate_json(response.content)
        if answer.errors or answer.data is None:
            raise RuntimeError(
                f"GitHub did not list the pull requests of {self._repo}: "
                + "; ".join(error.message for error in answer.errors)
            )
        return answer.data.repository.pull_requests

    def _qualifies(self, pull: _PullRequest) -> bool:
        if pull.is_draft:
            return False
        if self._checks == "any":
            return True
        return any(
            node.commit.status_check_rollup is not None
            and node.commit.status_check_rollup.state == "SUCCESS"
            for node in pull.commits.nodes
        )

    def poll(self) -> list[WorkItem]:
        items: list[WorkItem] = []
        after: str | None = None
        with self._client() as client:
            while True:
                page = self._page(client, after)
                items += [
                    WorkItem(
                        external_id=str(pull.number),
                        title=pull.title,
                        body=pull.body,
                        url=pull.url,
                        repo_url=f"https://github.com/{self._repo}.git",
                        ref=f"{self._repo}#{pull.number}",
                    )
                    for pull in page.nodes
                    if self._qualifies(pull)
                ]
                if not page.page_info.has_next_page:
                    return items
                after = page.page_info.end_cursor

    def poll_guidance(self, item_external_id: str, since: datetime) -> list[Comment]:
        # The checks on a pull request report its conversation to each agent
        # waiting on it. InboxItem goes to one agent only, so reporting the
        # conversation here as well would deliver a comment twice to one
        # agent and not at all to another.
        del item_external_id, since
        return []


@dataclass(frozen=True)
class GitHubPullRequests:
    """Declares a GitHubPullRequestsTrigger in workflow code; see TriggerSpec."""

    repo: str
    label: str | None = None
    checks: Checks = "passing"

    def __post_init__(self) -> None:
        api.check_repo(self.repo)
        if self.label is not None:
            _check_label(self.label)
        if self.checks not in ("passing", "any"):
            raise ValueError(f"checks must be 'passing' or 'any', got {self.checks!r}")

    @property
    def source(self) -> Source:
        return _PULL_REQUEST_SOURCE

    @property
    def description(self) -> str:
        labelled = f" labelled {self.label}" if self.label is not None else ""
        return f"watching {self.repo} for pull requests{labelled}"

    def start(self) -> GitHubPullRequestsTrigger:
        return GitHubPullRequestsTrigger(self.repo, self.label, self.checks)
