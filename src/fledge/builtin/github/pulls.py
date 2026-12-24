"""Pull requests: an agent opens and updates them, Fledge verifies and watches them.

The functions that talk to GitHub take an httpx.Client, so that tests can give
them one with a mock transport; the steps and waits around them build the
real client with api.client from GITHUB_TOKEN.
"""

import fcntl
import logging
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, overload

import httpx
from pydantic import BaseModel, Field, TypeAdapter

from fledge import engine
from fledge.agents import Agent
from fledge.builtin.github import api
from fledge.checks import (
    Feedback,
    FeedbackItem,
    Passed,
    Pending,
    Stopped,
    Verdict,
    WaitContext,
    wait,
)
from fledge.core import PullRequestState, Repo, StepContext, WorkItem
from fledge.engine import RunStopped, step
from fledge.evidence import slug
from fledge.git import clone, git
from fledge.handles import work_item_key
from fledge.sessions import Session
from fledge.tools import Tool, ToolResult, bind

logger = logging.getLogger(__name__)

NO_CHECKS_GRACE = timedelta(minutes=2)
"""How long after a wait begins a pull request may have no checks at all
before it counts as having none, rather than CI not having registered yet."""

NO_WORKFLOWS_GRACE = timedelta(seconds=15)
"""NO_CHECKS_GRACE for a head commit with no GitHub Actions workflows. CI run
by other services still gets this long to report a first status."""

CI_POLL_INTERVAL = timedelta(seconds=10)
"""How often `checks_green` is polled. Shorter than the control plane's
interval, so a run moves on soon after CI finishes; `merged`, which makes more
requests per poll and waits on people, keeps the control plane's interval."""

LOG_TAIL_LINES = 50

_LOG_ERROR = "##[error]"
"""Marks an error in a GitHub Actions log. A failed step's output ends with one."""

_LOG_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT")
"""Starts every line GitHub Actions logs itself."""

PULL_REQUEST_KIND = "github.pull_request"
"""The source kind of the pull requests trigger, and the prefix of a pull
request's handle key."""

_FAILED_CONCLUSIONS = frozenset(
    {"failure", "timed_out", "cancelled", "action_required", "startup_failure"}
)
_FAILED_STATES = frozenset({"failure", "error"})

_GITHUB_REPO_URL = re.compile(
    r"https://github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?/?"
)

_MARK_READY = """
mutation($id: ID!) {
  markPullRequestReadyForReview(input: {pullRequestId: $id}) {
    pullRequest { isDraft }
  }
}
"""


@dataclass(frozen=True)
class PullRequest:
    """A pull request, and a handle a session can be connected to."""

    repo: Repo
    number: int
    url: str
    """The pull request's page on GitHub."""

    @property
    def key(self) -> str:
        # The same key the pull requests trigger's work item has, so comments
        # that trigger polls reach a session connected to this pull request.
        return work_item_key(PULL_REQUEST_KIND, str(self.number))

    @property
    def branch(self) -> "Branch":
        """The handle of the pull request's head branch, for a session whose
        commits belong on it."""
        return Branch(self.repo)

    def events(self, session: Session, since: datetime) -> Sequence[FeedbackItem]:
        with api.client(api.token()) as client:
            return [
                *pushed_since(client, self, session.seen.get(self.key)),
                *said(client, self, since),
            ]

    def before_turn(self, session: Session) -> None:
        # A session that pushes to the branch has the head already: it is what
        # the session committed, and moving its checkout could discard work.
        if self.branch in session.handles:
            return
        # Nothing this session leaves uncommitted is pushed anywhere, and
        # another session reviewing in the same checkout may be mid-turn.
        head = checkout_head(self, discard=True)
        if head is not None:
            session.seen[self.key] = head

    def after_turn(self, session: Session) -> None:
        """Nothing: reading and answering a pull request does not push to it."""

    def post_evidence(self, name: str, body: str, commit: str | None) -> None:
        post_evidence(self, name, body, commit)

    def tools(self, session: Session) -> Sequence[Tool]:
        return [
            bind(
                comment_tool,
                handle=self.key,
                name="comment",
                description=(
                    f"Post a comment in the conversation of pull request "
                    f"#{self.number} ({self.url}). Use it to answer reviews "
                    "and comments made there, and to tell the people following "
                    "the pull request something. Nothing else you write is "
                    "posted."
                ),
                pr=self,
                agent=session.name,
            )
        ]


@dataclass(frozen=True)
class Branch:
    """A branch on origin that a session's commits are pushed to after each turn.

    `open_pull_request` connects it to the session that opened the pull
    request. A session that works on a pull request it did not open connects
    `pr.branch` itself.
    """

    repo: Repo

    @property
    def key(self) -> str:
        return f"github.branch:{self.repo.url}:{self.repo.branch}"

    def events(self, session: Session, since: datetime) -> Sequence[FeedbackItem]:
        del session, since
        return []

    def before_turn(self, session: Session) -> None:
        """Nothing: the session's own commits are what the branch gets."""

    def after_turn(self, session: Session) -> None:
        # Fledge pushes what needs no judgement. The agent is asked only when
        # there is uncommitted work or origin has commits to merge.
        if push_commits(self.repo) == "needs_agent":
            _push(session.agent, self.repo, session.name, session.tools())

    def tools(self, session: Session) -> Sequence[Tool]:
        del session
        return []


class _Head(BaseModel):
    sha: str
    ref: str


class _Base(BaseModel):
    ref: str


class _PullRequest(BaseModel):
    number: int
    html_url: str
    node_id: str
    state: Literal["open", "closed"]
    draft: bool
    merged_at: datetime | None
    head: _Head
    base: _Base
    mergeable: bool | None = None
    """None while GitHub is still working it out, and in pull request lists."""

    @property
    def summary(self) -> PullRequestState:
        if self.merged_at is not None:
            return "merged"
        if self.state == "closed":
            return "closed"
        return "draft" if self.draft else "open"


class _Message(BaseModel):
    message: str


class _App(BaseModel):
    slug: str


class _CheckOutput(BaseModel):
    title: str | None
    summary: str | None


class _CheckRun(BaseModel):
    id: int
    name: str
    status: str
    conclusion: str | None
    details_url: str | None
    output: _CheckOutput
    app: _App | None


class _CheckRunPage(BaseModel):
    check_runs: list[_CheckRun]


class _WorkflowRun(BaseModel):
    id: int
    status: str | None


class _WorkflowRunPage(BaseModel):
    workflow_runs: list[_WorkflowRun]


class _Job(BaseModel):
    id: int
    name: str
    status: str
    conclusion: str | None
    html_url: str | None


class _JobPage(BaseModel):
    jobs: list[_Job]


class _Status(BaseModel):
    context: str
    state: str
    description: str | None
    target_url: str | None


class _CombinedStatusPage(BaseModel):
    statuses: list[_Status]


class _Review(BaseModel):
    user: api.User
    body: str | None
    state: str
    submitted_at: datetime | None


class _ReviewComment(BaseModel):
    user: api.User
    body: str
    path: str
    line: int | None
    original_line: int | None
    created_at: datetime


class _ContentEntry(BaseModel):
    name: str


class _GraphQLError(BaseModel):
    message: str


class _GraphQLResponse(BaseModel):
    errors: list[_GraphQLError] = Field(default_factory=list)


_PULLS = TypeAdapter(list[_PullRequest])
_REVIEWS = TypeAdapter(list[_Review])
_REVIEW_COMMENTS = TypeAdapter(list[_ReviewComment])
_ISSUE_COMMENTS = TypeAdapter(list[api.IssueComment])
_DIRECTORY = TypeAdapter(list[_ContentEntry])


def _github_repo(repo_url: str) -> tuple[str, str]:
    match = _GITHUB_REPO_URL.fullmatch(repo_url)
    if match is None:
        raise ValueError(
            f"{repo_url!r} is not a GitHub repository URL "
            "(expected https://github.com/<owner>/<repo>)"
        )
    return match["owner"], match["repo"]


def _open_prompt(repo: Repo, ticket_url: str | None, *, draft: bool) -> str:
    kind = "draft pull request" if draft else "pull request"
    flag = " --draft" if draft else ""
    reference = (
        "" if ticket_url is None else f" Reference the ticket it resolves: {ticket_url}"
    )
    return f"""\
Publish your work as a {kind}:

1. Commit any uncommitted work on the branch {repo.branch}. Stay on that branch.
2. Push {repo.branch} to origin.
3. Open a {kind} from {repo.branch} into {repo.base} with
   `gh pr create --head {repo.branch} --base {repo.base}{flag}`. Give it a
   title and a description of the change.{reference}

git and gh are already authenticated. Afterwards Fledge checks that the working
tree is clean, that {repo.branch} on origin is your local HEAD, and that the
pull request is open.
"""


def _push_prompt(repo: Repo) -> str:
    return f"""\
Push your work on the branch {repo.branch}:

1. Fetch {repo.branch} from origin. If it has commits you do not have (a person
   may have pushed to it), merge them in and resolve any conflicts.
2. Commit any uncommitted work.
3. Push {repo.branch} to origin.

git and gh are already authenticated. Afterwards Fledge checks that the working
tree is clean and that {repo.branch} on origin is your local HEAD.
"""


def check_pushed(repo: Repo, token: str) -> None:
    """Raise RuntimeError unless the work is committed and on origin."""
    status = git(repo.path, "status", "--porcelain")
    if status:
        raise RuntimeError(
            f"the working tree of {repo.path} has uncommitted changes:\n{status}"
        )
    local = git(repo.path, "rev-parse", "HEAD")
    remote = git(
        repo.path, "ls-remote", "origin", f"refs/heads/{repo.branch}", token=token
    )
    if not remote:
        raise RuntimeError(f"branch {repo.branch} does not exist on origin")
    remote_sha = remote.split()[0]
    if remote_sha != local:
        raise RuntimeError(
            f"{repo.branch} on origin is at {remote_sha}, "
            f"but the local HEAD is at {local}"
        )


PushOutcome = Literal["unchanged", "pushed", "needs_agent"]


def push_fast_forward(repo: Repo, token: str) -> PushOutcome:
    """Push the branch's new commits when that needs no judgement.

    "needs_agent" means there is uncommitted work, or origin has commits the
    local branch lacks, and an agent has to commit or merge first.
    """
    if git(repo.path, "status", "--porcelain"):
        return "needs_agent"
    ref = f"refs/heads/{repo.branch}"
    local = git(repo.path, "rev-parse", "HEAD")
    remote = git(repo.path, "ls-remote", "origin", ref, token=token)
    if remote:
        remote_sha = remote.split()[0]
        if remote_sha == local:
            return "unchanged"
        git(repo.path, "fetch", "origin", ref, token=token)
        if git(repo.path, "rev-list", "--count", f"{local}..{remote_sha}") != "0":
            return "needs_agent"
    git(repo.path, "push", "origin", f"HEAD:{ref}", token=token)
    return "pushed"


@step
def push_commits(ctx: StepContext, repo: Repo) -> PushOutcome:
    outcome = push_fast_forward(repo, api.token())
    ctx.log(f"{repo.branch}: {outcome}")
    return outcome


def find_pull_request(client: httpx.Client, repo: Repo) -> PullRequest:
    """The one open pull request from the repository's working branch."""
    owner, name = _github_repo(repo.url)
    head = f"{owner}:{repo.branch}"
    pages = api.get_pages(
        client, f"/repos/{owner}/{name}/pulls", {"head": head, "state": "open"}
    )
    found = [pull for page in pages for pull in _PULLS.validate_json(page)]
    if len(found) != 1:
        raise RuntimeError(
            f"expected one open pull request from {head}, found {len(found)}"
        )
    return PullRequest(repo, found[0].number, found[0].html_url)


@step
def verify_opened(ctx: StepContext, repo: Repo) -> PullRequest:
    token = api.token()
    check_pushed(repo, token)
    with api.client(token) as client:
        pull = find_pull_request(client, repo)
        state = _pull_request(client, pull)
        ctx.record_pull_request(pull.url, state.summary, state.head.sha)
    ctx.log(f"verified {repo.branch} is pushed and {pull.url} is open")
    return pull


@step
def verify_pushed(ctx: StepContext, repo: Repo) -> None:
    check_pushed(repo, api.token())
    ctx.log(f"verified {repo.branch} is pushed")


@overload
def open_pull_request(
    agent: Agent, repo: Repo, *, draft: bool = False
) -> PullRequest: ...


@overload
def open_pull_request(agent: Session, *, draft: bool = False) -> PullRequest: ...


def open_pull_request(
    agent: Agent | Session, repo: Repo | None = None, *, draft: bool = False
) -> PullRequest:
    """Have the agent push its branch and open a pull request, then find it.

    Given a session, the agent and the repository are the session's, and the
    session is connected to the pull request's branch: its later commits are
    pushed after each turn.
    """
    ticket_url = engine.current_run().work.url
    if isinstance(agent, Session):
        session = agent
        prompt = _open_prompt(session.repo, ticket_url, draft=draft)
        session.agent.turn(
            prompt,
            session.repo,
            None,
            (),
            session=session.name,
            tools=session.tools(),
        )
        pr = verify_opened(session.repo)
        session.connect(pr.branch)
        return pr
    if repo is None:
        raise TypeError("open_pull_request needs the repository the agent worked in")
    agent.prompt(_open_prompt(repo, ticket_url, draft=draft), repo)
    return verify_opened(repo)


def push(agent: Agent, pr: PullRequest) -> None:
    """Have the agent merge in the remote branch and push, then verify it did."""
    _push(agent, pr.repo, agent.name)


def _push(agent: Agent, repo: Repo, session: str, tools: Sequence[Tool] = ()) -> None:
    agent.turn(_push_prompt(repo), repo, None, (), session=session, tools=tools)
    verify_pushed(repo)


def _pull_request(client: httpx.Client, pr: PullRequest) -> _PullRequest:
    owner, name = _github_repo(pr.repo.url)
    response = client.get(f"/repos/{owner}/{name}/pulls/{pr.number}")
    response.raise_for_status()
    return _PullRequest.model_validate_json(response.content)


def ready_for_review(client: httpx.Client, pr: PullRequest) -> None:
    state = _pull_request(client, pr)
    if not state.draft:
        return
    # The REST API cannot take a pull request out of draft.
    response = client.post(
        "/graphql", json={"query": _MARK_READY, "variables": {"id": state.node_id}}
    )
    response.raise_for_status()
    errors = _GraphQLResponse.model_validate_json(response.content).errors
    if errors:
        raise RuntimeError(
            f"GitHub did not mark {pr.url} ready for review: "
            + "; ".join(error.message for error in errors)
        )


@step
def mark_ready(ctx: StepContext, pr: PullRequest) -> None:
    with api.client(api.token()) as client:
        ready_for_review(client, pr)
    ctx.record_pull_request(pr.url, "open")
    ctx.log(f"marked {pr.url} ready for review")


_COMMENT_KEY = re.compile(r"[\w.-]+")
_UNMERGEABLE = frozenset({httpx.codes.METHOD_NOT_ALLOWED, httpx.codes.CONFLICT})


Checks = Literal["passing", "any"]


def pull_request_number(external_id: str) -> int:
    if not external_id.isdecimal():
        raise ValueError(
            f"work item {external_id!r} is not a pull request; "
            "use the GitHubPullRequests trigger"
        )
    return int(external_id)


@step
def checkout_pull_request(ctx: StepContext, work: WorkItem) -> PullRequest:
    """Clone the repository and check out the head of the work item's pull request.

    For work from the GitHubPullRequests trigger. The returned repository's
    `branch` is the pull request's head branch and its `base` the branch the
    pull request targets.
    """
    number = pull_request_number(work.external_id)
    owner, name = _github_repo(work.repo_url)
    token = api.token()
    with api.client(token) as client:
        response = client.get(f"/repos/{owner}/{name}/pulls/{number}")
    response.raise_for_status()
    state = _PullRequest.model_validate_json(response.content)
    path = clone(ctx.workspace, work.repo_url)
    # A pull request from a fork has its commits only under this ref.
    git(path, "fetch", "origin", f"refs/pull/{number}/head", token=token)
    git(path, "switch", "--force-create", state.head.ref, "FETCH_HEAD")
    sha = git(path, "rev-parse", "HEAD")
    ctx.log(f"checked out {state.html_url} at {sha} in {path}")
    repo = Repo(work.repo_url, path, state.head.ref, state.base.ref)
    return PullRequest(repo, number, state.html_url)


def _comment_marker(key: str | None) -> str:
    return "<!-- fledge -->" if key is None else f"<!-- fledge:{key} -->"


# Fledge's own comments are told apart by this marker rather than by author:
# the token is often the reviewer's own, and their comments must still count.
_FLEDGE_MARKER = re.compile(r"<!-- fledge(?::[\w.-]+)? -->")


# An agent's comments name the agent, so that other agents on the pull request
# receive them and the agent itself does not.
_AGENT_MARKER = re.compile(r"\n*<!-- fledge-agent:([\w.-]+) -->")


def _written_by(body: str) -> tuple[str | None, str]:
    """The agent that wrote a comment, if one did, and the comment without its mark."""
    found = _AGENT_MARKER.search(body)
    if found is None:
        return None, body
    return found.group(1), _AGENT_MARKER.sub("", body)


def post_comment(
    client: httpx.Client,
    pr: PullRequest,
    body: str,
    key: str | None,
    agent: str | None = None,
) -> None:
    owner, name = _github_repo(pr.repo.url)
    issues = f"/repos/{owner}/{name}/issues"
    if key is not None and not _COMMENT_KEY.fullmatch(key):
        raise ValueError(f"key must be letters, digits, '.', '_' or '-', got {key!r}")
    if agent is not None and not _COMMENT_KEY.fullmatch(agent):
        raise ValueError(
            f"an agent that comments must be named with letters, digits, '.', "
            f"'_' or '-', got {agent!r}"
        )
    if key is None and agent is not None:
        marker = f"<!-- fledge-agent:{agent} -->"
        marked = f"{body}\n\n{marker}"
    else:
        marker = _comment_marker(key)
        marked = f"{body}\n\n{marker}"
        if agent is not None:
            marked += f"\n<!-- fledge-agent:{agent} -->"
    if key is None:
        response = client.post(f"{issues}/{pr.number}/comments", json={"body": marked})
        response.raise_for_status()
        return
    response = client.get("/user")
    response.raise_for_status()
    own_login = api.User.model_validate_json(response.content).login
    existing = next(
        (
            comment.id
            for page in api.get_pages(client, f"{issues}/{pr.number}/comments", {})
            for comment in _ISSUE_COMMENTS.validate_json(page)
            if comment.user.login == own_login and marker in comment.body
        ),
        None,
    )
    if existing is None:
        response = client.post(f"{issues}/{pr.number}/comments", json={"body": marked})
    else:
        response = client.patch(f"{issues}/comments/{existing}", json={"body": marked})
    response.raise_for_status()


@step
def comment(
    ctx: StepContext,
    pr: PullRequest,
    body: str,
    key: str | None = None,
    agent: str | None = None,
) -> None:
    """Comment on the pull request.

    With a `key`, later calls with the same key edit that comment instead of
    posting another, across runs as well as within one. With `agent`, the
    name of the agent whose words these are, other agents receive the comment
    as feedback and that agent does not.
    """
    with api.client(api.token()) as client:
        post_comment(client, pr, body, key, agent)
    ctx.log(f"commented on {pr.url}")


# GitHub refuses a comment of more than 65,536 characters.
MAX_EVIDENCE_LENGTH = 60_000


def evidence_comment(
    pr: PullRequest, name: str, body: str, commit: str | None, run_url: str | None
) -> str:
    if len(body) > MAX_EVIDENCE_LENGTH:
        body = f"{body[:MAX_EVIDENCE_LENGTH]}\n\n(cut short to fit in a comment)"
    footer: list[str] = []
    if commit is not None:
        footer.append(f"Recorded at [`{commit[:7]}`]({pr.url}/commits/{commit})")
    if run_url is not None:
        footer.append(f"[View in Fledge]({run_url}#evidence)")
    comment = f"### {name}\n\n{body}"
    return f"{comment}\n\n<sub>{' · '.join(footer)}</sub>" if footer else comment


@step
def post_evidence(
    ctx: StepContext, pr: PullRequest, name: str, body: str, commit: str | None
) -> None:
    """Show the latest version of some evidence in one comment on the pull
    request, which later versions replace."""
    comment = evidence_comment(pr, name, body, commit, ctx.run_url)
    # A comment is shared by every run on the pull request, and two workflows
    # may use the same name for different evidence.
    key = f"evidence.{slug(ctx.workflow)}.{slug(name)}"
    with api.client(api.token()) as client:
        post_comment(client, pr, comment, key)
        state = _pull_request(client, pr)
    ctx.record_pull_request(pr.url, state.summary, state.head.sha)
    ctx.record_evidence_post(name, pr.url)
    ctx.log(f"posted {name!r} to {pr.url}")


def comment_tool(pr: PullRequest, agent: str, body: str) -> ToolResult:
    """The pull request's `comment` tool. It runs in the control plane.

    `agent` is the name of the session that was given the tool.
    """
    with api.client(api.token()) as client:
        post_comment(client, pr, body, None, agent)
    return ToolResult(f"commented on {pr.url}")


def merge_pull_request(
    client: httpx.Client, pr: PullRequest, sha: str, method: str
) -> None:
    owner, name = _github_repo(pr.repo.url)
    response = client.put(
        f"/repos/{owner}/{name}/pulls/{pr.number}/merge",
        json={"merge_method": method, "sha": sha},
    )
    if response.status_code in _UNMERGEABLE:
        reason = _Message.model_validate_json(response.content).message
        raise RuntimeError(f"GitHub did not merge {pr.url} at {sha}: {reason}")
    response.raise_for_status()


@step
def merge(
    ctx: StepContext,
    pr: PullRequest,
    method: Literal["merge", "squash", "rebase"] = "squash",
) -> None:
    """Merge the pull request, provided its head is still the checked-out commit."""
    sha = git(pr.repo.path, "rev-parse", "HEAD")
    with api.client(api.token()) as client:
        merge_pull_request(client, pr, sha, method)
    # GitHub's answer to a merge does not say when it happened.
    ctx.record_merge(datetime.now(UTC))
    ctx.record_pull_request(pr.url, "merged")
    ctx.log(f"merged {pr.url} at {sha}")


@dataclass(frozen=True)
class _Ci:
    failures: list[FeedbackItem]
    pending: bool
    reported: bool
    """Whether the commit has any check run or status at all."""


def _job_log_tail(client: httpx.Client, pr: PullRequest, job_id: int) -> str:
    owner, name = _github_repo(pr.repo.url)
    # Answered with a redirect to a short-lived download URL.
    response = client.get(
        f"/repos/{owner}/{name}/actions/jobs/{job_id}/logs", follow_redirects=True
    )
    if response.status_code in (httpx.codes.NOT_FOUND, httpx.codes.GONE):
        return "The job's log is no longer available."
    response.raise_for_status()
    lines = response.text.splitlines()
    # The steps after the failed one, such as checkout's cleanup, log enough to
    # push its output out of the tail.
    errors = [n for n, line in enumerate(lines, start=1) if _LOG_ERROR in line]
    heading = "End of the job's log"
    start = max(len(lines) - LOG_TAIL_LINES, 0)
    if errors:
        end = errors[-1]
        # Only an error's first line is tagged; the rest carry no timestamp.
        while end < len(lines) and not _LOG_TIMESTAMP.match(lines[end]):
            end += 1
        # A long error must not push its own first line out of the excerpt.
        start = max(min(end, len(lines)) - LOG_TAIL_LINES, 0)
        start = min(start, max(errors[-1] - LOG_TAIL_LINES, 0))
        lines = lines[:end]
        heading = "The job's log up to its last error"
    tail = "\n".join(lines[start:])
    return f"{heading}:\n{tail}"


def _check_run_feedback(
    client: httpx.Client, pr: PullRequest, run: _CheckRun
) -> FeedbackItem:
    parts = [f"{run.name} concluded {run.conclusion}."]
    parts += [text for text in (run.output.title, run.output.summary) if text]
    if run.details_url:
        parts.append(f"Details: {run.details_url}")
    if run.app is not None and run.app.slug == "github-actions":
        parts.append(_job_log_tail(client, pr, run.id))
    return FeedbackItem(run.name, "\n\n".join(parts))


def _status_feedback(status: _Status) -> FeedbackItem:
    parts = [f"{status.context} reported {status.state}."]
    if status.description:
        parts.append(status.description)
    if status.target_url:
        parts.append(f"Details: {status.target_url}")
    return FeedbackItem(status.context, "\n\n".join(parts))


def _actions_check_runs(
    client: httpx.Client, repo: str, sha: str
) -> tuple[list[_CheckRun], bool]:
    """The commit's GitHub Actions jobs as check runs, and whether a workflow
    run is still going (it may not have created all its jobs yet)."""
    workflow_runs = [
        run
        for page in api.get_pages(client, f"{repo}/actions/runs", {"head_sha": sha})
        for run in _WorkflowRunPage.model_validate_json(page).workflow_runs
    ]
    jobs = [
        job
        for run in workflow_runs
        for page in api.get_pages(client, f"{repo}/actions/runs/{run.id}/jobs", {})
        for job in _JobPage.model_validate_json(page).jobs
    ]
    # An Actions job and its check run share an id, so the log lookup works.
    check_runs = [
        _CheckRun(
            id=job.id,
            name=job.name,
            status=job.status,
            conclusion=job.conclusion,
            details_url=job.html_url,
            output=_CheckOutput(title=None, summary=None),
            app=_App(slug="github-actions"),
        )
        for job in jobs
    ]
    return check_runs, any(run.status != "completed" for run in workflow_runs)


def _check_runs(
    client: httpx.Client, repo: str, sha: str
) -> tuple[list[_CheckRun], bool]:
    """The commit's check runs, and whether more are known to be coming."""
    try:
        pages = api.get_pages(client, f"{repo}/commits/{sha}/check-runs", {})
    except httpx.HTTPStatusError as err:
        if err.response.status_code != httpx.codes.FORBIDDEN:
            raise
        # GitHub refuses check runs to fine-grained personal access tokens,
        # which cannot be given the Checks permission. Such a token can still
        # read GitHub Actions, which covers the checks most repositories
        # have; checks reported by other apps stay invisible to it.
        logger.warning(
            "GITHUB_TOKEN cannot read check runs; reading GitHub Actions jobs instead"
        )
        return _actions_check_runs(client, repo, sha)
    runs = [
        run
        for page in pages
        for run in _CheckRunPage.model_validate_json(page).check_runs
    ]
    return runs, False


def _ci(client: httpx.Client, pr: PullRequest, sha: str) -> _Ci:
    owner, name = _github_repo(pr.repo.url)
    commit = f"/repos/{owner}/{name}/commits/{sha}"
    runs, more_coming = _check_runs(client, f"/repos/{owner}/{name}", sha)
    statuses = [
        status
        for page in api.get_pages(client, f"{commit}/status", {})
        for status in _CombinedStatusPage.model_validate_json(page).statuses
    ]
    failures = [
        _check_run_feedback(client, pr, run)
        for run in runs
        if run.status == "completed" and run.conclusion in _FAILED_CONCLUSIONS
    ]
    failures += [_status_feedback(s) for s in statuses if s.state in _FAILED_STATES]
    pending = (
        more_coming
        or any(run.status != "completed" for run in runs)
        or any(status.state == "pending" for status in statuses)
    )
    return _Ci(failures, pending, bool(runs or statuses or more_coming))


def _has_actions_workflows(client: httpx.Client, pr: PullRequest, sha: str) -> bool:
    owner, name = _github_repo(pr.repo.url)
    response = client.get(
        f"/repos/{owner}/{name}/contents/.github/workflows", params={"ref": sha}
    )
    if response.status_code == httpx.codes.NOT_FOUND:
        return False
    response.raise_for_status()
    entries = _DIRECTORY.validate_json(response.content)
    return any(entry.name.endswith((".yml", ".yaml")) for entry in entries)


def _conflict_feedback(pr: PullRequest) -> FeedbackItem:
    base = pr.repo.base
    return FeedbackItem(
        "GitHub",
        f"{pr.repo.branch} has conflicts with {base}. Fetch origin, merge "
        f"origin/{base} into {pr.repo.branch}, resolve the conflicts and commit.",
    )


def ci_verdict(
    client: httpx.Client, pr: PullRequest, started_at: datetime, now: datetime
) -> Verdict:
    """What `checks_green` reports, with the clock passed in."""
    state = _pull_request(client, pr)
    if state.merged_at is not None:
        return Passed()
    if state.state == "closed":
        return Stopped()
    ci = _ci(client, pr, state.head.sha)
    failures = list(ci.failures)
    if state.mergeable is False:
        failures.insert(0, _conflict_feedback(pr))
    if failures:
        return Feedback(failures)
    if ci.pending or state.mergeable is None:
        return Pending()
    # Counted from when the wait began, not from the loop's last feedback:
    # the agent's fix may take longer than the grace period, and its push
    # must still get the whole period for CI to register.
    if ci.reported or now >= started_at + NO_CHECKS_GRACE:
        return Passed()
    # GitHub Actions can take a while to register its first check run, but a
    # commit without workflows has no Actions CI to wait for.
    registering = now < started_at + NO_WORKFLOWS_GRACE or _has_actions_workflows(
        client, pr, state.head.sha
    )
    return Pending() if registering else Passed()


def _review_feedback(
    client: httpx.Client, pr: PullRequest, since: datetime
) -> list[tuple[datetime, api.User, str]]:
    owner, name = _github_repo(pr.repo.url)
    pull = f"/repos/{owner}/{name}/pulls/{pr.number}"
    found: list[tuple[datetime, api.User, str]] = []
    for page in api.get_pages(client, f"{pull}/reviews", {}):
        for review in _REVIEWS.validate_json(page):
            body = (review.body or "").strip()
            if review.submitted_at is None or review.submitted_at <= since:
                continue
            if review.state == "CHANGES_REQUESTED":
                found.append(
                    (review.submitted_at, review.user, body or "Changes requested.")
                )
            elif review.state in {"COMMENTED", "APPROVED"} and body:
                found.append((review.submitted_at, review.user, body))
    # GitHub's `since` filters on updated_at; created_at is checked below so
    # edits to old comments are not delivered again.
    for page in api.get_pages(client, f"{pull}/comments", {"since": since.isoformat()}):
        for comment in _REVIEW_COMMENTS.validate_json(page):
            if comment.created_at <= since:
                continue
            line = comment.line if comment.line is not None else comment.original_line
            where = comment.path if line is None else f"{comment.path} line {line}"
            found.append(
                (comment.created_at, comment.user, f"On {where}:\n{comment.body}")
            )
    issue_comments = f"/repos/{owner}/{name}/issues/{pr.number}/comments"
    for page in api.get_pages(client, issue_comments, {"since": since.isoformat()}):
        found.extend(
            (comment.created_at, comment.user, comment.body)
            for comment in _ISSUE_COMMENTS.validate_json(page)
            if comment.created_at > since
        )
    return found


def pushed_since(
    client: httpx.Client, pr: PullRequest, seen: str | None
) -> list[FeedbackItem]:
    """The pull request's new head, if it is not the commit `seen`.

    Nothing while `seen` is None: a session that has not had a turn has not
    looked at any commit yet.
    """
    if seen is None:
        return []
    state = _pull_request(client, pr)
    head = state.head.sha
    if head == seen or state.state == "closed":
        return []
    body = (
        f"New commits were pushed to the pull request. Its head is now {head}, "
        f"and was {seen} when you last looked. The checkout is at the new "
        f"head. `git diff {seen} {head}` shows what changed."
    )
    return [FeedbackItem("github", body, pr.key)]


def said(client: httpx.Client, pr: PullRequest, since: datetime) -> list[FeedbackItem]:
    """What people and Fledge's agents wrote on the pull request after `since`."""
    items: list[FeedbackItem] = []
    for _, user, body in sorted(
        _review_feedback(client, pr, since), key=lambda entry: entry[0]
    ):
        agent, text = _written_by(body)
        # The agent's mark is read before the account's type: when Fledge
        # posts as a GitHub App its agents' comments come from a bot account.
        if agent is not None:
            items.append(FeedbackItem(agent, text, pr.key, agent))
        elif user.type != "Bot" and not _FLEDGE_MARKER.search(body):
            items.append(FeedbackItem(user.login, body, pr.key))
    return items


def closed_verdict(
    client: httpx.Client,
    pr: PullRequest,
    record_merge: Callable[[datetime], None],
    *,
    record_pull_request: Callable[[str, PullRequestState, str], None],
) -> Verdict:
    """What `closed` reports. Calls `record_merge` with when it merged."""
    state = _pull_request(client, pr)
    record_pull_request(pr.url, state.summary, state.head.sha)
    if state.merged_at is not None:
        record_merge(state.merged_at)
        return Passed()
    return Passed() if state.state == "closed" else Pending()


def review_verdict(
    client: httpx.Client,
    pr: PullRequest,
    record_merge: Callable[[datetime], None],
    *,
    record_pull_request: Callable[[str, PullRequestState, str], None],
) -> Verdict:
    """What `merged` reports. Calls `record_merge` with when it merged."""
    state = _pull_request(client, pr)
    record_pull_request(pr.url, state.summary, state.head.sha)
    if state.merged_at is not None:
        record_merge(state.merged_at)
        return Passed()
    if state.state == "closed":
        return Stopped()
    items: list[FeedbackItem] = []
    if state.mergeable is False:
        items.append(_conflict_feedback(pr))
    items += _ci(client, pr, state.head.sha).failures
    return Feedback(items) if items else Pending()


def push_verdict(  # noqa: PLR0913 - one argument per thing the poll reports
    client: httpx.Client,
    pr: PullRequest,
    after: str,
    checks: Checks,
    record_merge: Callable[[datetime], None],
    *,
    record_pull_request: Callable[[str, PullRequestState, str], None],
) -> Verdict:
    """What `pushed` reports. Calls `record_merge` with when it merged."""
    state = _pull_request(client, pr)
    record_pull_request(pr.url, state.summary, state.head.sha)
    if state.merged_at is not None:
        record_merge(state.merged_at)
        return Passed()
    if state.state == "closed":
        return Stopped()
    if state.head.sha == after:
        return Pending()
    if checks == "any":
        return Passed()
    ci = _ci(client, pr, state.head.sha)
    # A head with no checks yet is indistinguishable from CI not having
    # registered, and one that fails is passed over for the push that fixes it.
    green = ci.reported and not ci.pending and not ci.failures
    return Passed() if green else Pending()


@wait
def pushed(ctx: WaitContext, pr: PullRequest, after: str, checks: Checks) -> Verdict:
    """Passes when the pull request has a head other than `after`, or is merged."""
    with api.client(api.token()) as client:
        return push_verdict(
            client,
            pr,
            after,
            checks,
            ctx.record_merge,
            record_pull_request=ctx.record_pull_request,
        )


@step
def checked_out_commit(ctx: StepContext, pr: PullRequest) -> str:
    del ctx
    return git(pr.repo.path, "rev-parse", "HEAD")


@step
def checkout_head(
    ctx: StepContext, pr: PullRequest, *, discard: bool = False
) -> str | None:
    """Move the checkout to the pull request's head; None once it is merged.

    Uncommitted changes stop it, unless `discard` says they
    are no one's work to keep.
    """
    token = api.token()
    with api.client(token) as client:
        state = _pull_request(client, pr)
    if state.merged_at is not None:
        ctx.log(f"{pr.url} is merged")
        return None
    status = git(pr.repo.path, "status", "--porcelain")
    if status and discard:
        ctx.log(f"discarding uncommitted changes in {pr.repo.path}:\n{status}")
    elif status:
        raise RuntimeError(
            f"the working tree of {pr.repo.path} has uncommitted changes:\n{status}"
        )
    # Sessions that work in one checkout at the same time each move it before
    # their turn, and git refuses a second fetch or reset while one runs.
    with (pr.repo.path.parent / f".{pr.repo.path.name}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        git(pr.repo.path, "fetch", "origin", f"refs/pull/{pr.number}/head", token=token)
        git(pr.repo.path, "reset", "--hard", "FETCH_HEAD")
    sha = git(pr.repo.path, "rev-parse", "HEAD")
    ctx.log(f"checked out {pr.url} at {sha}")
    return sha


def each_push(pr: PullRequest, *, checks: Checks = "passing") -> Iterator[str]:
    """Yield the checked-out commit, then each commit pushed to the pull request.

    Before each later commit is yielded the checkout is moved to it. With
    `checks="passing"` a push is waited on until its checks pass, and passed
    over if they fail; with `checks="any"` it is yielded straight away. Ends
    when the pull request is merged, and stops the run if it is closed.
    """
    commit: str | None = checked_out_commit(pr)
    while commit is not None:
        yield commit
        verdict = pushed(pr, commit, checks).evaluate(engine.clock())
        if isinstance(verdict, Stopped):
            raise RunStopped
        commit = checkout_head(pr)


@wait(poll_interval=CI_POLL_INTERVAL)
def checks_green(ctx: WaitContext, pr: PullRequest) -> Verdict:
    """Passes when the pull request's checks pass; feedback when one fails."""
    # The one place a check reads the real clock: waits may, workflow bodies may not.
    with api.client(api.token()) as client:
        return ci_verdict(client, pr, ctx.started_at, datetime.now(UTC))


@wait
def closed(ctx: WaitContext, pr: PullRequest) -> Verdict:
    """Passes when the pull request is merged or closed. For a session that
    reviews a pull request it does not own."""
    with api.client(api.token()) as client:
        return closed_verdict(
            client,
            pr,
            ctx.record_merge,
            record_pull_request=ctx.record_pull_request,
        )


@wait
def merged(ctx: WaitContext, pr: PullRequest) -> Verdict:
    """Passes when the pull request is merged; feedback for failing checks and
    conflicts. Reviews and comments reach a session connected to the pull request."""
    with api.client(api.token()) as client:
        return review_verdict(
            client,
            pr,
            ctx.record_merge,
            record_pull_request=ctx.record_pull_request,
        )
