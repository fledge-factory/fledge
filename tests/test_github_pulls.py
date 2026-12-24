import gzip
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from fledge import engine
from fledge.agents import Agent
from fledge.builtin import linear
from fledge.builtin.github import (
    PullRequest,
    api,
    checkout_pull_request,
    checks_green,
    closed,
    comment,
    each_push,
    mark_ready,
    merge,
    merged,
    open_pull_request,
    pulls,
    push,
)
from fledge.builtin.github.api import MissingTokenError
from fledge.builtin.triggers import GitHubIssues
from fledge.checks import Feedback, FeedbackItem, Passed, Pending, Stopped, until
from fledge.control.store import CallRow
from fledge.core import PullRequestState, Repo, Run, WorkItem
from fledge.engine import PendingCall, workflow
from fledge.handles import Event
from fledge.harnesses import Harness, Turn, TurnResult, Usage
from fledge.tools import Tool

CREDENTIAL = "ghp_test_credential"
REPO = "/repos/acme/api"
SHA = "a" * 40
SINCE = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
PR_KEY = "github.pull_request:5"
BRANCH_KEY = "github.branch:https://github.com/acme/api:fledge/abc"
AFTER_GRACE = SINCE + timedelta(minutes=10)
BEFORE = "2026-11-01T11:59:00Z"
AFTER = "2026-11-01T12:01:00Z"
LATER = "2026-11-01T12:02:00Z"


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(  # noqa: S603 - fixed git argv built by the tests
        ["git", "-c", "user.name=Seeder", "-c", "user.email=seed@example.com", *args],  # noqa: S607 - git from PATH, as in the step image
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's git config (signing, hooks, identity) out of the tests."""
    empty = tmp_path / "empty-gitconfig"
    empty.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", CREDENTIAL)


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    """A clone of a local origin, on the working branch with one new commit."""
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "--initial-branch", "main")
    (seed / "README.md").write_text("hello\n")
    git(seed, "add", "README.md")
    git(seed, "commit", "--message", "initial")
    origin = tmp_path / "origin.git"
    git(tmp_path, "clone", "--bare", str(seed), str(origin))
    path = tmp_path / "workspace" / "repos" / "api"
    git(tmp_path, "clone", str(origin), str(path))
    git(path, "switch", "--create", "fledge/abc")
    (path / "README.md").write_text("hello\nhi\n")
    git(path, "commit", "--all", "--message", "greet")
    return Repo("https://github.com/acme/api", path, "fledge/abc", "main")


def pull_request(repo: Repo) -> PullRequest:
    return PullRequest(repo, 5, "https://github.com/acme/api/pull/5")


def ignore_merge(at: datetime) -> None:
    del at


def ignore_pull_request(url: str, state: PullRequestState, head: str) -> None:
    del url, state, head


@dataclass
class FakeContext:
    workspace: Path
    work: WorkItem = field(
        default_factory=lambda: WorkItem(
            external_id="12",
            title="Add a greeting",
            body="Say hi in the README.",
            url="https://github.com/acme/api/issues/12",
            repo_url="https://github.com/acme/api",
        )
    )
    run_id: UUID = field(default_factory=uuid4)
    workflow: str = "tickets"
    run_url: str | None = None
    logs: list[str] = field(default_factory=list)
    merges: list[datetime] = field(default_factory=list)
    pull_requests: list[tuple[str, PullRequestState]] = field(default_factory=list)
    heads: list[str | None] = field(default_factory=list)
    posts: list[tuple[str, str]] = field(default_factory=list)

    def log(self, message: str) -> None:
        self.logs.append(message)

    def agent_event(self, message: str) -> None:
        self.logs.append(message)

    def claim_inbox(self, handles: Sequence[str]) -> list[Event]:
        return []

    def record_usage(self, agent: str, usage: Usage) -> None:
        del agent, usage

    def record_evidence(
        self,
        name: str,
        value: JsonValue,
        schema: dict[str, JsonValue],
        commit: str | None,
    ) -> None:
        raise NotImplementedError

    def recorded_evidence(self, commit: str) -> Mapping[str, JsonValue]:
        raise NotImplementedError

    def record_evidence_post(self, name: str, pull_request_url: str) -> None:
        self.posts.append((name, pull_request_url))

    def record_merge(self, at: datetime) -> None:
        self.merges.append(at)

    def record_pull_request(
        self, url: str, state: PullRequestState, head: str | None = None
    ) -> None:
        self.pull_requests.append((url, state))
        self.heads.append(head)

    def harness(self, agent: str) -> Harness:
        raise KeyError(agent)


def push_branch(repo: Repo) -> None:
    git(repo.path, "push", "origin", f"HEAD:refs/heads/{repo.branch}")


def no_change(repo: Repo) -> None:
    del repo


def make_dirty(repo: Repo) -> None:
    push_branch(repo)
    (repo.path / "new.txt").write_text("new\n")


def commit_after_push(repo: Repo) -> None:
    push_branch(repo)
    (repo.path / "README.md").write_text("bye\n")
    git(repo.path, "commit", "--all", "--message", "more")


@pytest.mark.usefixtures("token")
@pytest.mark.parametrize(
    ("prepare", "error"),
    [
        (no_change, "fledge/abc does not exist on origin"),
        (make_dirty, "uncommitted changes:\n\\?\\? new.txt"),
        (commit_after_push, "fledge/abc on origin is at .*, but the local HEAD"),
    ],
)
def test_verify_pushed_fails_naming_the_condition(
    repo: Repo, prepare: Callable[[Repo], None], error: str
) -> None:
    prepare(repo)

    with pytest.raises(RuntimeError, match=error):
        pulls.verify_pushed.execute(FakeContext(repo.path), {"repo": repo_json(repo)})


@pytest.mark.usefixtures("token")
def test_verify_pushed_passes_when_origin_has_the_local_head(repo: Repo) -> None:
    push_branch(repo)

    assert (
        pulls.verify_pushed.execute(FakeContext(repo.path), {"repo": repo_json(repo)})
        is None
    )


def diverge(repo: Repo) -> None:
    """Leave origin with a commit the local branch lacks, and the reverse."""
    commit_after_push(repo)
    git(repo.path, "push", "origin", f"HEAD:refs/heads/{repo.branch}")
    git(repo.path, "reset", "--hard", "HEAD~1")
    (repo.path / "README.md").write_text("other\n")
    git(repo.path, "commit", "--all", "--message", "other")


@pytest.mark.usefixtures("token")
@pytest.mark.parametrize(
    ("prepare", "outcome", "on_origin"),
    [
        pytest.param(push_branch, "unchanged", True, id="nothing-new"),
        pytest.param(commit_after_push, "pushed", True, id="new-commits"),
        pytest.param(no_change, "pushed", True, id="branch-not-on-origin"),
        pytest.param(make_dirty, "needs_agent", True, id="uncommitted-work"),
        pytest.param(diverge, "needs_agent", False, id="origin-has-other-commits"),
    ],
)
def test_push_commits_pushes_only_what_needs_no_judgement(
    repo: Repo, prepare: Callable[[Repo], None], outcome: str, *, on_origin: bool
) -> None:
    prepare(repo)

    pushed = pulls.push_commits.execute(
        FakeContext(repo.path), {"repo": repo_json(repo)}
    )

    assert pushed == outcome
    origin = git(repo.path, "ls-remote", "origin", f"refs/heads/{repo.branch}")
    local = git(repo.path, "rev-parse", "HEAD")
    assert (origin.split()[0] == local) is on_origin


def test_verify_pushed_needs_a_token(repo: Repo) -> None:
    push_branch(repo)

    with pytest.raises(MissingTokenError, match="GITHUB_TOKEN"):
        pulls.verify_pushed.execute(FakeContext(repo.path), {"repo": repo_json(repo)})


def repo_json(repo: Repo) -> dict[str, JsonValue]:
    return {
        "url": repo.url,
        "path": str(repo.path),
        "branch": repo.branch,
        "base": repo.base,
    }


type Json = dict[str, object]


def check_run(  # noqa: PLR0913 - one argument per field the tests vary
    id_: int,
    name: str,
    *,
    status: str = "completed",
    conclusion: str | None = "success",
    app: str = "github-actions",
    title: str | None = None,
    summary: str | None = None,
) -> Json:
    return {
        "id": id_,
        "name": name,
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "details_url": f"https://github.com/acme/api/runs/{id_}",
        "output": {"title": title, "summary": summary},
        "app": {"slug": app},
    }


def status(context: str, state: str) -> Json:
    return {
        "context": context,
        "state": state,
        "description": f"{context} said {state}",
        "target_url": f"https://ci.example.com/{context}",
    }


def user(login: str, kind: str = "User") -> Json:
    return {"login": login, "type": kind}


def issue_comment(login: str, body: str, at: str, kind: str = "User") -> Json:
    return {"id": 1, "user": user(login, kind), "body": body, "created_at": at}


def review(login: str, state: str, body: str, at: str | None) -> Json:
    return {"user": user(login), "body": body, "state": state, "submitted_at": at}


def review_comment(login: str, body: str, at: str, line: int | None) -> Json:
    return {
        "user": user(login),
        "body": body,
        "path": "src/app.py",
        "line": line,
        "original_line": 3,
        "created_at": at,
    }


LOG_HOST = "https://results.example.com"


@dataclass
class FakeGitHub:
    """GitHub's REST and GraphQL APIs for pull request 5 of acme/api."""

    state: str = "open"
    merged_at: str | None = None
    draft: bool = False
    open_pulls: list[Json] = field(default_factory=list)
    check_runs: list[Json] = field(default_factory=list)
    statuses: list[Json] = field(default_factory=list)
    checks_forbidden: bool = False
    """Whether the token is one GitHub refuses check runs to."""
    workflow_runs: list[Json] = field(default_factory=list)
    jobs: dict[int, list[Json]] = field(default_factory=dict)
    """GitHub Actions jobs by workflow run id."""
    logs: dict[int, str | int] = field(default_factory=dict)
    """A job's log text, or the status code its log request gets."""
    reviews: list[Json] = field(default_factory=list)
    review_comments: list[Json] = field(default_factory=list)
    issue_comments: list[Json] = field(default_factory=list)
    graphql_errors: list[Json] = field(default_factory=list)
    workflow_files: list[str] | None = field(default_factory=lambda: ["ci.yml"])
    """What the head commit's .github/workflows holds; None if it is absent."""
    mergeable: bool | None = True
    login: str = "fledge-bot"
    page_size: int = 100
    requests: list[httpx.Request] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.url.host == "results.example.com":
            return httpx.Response(200, text=str(self.logs[int(path.split("/")[-1])]))
        if path.startswith(f"{REPO}/actions/jobs/"):
            return self._job_log(int(path.split("/")[-2]))
        if self.checks_forbidden and path.endswith("/check-runs"):
            return httpx.Response(403, json={"message": "Resource not accessible"})
        paged: dict[str, tuple[list[Json], Callable[[list[Json]], Json]]] = {
            f"{REPO}/actions/runs": (
                self.workflow_runs,
                lambda page: {"workflow_runs": page},
            ),
            **{
                f"{REPO}/actions/runs/{run_id}/jobs": (
                    jobs,
                    lambda page: {"jobs": page},
                )
                for run_id, jobs in self.jobs.items()
            },
            f"{REPO}/commits/{SHA}/check-runs": (
                self.check_runs,
                lambda page: {"total_count": len(self.check_runs), "check_runs": page},
            ),
            f"{REPO}/commits/{SHA}/status": (
                self.statuses,
                lambda page: {"state": "pending", "statuses": page},
            ),
        }
        if path in paged:
            return self._page(request, *paged[path])
        if path == f"{REPO}/contents/.github/workflows":
            return self._workflows(request)
        bodies: dict[str, Json | list[Json]] = {
            f"{REPO}/pulls": self.open_pulls,
            f"{REPO}/pulls/5": self._pull(),
            f"{REPO}/pulls/5/merge": {"merged": True},
            f"{REPO}/pulls/5/reviews": self.reviews,
            f"{REPO}/pulls/5/comments": self.review_comments,
            f"{REPO}/issues/5/comments": self.issue_comments,
            f"{REPO}/issues/comments/7": {},
            "/user": user(self.login),
            "/graphql": {"data": {}, "errors": self.graphql_errors},
        }
        return httpx.Response(200, json=bodies[path])

    def _job_log(self, job_id: int) -> httpx.Response:
        log = self.logs[job_id]
        if isinstance(log, int):
            return httpx.Response(log)
        return httpx.Response(302, headers={"Location": f"{LOG_HOST}/logs/{job_id}"})

    def _page(
        self,
        request: httpx.Request,
        items: list[Json],
        wrap: Callable[[list[Json]], Json],
    ) -> httpx.Response:
        number = int(request.url.params.get("page", "1"))
        start = (number - 1) * self.page_size
        headers = {}
        if start + self.page_size < len(items):
            next_url = request.url.copy_set_param("page", str(number + 1))
            headers["Link"] = f'<{next_url}>; rel="next"'
        return httpx.Response(
            200, json=wrap(items[start : start + self.page_size]), headers=headers
        )

    def _workflows(self, request: httpx.Request) -> httpx.Response:
        if request.url.params.get("ref") != SHA:
            return httpx.Response(422, json={"message": "wrong ref"})
        if self.workflow_files is None:
            return httpx.Response(404, json={"message": "Not Found"})
        return httpx.Response(
            200, json=[{"name": name, "type": "file"} for name in self.workflow_files]
        )

    def _pull(self) -> Json:
        return {
            "number": 5,
            "html_url": "https://github.com/acme/api/pull/5",
            "node_id": "PR_node5",
            "state": self.state,
            "draft": self.draft,
            "merged_at": self.merged_at,
            "head": {"sha": SHA, "ref": "feature"},
            "base": {"ref": "main"},
            "mergeable": self.mergeable,
        }

    @property
    def summary(self) -> PullRequestState:
        if self.merged_at is not None:
            return "merged"
        if self.state == "closed":
            return "closed"
        return "draft" if self.draft else "open"

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url="https://api.github.com",
            transport=httpx.MockTransport(self.handle),
        )

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]


def open_pull(number: int) -> Json:
    return {
        "number": number,
        "html_url": f"https://github.com/acme/api/pull/{number}",
        "node_id": f"PR_node{number}",
        "state": "open",
        "draft": True,
        "merged_at": None,
        "head": {"sha": SHA, "ref": "feature"},
        "base": {"ref": "main"},
    }


def test_find_pull_request_returns_the_one_open_pull_request(repo: Repo) -> None:
    github = FakeGitHub(open_pulls=[open_pull(5)])

    found = pulls.find_pull_request(github.client(), repo)

    assert found == PullRequest(repo, 5, "https://github.com/acme/api/pull/5")
    [request] = github.requests
    assert request.url.path == f"{REPO}/pulls"
    assert request.url.params["head"] == "acme:fledge/abc"
    assert request.url.params["state"] == "open"


@pytest.mark.parametrize("count", [0, 2])
def test_find_pull_request_fails_unless_exactly_one_is_open(
    repo: Repo, count: int
) -> None:
    github = FakeGitHub(open_pulls=[open_pull(n) for n in range(count)])

    with pytest.raises(RuntimeError, match=f"found {count}"):
        pulls.find_pull_request(github.client(), repo)


def test_client_revalidates_a_repeated_get_instead_of_refetching_it() -> None:
    body = gzip.compress(b'{"number": 7}')
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("If-None-Match"))
        if request.headers.get("If-None-Match") == '"v1"':
            return httpx.Response(304)
        return httpx.Response(
            200,
            headers={
                "ETag": '"v1"',
                "Content-Encoding": "gzip",
                "Link": "<x>; rel=next",
            },
            content=body,
        )

    with api.client(CREDENTIAL, httpx.MockTransport(handler)) as client:
        first = client.get(f"{REPO}/pulls/{uuid4()}")
        second = client.get(first.url)

    assert seen == [None, '"v1"']
    assert first.json() == second.json() == {"number": 7}
    assert second.status_code == 200
    assert second.links["next"]["url"] == "x"


@pytest.mark.parametrize(
    ("status", "headers", "message"),
    [
        pytest.param(
            403,
            {
                "x-ratelimit-remaining": "0",
                "x-ratelimit-used": "5000",
                "x-ratelimit-limit": "5000",
                "x-ratelimit-reset": str(
                    int(datetime(2026, 12, 9, 19, 30, tzinfo=UTC).timestamp())
                ),
            },
            "5000 of 5000 requests this hour. It resets at 19:30 UTC",
            id="hourly",
        ),
        pytest.param(
            429, {"retry-after": "60"}, "retry after 60 seconds", id="secondary"
        ),
    ],
)
def test_client_names_a_rate_limit_instead_of_a_bare_forbidden(
    status: int, headers: dict[str, str], message: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, json={"message": "limited"})

    with (
        api.client(CREDENTIAL, httpx.MockTransport(handler)) as client,
        pytest.raises(api.RateLimitError, match=message),
    ):
        client.get(f"{REPO}/pulls/{uuid4()}")


def test_client_leaves_other_forbidden_responses_to_the_caller() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "Resource not accessible"})

    with api.client(CREDENTIAL, httpx.MockTransport(handler)) as client:
        response = client.get(f"{REPO}/pulls/{uuid4()}")

    assert response.status_code == 403


def use_fake_github(monkeypatch: pytest.MonkeyPatch, github: FakeGitHub) -> list[str]:
    """Route the steps' and waits' GitHub client to the fake; returns tokens used."""
    tokens: list[str] = []

    def client(token: str) -> httpx.Client:
        tokens.append(token)
        return github.client()

    monkeypatch.setattr(api, "client", client)
    return tokens


@pytest.mark.usefixtures("token")
def test_verify_opened_checks_the_push_then_finds_the_pull_request(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    push_branch(repo)
    github = FakeGitHub(open_pulls=[open_pull(5)], draft=True)
    tokens = use_fake_github(monkeypatch, github)
    ctx = FakeContext(repo.path)

    result = pulls.verify_opened.execute(ctx, {"repo": repo_json(repo)})

    assert result == {
        "repo": repo_json(repo),
        "number": 5,
        "url": "https://github.com/acme/api/pull/5",
    }
    assert tokens == [CREDENTIAL]
    assert ctx.pull_requests == [("https://github.com/acme/api/pull/5", "draft")]


@pytest.mark.usefixtures("token")
def test_verify_opened_fails_before_asking_github_when_not_pushed(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    github = FakeGitHub(open_pulls=[open_pull(5)])
    use_fake_github(monkeypatch, github)

    with pytest.raises(RuntimeError, match="does not exist on origin"):
        pulls.verify_opened.execute(FakeContext(repo.path), {"repo": repo_json(repo)})
    assert github.requests == []


@pytest.mark.usefixtures("token")
def test_mark_ready_marks_a_draft_ready_with_graphql(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    github = FakeGitHub(draft=True)
    use_fake_github(monkeypatch, github)
    pr = pull_request(repo)
    ctx = FakeContext(repo.path)

    mark_ready.execute(
        ctx, {"pr": {"repo": repo_json(repo), "number": 5, "url": pr.url}}
    )

    assert ctx.pull_requests == [(pr.url, "open")]

    assert github.paths() == [f"{REPO}/pulls/5", "/graphql"]
    body = json.loads(github.requests[1].content)
    assert "markPullRequestReadyForReview" in body["query"]
    assert body["variables"] == {"id": "PR_node5"}


def test_mark_ready_leaves_a_ready_pull_request_alone(repo: Repo) -> None:
    github = FakeGitHub(draft=False)

    pulls.ready_for_review(github.client(), pull_request(repo))

    assert github.paths() == [f"{REPO}/pulls/5"]


def test_mark_ready_raises_graphql_errors(repo: Repo) -> None:
    github = FakeGitHub(draft=True, graphql_errors=[{"message": "not allowed"}])

    with pytest.raises(RuntimeError, match="not allowed"):
        pulls.ready_for_review(github.client(), pull_request(repo))


def pr_json(repo: Repo) -> dict[str, JsonValue]:
    return {"repo": repo_json(repo), "number": 5, "url": pull_request(repo).url}


@pytest.mark.usefixtures("token")
def test_checkout_pull_request_checks_out_the_head_of_a_fork(
    monkeypatch: pytest.MonkeyPatch, repo: Repo, tmp_path: Path
) -> None:
    sha = git(repo.path, "rev-parse", "HEAD")
    git(repo.path, "push", "origin", "HEAD:refs/pull/5/head")
    url = "https://github.com/acme/api.git"
    (tmp_path / "empty-gitconfig").write_text(
        f'[url "{tmp_path / "origin.git"}"]\n\tinsteadOf = {url}\n'
    )
    use_fake_github(monkeypatch, FakeGitHub())
    work = replace(FakeContext(tmp_path).work, external_id="5", repo_url=url)
    ctx = FakeContext(tmp_path / "checkout", work)

    result = checkout_pull_request.execute(
        ctx, {"work": engine.dump_args(checkout_pull_request.fn, (work,), {})["work"]}
    )

    path = tmp_path / "checkout" / "repos" / "api"
    assert result == {
        "repo": {"url": url, "path": str(path), "branch": "feature", "base": "main"},
        "number": 5,
        "url": "https://github.com/acme/api/pull/5",
    }
    assert git(path, "rev-parse", "HEAD") == sha
    assert git(path, "diff", "--name-only", "origin/main...HEAD") == "README.md"


def test_checkout_pull_request_refuses_work_that_is_not_a_pull_request(
    tmp_path: Path,
) -> None:
    ctx = FakeContext(tmp_path)
    ctx = replace(ctx, work=replace(ctx.work, external_id="ENG-12"))

    with pytest.raises(ValueError, match="GitHubPullRequests"):
        checkout_pull_request.execute(
            ctx,
            {
                "work": engine.dump_args(checkout_pull_request.fn, (ctx.work,), {})[
                    "work"
                ]
            },
        )


@dataclass
class FakeComments:
    """The conversation of pull request 5, as fledge-bot sees it."""

    comments: list[Json] = field(default_factory=list)
    writes: list[tuple[str, str, str]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET":
            body = user("fledge-bot") if path == "/user" else self.comments
            return httpx.Response(200, json=body)
        self.writes.append((request.method, path, json.loads(request.content)["body"]))
        return httpx.Response(200, json={})

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url="https://api.github.com",
            transport=httpx.MockTransport(self.handle),
        )


MARKED = "old\n\n<!-- fledge:risk -->"


@pytest.mark.parametrize(
    ("existing", "key", "write"),
    [
        ([], None, ("POST", f"{REPO}/issues/5/comments", "new\n\n<!-- fledge -->")),
        (
            [{**issue_comment("fledge-bot", MARKED, BEFORE), "id": 7}],
            None,
            ("POST", f"{REPO}/issues/5/comments", "new\n\n<!-- fledge -->"),
        ),
        (
            [],
            "risk",
            ("POST", f"{REPO}/issues/5/comments", "new\n\n<!-- fledge:risk -->"),
        ),
        (
            [
                {**issue_comment("mallory", MARKED, BEFORE), "id": 6},
                {**issue_comment("fledge-bot", MARKED, BEFORE), "id": 7},
            ],
            "risk",
            ("PATCH", f"{REPO}/issues/comments/7", "new\n\n<!-- fledge:risk -->"),
        ),
        (
            [{**issue_comment("fledge-bot", MARKED, BEFORE), "id": 7}],
            "other",
            ("POST", f"{REPO}/issues/5/comments", "new\n\n<!-- fledge:other -->"),
        ),
    ],
)
def test_comment_edits_its_own_comment_with_the_same_key(
    repo: Repo, existing: list[Json], key: str | None, write: tuple[str, str, str]
) -> None:
    github = FakeComments(existing)

    pulls.post_comment(github.client(), pull_request(repo), "new", key)

    assert github.writes == [write]


@pytest.mark.parametrize(
    ("key", "body"),
    [
        (None, "new\n\n<!-- fledge-agent:security -->"),
        ("risk", "new\n\n<!-- fledge:risk -->\n<!-- fledge-agent:security -->"),
    ],
)
def test_an_agents_comment_is_marked_with_its_name(
    repo: Repo, key: str | None, body: str
) -> None:
    github = FakeComments()

    pulls.post_comment(github.client(), pull_request(repo), "new", key, "security")

    assert github.writes == [("POST", f"{REPO}/issues/5/comments", body)]


def test_comment_refuses_an_agent_name_that_would_break_its_marker(
    repo: Repo,
) -> None:
    with pytest.raises(ValueError, match="agent that comments"):
        pulls.post_comment(
            FakeComments().client(), pull_request(repo), "new", None, "a b"
        )


def test_comment_refuses_a_key_that_would_break_its_marker(repo: Repo) -> None:
    with pytest.raises(ValueError, match="key must be"):
        pulls.post_comment(FakeComments().client(), pull_request(repo), "new", "-->")


@pytest.mark.usefixtures("token")
def test_comment_step_posts_with_the_token(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    github = FakeComments()
    tokens: list[str] = []

    def client(token: str) -> httpx.Client:
        tokens.append(token)
        return github.client()

    monkeypatch.setattr(api, "client", client)

    comment.execute(FakeContext(repo.path), {"pr": pr_json(repo), "body": "hi"})

    assert github.writes == [
        ("POST", f"{REPO}/issues/5/comments", "hi\n\n<!-- fledge -->")
    ]
    assert tokens == [CREDENTIAL]


@pytest.mark.usefixtures("token")
@pytest.mark.parametrize(
    ("run_url", "link"),
    [
        (None, ""),
        (
            "https://fledge.example.com/runs/1",
            " · [View in Fledge](https://fledge.example.com/runs/1#evidence)",
        ),
    ],
)
def test_evidence_is_posted_in_one_comment_for_its_workflow_and_name(
    monkeypatch: pytest.MonkeyPatch, repo: Repo, run_url: str | None, link: str
) -> None:
    marker = "<!-- fledge:evidence.tickets.policy_review -->"
    github = FakeGitHub(
        issue_comments=[{**issue_comment("fledge-bot", marker, BEFORE), "id": 7}]
    )
    use_fake_github(monkeypatch, github)
    ctx = FakeContext(repo.path, run_url=run_url)
    commit = "7be0d13" + "0" * 33

    pulls.post_evidence.execute(
        ctx,
        {
            "pr": pr_json(repo),
            "name": "Policy review",
            "body": "**security:** `pass`",
            "commit": commit,
        },
    )

    [write] = [r for r in github.requests if r.method != "GET"]
    url = pull_request(repo).url
    assert (write.method, write.url.path) == ("PATCH", f"{REPO}/issues/comments/7")
    assert json.loads(write.content)["body"] == (
        "### Policy review\n\n**security:** `pass`\n\n"
        f"<sub>Recorded at [`7be0d13`]({url}/commits/{commit}){link}</sub>\n\n{marker}"
    )
    # The run page needs both to tell whether the evidence is outdated.
    assert ctx.heads == [SHA]
    assert ctx.posts == [("Policy review", url)]


def test_evidence_about_no_commit_names_none(repo: Repo) -> None:
    comment = pulls.evidence_comment(pull_request(repo), "Risk", "low", None, None)

    assert comment == "### Risk\n\nlow"


def test_evidence_too_long_for_a_comment_is_cut_short(repo: Repo) -> None:
    comment = pulls.evidence_comment(pull_request(repo), "Log", "x" * 70_000, SHA, None)

    assert len(comment) < 65_000
    assert "cut short" in comment
    assert "Recorded at" in comment


@pytest.mark.usefixtures("token")
def test_merge_names_the_checked_out_commit(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    github = FakeGitHub()
    use_fake_github(monkeypatch, github)

    ctx = FakeContext(repo.path)
    before = datetime.now(UTC)

    merge.execute(ctx, {"pr": pr_json(repo), "method": "rebase"})

    assert ctx.pull_requests == [("https://github.com/acme/api/pull/5", "merged")]
    [merged_at] = ctx.merges
    assert before <= merged_at <= datetime.now(UTC)
    [request] = github.requests
    assert (request.method, request.url.path) == ("PUT", f"{REPO}/pulls/5/merge")
    assert json.loads(request.content) == {
        "merge_method": "rebase",
        "sha": git(repo.path, "rev-parse", "HEAD"),
    }


@pytest.mark.parametrize("code", [405, 409])
def test_merge_reports_why_github_refused(repo: Repo, code: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(code, json={"message": "Head branch was modified"})

    client = httpx.Client(
        base_url="https://api.github.com", transport=httpx.MockTransport(handler)
    )

    with pytest.raises(RuntimeError, match="Head branch was modified"):
        pulls.merge_pull_request(client, pull_request(repo), SHA, "squash")


LOG = "\n".join(f"log line {n}" for n in range(60))


@pytest.mark.parametrize(
    ("github", "now", "expected"),
    [
        pytest.param(
            FakeGitHub(merged_at=AFTER, state="closed"),
            SINCE,
            Passed(),
            id="merged",
        ),
        pytest.param(FakeGitHub(state="closed"), SINCE, Stopped(), id="closed"),
        pytest.param(
            FakeGitHub(
                check_runs=[
                    check_run(1, "lint"),
                    check_run(2, "test", status="in_progress"),
                ]
            ),
            SINCE,
            Pending(),
            id="check-run-in-progress",
        ),
        pytest.param(
            FakeGitHub(check_runs=[check_run(1, "lint", status="queued")]),
            SINCE,
            Pending(),
            id="check-run-queued",
        ),
        pytest.param(
            FakeGitHub(statuses=[status("ci/legacy", "pending")]),
            SINCE,
            Pending(),
            id="status-pending",
        ),
        pytest.param(
            FakeGitHub(
                check_runs=[
                    check_run(1, "lint"),
                    check_run(2, "docs", conclusion="skipped"),
                    check_run(3, "deploy", conclusion="neutral"),
                ],
                statuses=[status("ci/legacy", "success")],
            ),
            SINCE,
            Passed(),
            id="all-green",
        ),
        pytest.param(FakeGitHub(), SINCE, Pending(), id="no-checks-yet"),
        pytest.param(
            FakeGitHub(),
            SINCE + timedelta(minutes=1, seconds=59),
            Pending(),
            id="no-checks-within-grace",
        ),
        pytest.param(
            FakeGitHub(),
            SINCE + pulls.NO_CHECKS_GRACE,
            Passed(),
            id="no-checks-after-grace",
        ),
        pytest.param(
            FakeGitHub(workflow_files=None),
            SINCE + timedelta(seconds=14),
            Pending(),
            id="no-workflows-within-short-grace",
        ),
        pytest.param(
            FakeGitHub(workflow_files=None),
            SINCE + pulls.NO_WORKFLOWS_GRACE,
            Passed(),
            id="no-workflows-after-short-grace",
        ),
        pytest.param(
            FakeGitHub(workflow_files=["README.md"]),
            SINCE + pulls.NO_WORKFLOWS_GRACE,
            Passed(),
            id="workflows-directory-without-workflows",
        ),
        pytest.param(
            FakeGitHub(workflow_files=["ci.yaml"]),
            SINCE + pulls.NO_WORKFLOWS_GRACE,
            Pending(),
            id="workflows-not-registered-yet",
        ),
        pytest.param(
            FakeGitHub(statuses=[status("ci/legacy", "error")]),
            SINCE,
            Feedback(
                [
                    FeedbackItem(
                        "ci/legacy",
                        "ci/legacy reported error.\n\nci/legacy said error\n\n"
                        "Details: https://ci.example.com/ci/legacy",
                    )
                ]
            ),
            id="status-error",
        ),
        pytest.param(
            FakeGitHub(
                check_runs=[
                    check_run(
                        4,
                        "Vercel",
                        conclusion="action_required",
                        app="vercel",
                        title="Authorize",
                    )
                ]
            ),
            SINCE,
            Feedback(
                [
                    FeedbackItem(
                        "Vercel",
                        "Vercel concluded action_required.\n\nAuthorize\n\n"
                        "Details: https://github.com/acme/api/runs/4",
                    )
                ]
            ),
            id="non-actions-failure-has-no-log",
        ),
    ],
)
def test_checks_green(
    repo: Repo, github: FakeGitHub, now: datetime, expected: object
) -> None:
    assert pulls.ci_verdict(github.client(), pull_request(repo), SINCE, now) == expected


@pytest.mark.parametrize(
    ("github", "expected"),
    [
        pytest.param(
            FakeGitHub(merged_at=AFTER, state="closed"), Passed(), id="merged"
        ),
        pytest.param(FakeGitHub(state="closed"), Passed(), id="closed-unmerged"),
        pytest.param(FakeGitHub(), Pending(), id="nothing-new"),
        pytest.param(
            FakeGitHub(
                check_runs=[check_run(1, "test", conclusion="failure")],
                logs={1: "boom"},
            ),
            Pending(),
            id="failing-checks-are-not-a-reviewers",
        ),
        pytest.param(
            FakeGitHub(issue_comments=[issue_comment("alice", "Why?", AFTER)]),
            Pending(),
            id="comments-come-from-the-handle",
        ),
    ],
)
def test_closed(repo: Repo, github: FakeGitHub, expected: object) -> None:
    verdict = pulls.closed_verdict(
        github.client(),
        pull_request(repo),
        lambda at: None,
        record_pull_request=ignore_pull_request,
    )

    assert verdict == expected


def test_checks_green_reports_a_conflict_with_the_base_alongside_failures(
    repo: Repo,
) -> None:
    github = FakeGitHub(
        mergeable=False,
        check_runs=[check_run(1, "lint"), check_run(2, "test", conclusion="failure")],
        logs={2: "boom"},
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert isinstance(verdict, Feedback)
    conflict, failure = verdict.items
    assert conflict == FeedbackItem(
        "GitHub",
        f"{repo.branch} has conflicts with main. Fetch origin, merge origin/main "
        f"into {repo.branch}, resolve the conflicts and commit.",
    )
    assert failure.author == "test"


def test_checks_green_waits_while_github_works_out_mergeability(repo: Repo) -> None:
    github = FakeGitHub(mergeable=None, check_runs=[check_run(1, "lint")])

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert verdict == Pending()


def job(id_: int, name: str, *, status: str = "completed", conclusion: str) -> Json:
    return {
        "id": id_,
        "name": name,
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "html_url": f"https://github.com/acme/api/actions/runs/1/job/{id_}",
    }


@pytest.mark.parametrize(
    ("workflow_runs", "jobs", "now", "expected"),
    [
        pytest.param([], {}, SINCE, Pending(), id="nothing-yet"),
        pytest.param([], {}, SINCE + pulls.NO_CHECKS_GRACE, Passed(), id="no-ci"),
        pytest.param(
            [{"id": 1, "status": "queued"}],
            {1: []},
            AFTER_GRACE,
            Pending(),
            id="queued",
        ),
        pytest.param(
            [{"id": 1, "status": "completed"}],
            {1: [job(7, "test", conclusion="success")]},
            SINCE,
            Passed(),
            id="passed",
        ),
        pytest.param(
            [{"id": 1, "status": "completed"}],
            {1: [job(7, "test", conclusion="failure")]},
            SINCE,
            Feedback(
                [
                    FeedbackItem(
                        "test",
                        "test concluded failure.\n\n"
                        "Details: https://github.com/acme/api/actions/runs/1/job/7\n\n"
                        "End of the job's log:\nboom",
                    )
                ]
            ),
            id="failed-with-log",
        ),
    ],
)
def test_checks_green_reads_actions_jobs_when_check_runs_are_refused(
    repo: Repo,
    workflow_runs: list[Json],
    jobs: dict[int, list[Json]],
    now: datetime,
    expected: object,
) -> None:
    github = FakeGitHub(
        checks_forbidden=True, workflow_runs=workflow_runs, jobs=jobs, logs={7: "boom"}
    )
    assert pulls.ci_verdict(github.client(), pull_request(repo), SINCE, now) == expected


@pytest.mark.parametrize(
    "conclusion",
    ["failure", "timed_out", "cancelled", "action_required", "startup_failure"],
)
def test_checks_green_reports_a_failure_with_its_log_tail_without_waiting(
    repo: Repo, conclusion: str
) -> None:
    github = FakeGitHub(
        check_runs=[
            check_run(
                7, "test", conclusion=conclusion, title="2 failed", summary="see log"
            ),
            check_run(8, "slow", status="in_progress"),
        ],
        logs={7: LOG},
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert isinstance(verdict, Feedback)
    [item] = verdict.items
    assert item.author == "test"
    assert item.body.startswith(
        f"test concluded {conclusion}.\n\n2 failed\n\nsee log\n\n"
        "Details: https://github.com/acme/api/runs/7\n\nEnd of the job's log:\n"
    )
    tail = item.body.split("End of the job's log:\n")[1].splitlines()
    assert tail == [f"log line {n}" for n in range(10, 60)]
    log_requests = [r for r in github.requests if "logs" in r.url.path]
    assert [str(r.url) for r in log_requests] == [
        f"https://api.github.com{REPO}/actions/jobs/7/logs",
        f"{LOG_HOST}/logs/7",
    ]
    assert "Authorization" not in log_requests[1].headers


def test_checks_green_ends_the_log_at_the_failed_steps_error(repo: Repo) -> None:
    stamp = "2026-12-24T10:00:00.0000000Z"
    cleanup = [f"{stamp} cleanup {n}" for n in range(60)]
    log = ["ruff: 2 errors", "##[error]Process completed with exit code 1.", *cleanup]
    github = FakeGitHub(
        check_runs=[check_run(7, "lint", conclusion="failure")],
        logs={7: "\n".join(log)},
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert isinstance(verdict, Feedback)
    [item] = verdict.items
    assert item.body.endswith(
        "The job's log up to its last error:\n"
        "ruff: 2 errors\n##[error]Process completed with exit code 1."
    )


@pytest.mark.parametrize("code", [404, 410])
def test_checks_green_says_when_the_log_is_gone(repo: Repo, code: int) -> None:
    github = FakeGitHub(
        check_runs=[check_run(7, "test", conclusion="failure")], logs={7: code}
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert verdict == Feedback(
        [
            FeedbackItem(
                "test",
                "test concluded failure.\n\n"
                "Details: https://github.com/acme/api/runs/7\n\n"
                "The job's log is no longer available.",
            )
        ]
    )


def test_checks_green_raises_other_log_errors(repo: Repo) -> None:
    github = FakeGitHub(
        check_runs=[check_run(7, "test", conclusion="failure")], logs={7: 500}
    )

    with pytest.raises(httpx.HTTPStatusError):
        pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)


def test_checks_green_reads_every_page_of_check_runs(repo: Repo) -> None:
    github = FakeGitHub(
        check_runs=[check_run(1, "lint"), check_run(2, "test", conclusion="failure")],
        logs={2: "boom"},
        page_size=1,
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert isinstance(verdict, Feedback)
    assert [item.author for item in verdict.items] == ["test"]


@pytest.mark.parametrize(
    ("github", "expected"),
    [
        pytest.param(
            FakeGitHub(merged_at=AFTER, state="closed"), Passed(), id="merged"
        ),
        pytest.param(FakeGitHub(state="closed"), Stopped(), id="closed-unmerged"),
        pytest.param(FakeGitHub(), Pending(), id="nothing-new"),
        pytest.param(
            FakeGitHub(
                issue_comments=[issue_comment("alice", "Rename it", AFTER)],
                check_runs=[check_run(3, "ci", conclusion="failure", app="other")],
            ),
            Feedback(
                [
                    FeedbackItem(
                        "ci",
                        "ci concluded failure.\n\n"
                        "Details: https://github.com/acme/api/runs/3",
                    ),
                ]
            ),
            id="failing-checks-and-not-what-was-said",
        ),
    ],
)
def test_merged(repo: Repo, github: FakeGitHub, expected: object) -> None:
    merges: list[datetime] = []

    recorded: list[tuple[str, PullRequestState, str]] = []
    verdict = pulls.review_verdict(
        github.client(),
        pull_request(repo),
        merges.append,
        record_pull_request=lambda *pull: recorded.append(pull),
    )

    assert verdict == expected
    # Only a merge is recorded, and with the time GitHub gives for it.
    merged_at = [] if github.merged_at is None else [SINCE + timedelta(minutes=1)]
    assert merges == merged_at
    assert recorded == [(pull_request(repo).url, github.summary, SHA)]


@pytest.mark.parametrize(
    ("github", "expected"),
    [
        pytest.param(
            FakeGitHub(issue_comments=[issue_comment("alice", "Rename it", AFTER)]),
            [FeedbackItem("alice", "Rename it", PR_KEY)],
            id="new-human-comment",
        ),
        pytest.param(
            FakeGitHub(
                issue_comments=[
                    issue_comment("fledge-bot", "Done\n\n<!-- fledge -->", AFTER),
                    issue_comment("fledge-bot", "Risk\n\n<!-- fledge:risk -->", AFTER),
                    issue_comment("dependabot[bot]", "Bump", AFTER, kind="Bot"),
                ]
            ),
            [],
            id="fledge-and-bot-comments-ignored",
        ),
        pytest.param(
            FakeGitHub(
                issue_comments=[issue_comment("fledge-bot", "Add a docstring", AFTER)],
                review_comments=[review_comment("fledge-bot", "Rename", AFTER, 4)],
            ),
            [
                FeedbackItem("fledge-bot", "On src/app.py line 4:\nRename", PR_KEY),
                FeedbackItem("fledge-bot", "Add a docstring", PR_KEY),
            ],
            id="token-owner-comments-count",
        ),
        pytest.param(
            FakeGitHub(
                issue_comments=[
                    issue_comment(
                        "fledge-bot",
                        "Check the query\n\n<!-- fledge-agent:security -->",
                        AFTER,
                    )
                ]
            ),
            [FeedbackItem("security", "Check the query", PR_KEY, "security")],
            id="an-agents-comment-names-the-agent",
        ),
        pytest.param(
            FakeGitHub(
                issue_comments=[
                    issue_comment("alice", "old", BEFORE),
                    issue_comment("alice", "exactly then", "2026-11-01T12:00:00Z"),
                ]
            ),
            [],
            id="old-comments-ignored",
        ),
        pytest.param(
            FakeGitHub(
                reviews=[
                    review("bob", "CHANGES_REQUESTED", "", AFTER),
                    review("carol", "APPROVED", "", AFTER),
                    review("dave", "APPROVED", "Nice, one nit", AFTER),
                    review("erin", "COMMENTED", "", AFTER),
                    review("frank", "PENDING", "draft", None),
                    review("gina", "CHANGES_REQUESTED", "old", BEFORE),
                ]
            ),
            [
                FeedbackItem("bob", "Changes requested.", PR_KEY),
                FeedbackItem("dave", "Nice, one nit", PR_KEY),
            ],
            id="reviews",
        ),
        pytest.param(
            FakeGitHub(
                review_comments=[
                    review_comment("bob", "Off by one", AFTER, 12),
                    review_comment("bob", "Outdated", AFTER, None),
                    review_comment("bob", "Old", BEFORE, 1),
                ]
            ),
            [
                FeedbackItem("bob", "On src/app.py line 12:\nOff by one", PR_KEY),
                FeedbackItem("bob", "On src/app.py line 3:\nOutdated", PR_KEY),
            ],
            id="review-comments-name-file-and-line",
        ),
        pytest.param(
            FakeGitHub(
                issue_comments=[issue_comment("alice", "second", LATER)],
                reviews=[review("bob", "COMMENTED", "first", AFTER)],
            ),
            [
                FeedbackItem("bob", "first", PR_KEY),
                FeedbackItem("alice", "second", PR_KEY),
            ],
            id="in-order",
        ),
        pytest.param(
            FakeGitHub(
                issue_comments=[
                    issue_comment(
                        "fledge[bot]",
                        "Check the query\n\n<!-- fledge-agent:security -->",
                        AFTER,
                        kind="Bot",
                    )
                ]
            ),
            [FeedbackItem("security", "Check the query", PR_KEY, "security")],
            id="an-agents-comment-counts-when-fledge-posts-as-an-app",
        ),
    ],
)
def test_a_pull_request_reports_what_was_said_on_it(
    repo: Repo, github: FakeGitHub, expected: object
) -> None:
    assert pulls.said(github.client(), pull_request(repo), SINCE) == expected


def test_merged_reports_a_conflict_with_the_base(repo: Repo) -> None:
    github = FakeGitHub(mergeable=False)

    verdict = pulls.review_verdict(
        github.client(),
        pull_request(repo),
        ignore_merge,
        record_pull_request=ignore_pull_request,
    )

    assert verdict == Feedback(
        [
            FeedbackItem(
                "GitHub",
                f"{repo.branch} has conflicts with main. Fetch origin, merge "
                f"origin/main into {repo.branch}, resolve the conflicts and commit.",
            )
        ]
    )


def test_merged_waits_while_github_works_out_mergeability(repo: Repo) -> None:
    github = FakeGitHub(mergeable=None)

    verdict = pulls.review_verdict(
        github.client(),
        pull_request(repo),
        ignore_merge,
        record_pull_request=ignore_pull_request,
    )

    assert verdict == Pending()


def test_a_pull_request_is_asked_for_comments_since_the_given_time(repo: Repo) -> None:
    github = FakeGitHub()

    pulls.said(github.client(), pull_request(repo), SINCE)

    comment_requests = [r for r in github.requests if r.url.path.endswith("comments")]
    assert len(comment_requests) == 2
    assert all(r.url.params["since"] == SINCE.isoformat() for r in comment_requests)


@dataclass(frozen=True)
class UnusedHarness:
    """Replay never runs a turn: the journal has the results."""

    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        raise AssertionError(f"a replay ran a turn: {turn.prompt}")


implementer = Agent("implementer", UnusedHarness())
WORK = WorkItem(
    external_id="12",
    title="Add a greeting",
    body="Say hi in the README.",
    url="https://github.com/acme/api/issues/12",
    repo_url="https://github.com/acme/api",
)


def entry(run: Run, call: PendingCall, result: JsonValue) -> CallRow:
    at = SINCE + timedelta(minutes=call.position)
    return CallRow(
        id=uuid4(),
        run_id=run.id,
        position=call.position,
        kind=call.kind,
        name=call.name,
        function=call.function,
        args=call.args,
        status="succeeded",
        result=result,
        error=None,
        token_hash="",
        started_at=at,
        finished_at=at,
    )


def test_open_pull_request_and_push_prompt_the_agent_then_verify(
    tmp_path: Path,
) -> None:
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "trunk")
    pr = PullRequest(repo, 5, "https://github.com/acme/api/pull/5")
    finished: list[PullRequest] = []

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def publish(run: Run) -> None:
        opened = open_pull_request(implementer, repo, draft=True)
        push(implementer, opened)
        finished.append(opened)

    run = Run(uuid4(), WORK)
    results: list[JsonValue] = [
        {"message": "Opened it.", "structured": None},
        {"repo": repo_json(repo), "number": 5, "url": pr.url},
        {"message": "Pushed.", "structured": None},
        None,
    ]
    journal: list[CallRow] = []
    calls: list[PendingCall] = []
    for result in results:
        outcome = engine.replay(publish, run, SINCE, journal)
        assert isinstance(outcome, engine.Suspended)
        calls.append(outcome.call)
        journal.append(entry(run, outcome.call, result))

    assert engine.replay(publish, run, SINCE, journal) == engine.Succeeded()
    assert finished[-1] == pr
    assert [(c.kind, c.name, c.function) for c in calls] == [
        ("step", "implementer", "fledge.agents:run_turn"),
        ("step", "verify_opened", "fledge.builtin.github.pulls:verify_opened"),
        ("step", "implementer", "fledge.agents:run_turn"),
        ("step", "verify_pushed", "fledge.builtin.github.pulls:verify_pushed"),
    ]
    assert calls[1].args == {"repo": repo_json(repo)}
    assert calls[3].args == {"repo": repo_json(repo)}
    open_prompt = calls[0].args["prompt"]
    assert isinstance(open_prompt, str)
    assert "fledge/abc" in open_prompt
    assert "trunk" in open_prompt
    assert "--draft" in open_prompt
    assert "https://github.com/acme/api/issues/12" in open_prompt
    push_prompt = calls[2].args["prompt"]
    assert isinstance(push_prompt, str)
    assert "fledge/abc" in push_prompt
    assert "merge" in push_prompt


@pytest.mark.usefixtures("token")
def test_a_session_connected_to_a_pull_request_hears_it_and_pushes_to_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    github = FakeGitHub(
        issue_comments=[
            issue_comment("alice", "Rename it", AFTER),
            issue_comment(
                "fledge-bot", "On it\n\n<!-- fledge-agent:implementer -->", AFTER
            ),
        ]
    )
    monkeypatch.setattr(api, "client", lambda token: github.client())
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "trunk")
    pr = PullRequest(repo, 5, "https://github.com/acme/api/pull/5")

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def refine(run: Run) -> None:
        session = implementer.session(repo)
        opened = open_pull_request(session, draft=True)
        session.connect(opened)
        session.run(until=merged(opened), max_rounds=3)

    run = Run(uuid4(), WORK)
    review: JsonValue = {
        "kind": "feedback",
        "items": [
            {"author": "alice", "body": "Rename it", "handle": PR_KEY},
            {"author": "ci", "body": "tests fail", "handle": None},
        ],
    }
    results: list[JsonValue] = [
        {"message": "Opened it.", "structured": None},
        {"repo": repo_json(repo), "number": 5, "url": pr.url},
        review,
        {"message": "Renamed it.", "structured": None},
        "pushed",
        {"kind": "passed"},
    ]
    journal: list[CallRow] = []
    calls: list[PendingCall] = []
    for result in results:
        outcome = engine.replay(refine, run, SINCE, journal)
        assert isinstance(outcome, engine.Suspended)
        calls.append(outcome.call)
        journal.append(entry(run, outcome.call, result))

    assert engine.replay(refine, run, SINCE, journal) == engine.Succeeded()
    assert [(c.kind, c.name) for c in calls] == [
        ("step", "implementer"),
        ("step", "verify_opened"),
        ("wait", "merged"),
        ("step", "implementer"),
        ("step", "push_commits"),
        ("wait", "merged"),
    ]
    open_prompt = calls[0].args["prompt"]
    assert isinstance(open_prompt, str)
    assert "--draft" in open_prompt
    # Opening the pull request connected its branch; the workflow connected
    # the conversation.
    assert list(calls[2].handles) == [BRANCH_KEY, PR_KEY]
    assert calls[3].args["handles"] == [BRANCH_KEY, PR_KEY]
    # While the session waits, the pull request reports what others said on
    # it, and not what the session wrote itself.
    assert calls[2].poll is not None
    assert calls[2].poll(SINCE, ignore_merge, ignore_pull_request) == {
        "kind": "feedback",
        "items": [
            {
                "author": "alice",
                "body": "Rename it",
                "handle": PR_KEY,
                "sender": None,
            }
        ],
    }
    # The agent answers with the pull request's comment tool, which posts
    # under the session's name. Its final message is posted nowhere.
    [tool] = TypeAdapter(list[Tool]).validate_python(calls[3].args["tools"])
    assert (tool.name, tool.handle) == ("comment", PR_KEY)
    assert tool.bound == {"pr": pr_json(repo), "agent": "implementer"}


def test_a_connected_session_asks_the_agent_to_push_what_fledge_cannot(
    tmp_path: Path,
) -> None:
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "trunk")
    pr = PullRequest(repo, 5, "https://github.com/acme/api/pull/5")

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def fix(run: Run) -> None:
        session = implementer.session(repo)
        session.connect(pr.branch)
        session.prompt("Fix it.")

    run = Run(uuid4(), WORK)
    results: list[JsonValue] = [
        {"message": "Fixed.", "structured": None},
        "needs_agent",
        {"message": "Merged and pushed.", "structured": None},
        None,
    ]
    journal: list[CallRow] = []
    calls: list[PendingCall] = []
    for result in results:
        outcome = engine.replay(fix, run, SINCE, journal)
        assert isinstance(outcome, engine.Suspended)
        calls.append(outcome.call)
        journal.append(entry(run, outcome.call, result))

    assert engine.replay(fix, run, SINCE, journal) == engine.Succeeded()
    assert [(c.kind, c.name) for c in calls] == [
        ("step", "implementer"),
        ("step", "push_commits"),
        ("step", "implementer"),
        ("step", "verify_pushed"),
    ]
    push_prompt = calls[2].args["prompt"]
    assert isinstance(push_prompt, str)
    assert "merge" in push_prompt


def test_the_agent_keeps_its_sessions_tools_when_it_opens_and_pushes(
    tmp_path: Path,
) -> None:
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "trunk")

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def fix(run: Run) -> None:
        session = implementer.session(repo)
        session.connect(linear.issue(run.work))
        open_pull_request(session)
        session.prompt("Fix it.")

    run = Run(uuid4(), WORK)
    results: list[JsonValue] = [
        {"message": "Opened it.", "structured": None},
        {"repo": repo_json(repo), "number": 5, "url": "https://example.com/pull/5"},
        {"message": "Fixed.", "structured": None},
        "needs_agent",
        {"message": "Merged and pushed.", "structured": None},
        None,
    ]
    journal: list[CallRow] = []
    tools: list[list[str]] = []
    for result in results:
        outcome = engine.replay(fix, run, SINCE, journal)
        assert isinstance(outcome, engine.Suspended)
        if outcome.call.name == "implementer":
            given = TypeAdapter(list[Tool]).validate_python(outcome.call.args["tools"])
            tools.append([tool.name for tool in given])
        journal.append(entry(run, outcome.call, result))

    assert engine.replay(fix, run, SINCE, journal) == engine.Succeeded()
    assert tools == [["comment_on_issue", "set_issue_status"]] * 3


@pytest.mark.usefixtures("token")
def test_a_session_connected_only_to_the_conversation_follows_pushes_and_never_pushes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "trunk")
    pr = PullRequest(repo, 5, "https://github.com/acme/api/pull/5")
    github = FakeGitHub()
    monkeypatch.setattr(api, "client", lambda token: github.client())

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def review(run: Run) -> None:
        session = implementer.session(repo, name="reviewer")
        session.connect(pr)
        session.prompt("Review it.")
        session.run(until=closed(pr), max_rounds=3)

    run = Run(uuid4(), WORK)
    old = "b" * 40
    pushed: JsonValue = {
        "kind": "feedback",
        "items": [{"author": "github", "body": "new head", "handle": PR_KEY}],
    }
    results: list[JsonValue] = [
        old,
        {"message": "Fine.", "structured": None},
        pushed,
        SHA,
        {"message": "Still fine.", "structured": None},
        {"kind": "passed"},
    ]
    journal: list[CallRow] = []
    calls: list[PendingCall] = []
    polled: list[JsonValue] = []
    for result in results:
        outcome = engine.replay(review, run, SINCE, journal)
        assert isinstance(outcome, engine.Suspended)
        call = outcome.call
        if call.poll is not None:
            polled.append(call.poll(SINCE, ignore_merge, ignore_pull_request))
        calls.append(call)
        journal.append(entry(run, call, result))

    # The checkout is moved to the pull request's head before each turn, and
    # nothing is pushed after one.
    assert engine.replay(review, run, SINCE, journal) == engine.Succeeded()
    assert [c.name for c in calls] == [
        "checkout_head",
        "implementer",
        "closed",
        "checkout_head",
        "implementer",
        "closed",
    ]
    assert calls[1].args["session"] == "reviewer"
    # The session last looked at `old`, and the fake's head is SHA: a push.
    # Once its checkout is at SHA there is nothing new.
    assert polled == [
        {
            "kind": "feedback",
            "items": [
                {
                    "author": "github",
                    "body": (
                        "New commits were pushed to the pull request. Its head "
                        f"is now {SHA}, and was {old} when you last looked. The "
                        f"checkout is at the new head. `git diff {old} {SHA}` "
                        "shows what changed."
                    ),
                    "handle": PR_KEY,
                    "sender": None,
                }
            ],
        },
        None,
    ]


@pytest.mark.parametrize(
    ("github", "seen", "reported"),
    [
        pytest.param(FakeGitHub(), None, False, id="before-the-first-turn"),
        pytest.param(FakeGitHub(), SHA, False, id="same-head"),
        pytest.param(FakeGitHub(), "b" * 40, True, id="new-head"),
        pytest.param(
            FakeGitHub(state="closed", merged_at=AFTER), "b" * 40, False, id="merged"
        ),
    ],
)
def test_a_pull_request_reports_a_head_the_session_has_not_seen(
    repo: Repo, github: FakeGitHub, seen: str | None, *, reported: bool
) -> None:
    items = pulls.pushed_since(github.client(), pull_request(repo), seen)

    assert [item.author for item in items] == (["github"] if reported else [])


def test_open_pull_request_without_draft_does_not_ask_for_one(tmp_path: Path) -> None:
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "main")

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def publish(run: Run) -> None:
        open_pull_request(implementer, repo)

    outcome = engine.replay(publish, Run(uuid4(), WORK), SINCE, [])

    assert isinstance(outcome, engine.Suspended)
    prompt = outcome.call.args["prompt"]
    assert isinstance(prompt, str)
    assert "draft" not in prompt


def test_open_pull_request_for_work_without_a_link_references_no_ticket(
    tmp_path: Path,
) -> None:
    repo = Repo("https://github.com/acme/api", tmp_path, "fledge/abc", "main")

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def publish(run: Run) -> None:
        open_pull_request(implementer, repo)

    work = replace(WORK, url=None)
    outcome = engine.replay(publish, Run(uuid4(), work), SINCE, [])

    assert isinstance(outcome, engine.Suspended)
    prompt = outcome.call.args["prompt"]
    assert isinstance(prompt, str)
    assert "ticket" not in prompt
    assert "None" not in prompt


@pytest.mark.usefixtures("token")
def test_checks_green_wait_polls_github_with_the_token(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    github = FakeGitHub(check_runs=[check_run(1, "lint", status="queued")])
    tokens = use_fake_github(monkeypatch, github)
    pr = pull_request(repo)

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def gated(run: Run) -> None:
        for _ in until(checks_green(pr), max_rounds=1):
            pass

    outcome = engine.replay(gated, Run(uuid4(), WORK), SINCE, [])

    assert isinstance(outcome, engine.Suspended)
    poll = outcome.call.poll
    assert poll is not None
    assert outcome.call.kind == "wait"
    assert outcome.call.args["since"] == SINCE.isoformat()
    assert poll(SINCE, ignore_merge, ignore_pull_request) is None
    github.check_runs = [check_run(1, "lint")]
    assert poll(SINCE, ignore_merge, ignore_pull_request) == {"kind": "passed"}
    assert tokens == [CREDENTIAL, CREDENTIAL]


def test_merged_wait_needs_a_token(repo: Repo) -> None:
    pr = pull_request(repo)

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def gated(run: Run) -> None:
        for _ in until(merged(pr), max_rounds=1):
            pass

    outcome = engine.replay(gated, Run(uuid4(), WORK), SINCE, [])

    assert isinstance(outcome, engine.Suspended)
    poll = outcome.call.poll
    assert poll is not None
    with pytest.raises(MissingTokenError, match="GITHUB_TOKEN"):
        poll(SINCE, ignore_merge, ignore_pull_request)


@pytest.mark.usefixtures("token")
def test_checks_green_gives_a_late_push_the_whole_grace_period(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    github = FakeGitHub()
    use_fake_github(monkeypatch, github)
    pr = pull_request(repo)

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def gated(run: Run) -> None:
        for _ in until(checks_green(pr), max_rounds=1):
            pass

    outcome = engine.replay(gated, Run(uuid4(), WORK), SINCE, [])

    assert isinstance(outcome, engine.Suspended)
    poll = outcome.call.poll
    assert poll is not None
    # The loop last had feedback long ago (SINCE), but this wait only just
    # began, so CI that has not registered yet is still worth waiting for.
    assert poll(datetime.now(UTC), ignore_merge, ignore_pull_request) is None
    assert poll(SINCE, ignore_merge, ignore_pull_request) == {"kind": "passed"}


@pytest.mark.usefixtures("token")
def test_merged_wait_records_when_github_says_it_merged(
    monkeypatch: pytest.MonkeyPatch, repo: Repo
) -> None:
    use_fake_github(monkeypatch, FakeGitHub(merged_at=AFTER, state="closed"))
    pr = pull_request(repo)

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def gated(run: Run) -> None:
        for _ in until(merged(pr), max_rounds=1):
            pass

    outcome = engine.replay(gated, Run(uuid4(), WORK), SINCE, [])

    assert isinstance(outcome, engine.Suspended)
    poll = outcome.call.poll
    assert poll is not None
    merges: list[datetime] = []
    assert poll(SINCE, merges.append, ignore_pull_request) == {"kind": "passed"}
    assert merges == [SINCE + timedelta(minutes=1)]


OTHER = "b" * 40


@pytest.mark.parametrize(
    ("github", "after", "checks", "expected"),
    [
        (FakeGitHub(check_runs=[check_run(1, "lint")]), SHA, "any", Pending()),
        (FakeGitHub(), OTHER, "any", Passed()),
        (FakeGitHub(check_runs=[check_run(1, "lint")]), OTHER, "passing", Passed()),
        (FakeGitHub(), OTHER, "passing", Pending()),
        (
            FakeGitHub(check_runs=[check_run(1, "lint", status="queued")]),
            OTHER,
            "passing",
            Pending(),
        ),
        (
            FakeGitHub(check_runs=[check_run(1, "lint", conclusion="failure")]),
            OTHER,
            "passing",
            Pending(),
        ),
        (FakeGitHub(state="closed"), OTHER, "any", Stopped()),
        (FakeGitHub(state="closed", merged_at=AFTER), SHA, "passing", Passed()),
    ],
    ids=[
        "the same head, as after the run's own push",
        "a new head",
        "a new head with passing checks",
        "a new head with no checks yet",
        "a new head with checks running",
        "a new head with a failing check",
        "closed",
        "merged",
    ],
)
def test_pushed(
    repo: Repo, github: FakeGitHub, after: str, checks: pulls.Checks, expected: object
) -> None:
    github.logs = {1: "boom"}
    merges: list[datetime] = []

    verdict = pulls.push_verdict(
        github.client(),
        pull_request(repo),
        after,
        checks,
        merges.append,
        record_pull_request=ignore_pull_request,
    )

    assert verdict == expected
    assert bool(merges) == (github.merged_at is not None)


@pytest.mark.usefixtures("token")
def test_checkout_head_moves_the_checkout_to_the_pushed_commit(
    monkeypatch: pytest.MonkeyPatch, repo: Repo, tmp_path: Path
) -> None:
    (repo.path / "README.md").write_text("hello\nhi\nagain\n")
    git(repo.path, "commit", "--all", "--message", "greet again")
    pushed_sha = git(repo.path, "rev-parse", "HEAD")
    git(repo.path, "push", "origin", "HEAD:refs/pull/5/head")
    git(repo.path, "reset", "--hard", "HEAD~1")
    use_fake_github(monkeypatch, FakeGitHub())

    result = pulls.checkout_head.execute(FakeContext(tmp_path), {"pr": pr_json(repo)})

    assert result == pushed_sha
    assert git(repo.path, "rev-parse", "HEAD") == pushed_sha
    assert git(repo.path, "branch", "--show-current") == repo.branch


@pytest.mark.usefixtures("token")
def test_checkout_head_refuses_to_discard_uncommitted_work(
    monkeypatch: pytest.MonkeyPatch, repo: Repo, tmp_path: Path
) -> None:
    make_dirty(repo)
    use_fake_github(monkeypatch, FakeGitHub())

    with pytest.raises(RuntimeError, match="uncommitted changes"):
        pulls.checkout_head.execute(FakeContext(tmp_path), {"pr": pr_json(repo)})


@pytest.mark.usefixtures("token")
def test_checkout_head_discards_uncommitted_work_when_told_to(
    monkeypatch: pytest.MonkeyPatch, repo: Repo, tmp_path: Path
) -> None:
    git(repo.path, "push", "origin", "HEAD:refs/pull/5/head")
    head = git(repo.path, "rev-parse", "HEAD")
    make_dirty(repo)
    use_fake_github(monkeypatch, FakeGitHub())
    ctx = FakeContext(tmp_path)

    result = pulls.checkout_head.execute(ctx, {"pr": pr_json(repo), "discard": True})

    assert result == head
    assert "discarding uncommitted changes" in "\n".join(ctx.logs)


@pytest.mark.usefixtures("token")
def test_checkout_head_says_when_the_pull_request_is_merged(
    monkeypatch: pytest.MonkeyPatch, repo: Repo, tmp_path: Path
) -> None:
    before = git(repo.path, "rev-parse", "HEAD")
    use_fake_github(monkeypatch, FakeGitHub(state="closed", merged_at=AFTER))

    result = pulls.checkout_head.execute(FakeContext(tmp_path), {"pr": pr_json(repo)})

    assert result is None
    assert git(repo.path, "rev-parse", "HEAD") == before


def follow(
    repo: Repo, results: list[JsonValue]
) -> tuple[object, list[str], list[PendingCall]]:
    """Run a workflow that loops over each_push against journalled results."""
    pr = pull_request(repo)
    seen: list[str] = []

    @workflow(trigger=GitHubIssues("acme/api", "fledge"))
    def following(run: Run) -> None:
        seen.clear()
        seen.extend(each_push(pr, checks="any"))

    run = Run(uuid4(), WORK)
    journal: list[CallRow] = []
    calls: list[PendingCall] = []
    for result in results:
        outcome = engine.replay(following, run, SINCE, journal)
        assert isinstance(outcome, engine.Suspended)
        calls.append(outcome.call)
        journal.append(entry(run, outcome.call, result))
    return engine.replay(following, run, SINCE, journal), seen, calls


def test_each_push_yields_each_commit_until_the_pull_request_is_merged(
    repo: Repo,
) -> None:
    outcome, seen, calls = follow(
        repo, [SHA, {"kind": "passed"}, OTHER, {"kind": "passed"}, None]
    )

    assert outcome == engine.Succeeded()
    assert seen == [SHA, OTHER]
    assert [(c.kind, c.name) for c in calls] == [
        ("step", "checked_out_commit"),
        ("wait", "pushed"),
        ("step", "checkout_head"),
        ("wait", "pushed"),
        ("step", "checkout_head"),
    ]
    assert [c.args["after"] for c in calls if c.kind == "wait"] == [SHA, OTHER]
    assert calls[1].args["checks"] == "any"


def test_each_push_stops_the_run_when_the_pull_request_is_closed(repo: Repo) -> None:
    outcome, seen, _ = follow(repo, [SHA, {"kind": "stopped"}])

    assert outcome == engine.Cancelled()
    assert seen == [SHA]


def test_multiline_error_is_kept(repo: Repo) -> None:
    log = "\n".join(
        [
            "2026-12-24T10:00:00.1000000Z ##[endgroup]",
            '2026-12-24T10:00:01.0000000Z ##[error]No release type found in "Add thing".',
            "",
            "Available types:",
            " - feat",
            "2026-12-24T10:00:01.2000000Z Cleaning up orphan processes",
        ]
    )
    github = FakeGitHub(
        check_runs=[check_run(7, "title", conclusion="failure")], logs={7: log}
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert isinstance(verdict, Feedback)
    [item] = verdict.items
    assert " - feat" in item.body
    assert "Cleaning up" not in item.body


def test_long_error_keeps_its_headline(repo: Repo) -> None:
    log = "\n".join(
        [
            "2026-12-24T10:00:00.0000000Z checking schema of deploy.yml",
            "2026-12-24T10:00:01.0000000Z ##[error]Validation of deploy.yml failed:",
            *[f"  - services[{n}].image is required" for n in range(60)],
            "2026-12-24T10:00:02.0000000Z Cleaning up orphan processes",
        ]
    )
    github = FakeGitHub(
        check_runs=[check_run(7, "validate", conclusion="failure")], logs={7: log}
    )

    verdict = pulls.ci_verdict(github.client(), pull_request(repo), SINCE, SINCE)

    assert isinstance(verdict, Feedback)
    [item] = verdict.items
    assert "checking schema" in item.body
    assert "Validation of deploy.yml failed" in item.body
    assert "services[59]" in item.body
    assert "Cleaning up" not in item.body
