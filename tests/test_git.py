import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from pydantic import JsonValue

from fledge.core import PullRequestState, WorkItem
from fledge.git import GitError, clone_repo
from fledge.handles import Event
from fledge.harnesses import Usage

GITHUB_CREDENTIAL = "ghp_test_credential"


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


def make_origin(tmp_path: Path, name: str, branch: str) -> Path:
    """A bare repository with one commit on `branch`."""
    seed = tmp_path / f"seed-{name}"
    seed.mkdir()
    git(seed, "init", "--initial-branch", branch)
    (seed / "README.md").write_text("hello\n")
    git(seed, "add", "README.md")
    git(seed, "commit", "--message", "initial")
    bare = tmp_path / f"{name}.git"
    git(tmp_path, "clone", "--bare", str(seed), str(bare))
    return bare


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    return make_origin(tmp_path, "origin", "main")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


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
    agent_events: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        self.logs.append(message)

    def agent_event(self, message: str) -> None:
        self.agent_events.append(message)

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
        raise NotImplementedError

    def record_merge(self, at: datetime) -> None:
        del at

    def record_pull_request(
        self, url: str, state: PullRequestState, head: str | None = None
    ) -> None:
        del url, state, head


@pytest.mark.parametrize(
    ("ref", "prefix"),
    [("ENG-123", "fledge/eng-123-"), ("acme/api#142", "fledge/acme-api-142-")],
)
def test_clone_repo_names_the_branch_after_the_work_items_ref(
    origin: Path, workspace: Path, ref: str, prefix: str
) -> None:
    ctx = FakeContext(workspace)
    ctx.work = replace(ctx.work, ref=ref)

    result = clone_repo.execute(ctx, {"url": str(origin)})

    branch = prefix + ctx.run_id.hex[:8]
    assert result == {
        "url": str(origin),
        "path": str(workspace / "repos" / "origin"),
        "branch": branch,
        "base": "main",
    }
    assert git(workspace / "repos" / "origin", "branch", "--show-current") == branch


@pytest.mark.parametrize("with_token", [True, False])
def test_clone_repo_checks_out_the_run_branch_without_persisting_the_token(
    monkeypatch: pytest.MonkeyPatch, origin: Path, workspace: Path, with_token: bool
) -> None:
    if with_token:
        monkeypatch.setenv("GITHUB_TOKEN", GITHUB_CREDENTIAL)
    ctx = FakeContext(workspace)

    result = clone_repo.execute(ctx, {"url": str(origin)})

    path = workspace / "repos" / "origin"
    branch = f"fledge/{ctx.run_id.hex[:8]}"
    assert result == {
        "url": str(origin),
        "path": str(path),
        "branch": branch,
        "base": "main",
    }
    assert (path / "README.md").read_text() == "hello\n"
    assert git(path, "branch", "--show-current") == branch
    assert git(path, "remote", "get-url", "origin") == str(origin)
    assert GITHUB_CREDENTIAL not in (path / ".git" / "config").read_text()


def test_clone_repo_detects_a_default_branch_other_than_main(
    tmp_path: Path, workspace: Path
) -> None:
    origin = make_origin(tmp_path, "api", "trunk")

    result = clone_repo.execute(FakeContext(workspace), {"url": str(origin)})

    assert isinstance(result, dict)
    assert result["base"] == "trunk"


def test_clone_repo_puts_each_repository_in_its_own_directory(
    tmp_path: Path, workspace: Path
) -> None:
    ctx = FakeContext(workspace)
    first = make_origin(tmp_path, "api", "main")
    second = make_origin(tmp_path, "web", "main")

    clone_repo.execute(ctx, {"url": str(first)})
    clone_repo.execute(ctx, {"url": str(second)})

    assert sorted(p.name for p in (workspace / "repos").iterdir()) == ["api", "web"]


def test_clone_repo_fails_when_the_directory_is_taken(
    origin: Path, workspace: Path
) -> None:
    ctx = FakeContext(workspace)
    clone_repo.execute(ctx, {"url": str(origin)})

    with pytest.raises(GitError, match="clone"):
        clone_repo.execute(ctx, {"url": str(origin)})
