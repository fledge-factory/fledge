"""Running git in the run workspace, and the step that clones into it."""

import base64
import os
import re
import subprocess
from pathlib import Path

from fledge.core import Repo, StepContext
from fledge.engine import step

GITHUB_TOKEN_ENV = "GITHUB_TOKEN"  # noqa: S105 - name of an env var, not a secret

_COMMIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "fledge",
    "GIT_AUTHOR_EMAIL": "fledge@users.noreply.github.com",
    "GIT_COMMITTER_NAME": "fledge",
    "GIT_COMMITTER_EMAIL": "fledge@users.noreply.github.com",
}


class GitError(RuntimeError):
    pass


def _git_env(token: str | None) -> dict[str, str]:
    # The workspace is shared with the agent step, so the token must not land in
    # .git/config or the remote URL. It is handed to this one git process as an
    # http.extraHeader through GIT_CONFIG_* environment variables, which git
    # reads as command-line config: not persisted, and not visible in the
    # process's argument list. The header is scoped to github.com so a remote
    # pointing anywhere else never receives it.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if token is not None:
        basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
        env |= {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraHeader",
            "GIT_CONFIG_VALUE_0": f"Authorization: Basic {basic}",
        }
    return env


def git(workspace: Path, *args: str, token: str | None = None) -> str:
    result = subprocess.run(  # noqa: S603 - fixed git argv, no shell
        ["git", *args],  # noqa: S607 - git is resolved from PATH in the step image
        cwd=workspace,
        env=_git_env(token),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise GitError(
            f"git {args[0]} failed with exit code {result.returncode}: "
            f"{result.stderr.strip()}"
        )
    return result.stdout.strip()


def prepare_agent_git() -> None:
    """Let an agent in this container commit, and push with the configured token.

    The credential helper goes in the container's own git config, so the token
    is never written to the workspace.
    """
    for name, value in _COMMIT_IDENTITY.items():
        os.environ.setdefault(name, value)
    if os.environ.get(GITHUB_TOKEN_ENV):
        subprocess.run(
            ["gh", "auth", "setup-git"],  # noqa: S607 - gh is resolved from PATH in the step image
            check=True,
        )


def _repository_name(url: str) -> str:
    name = re.split(r"[/:]", url.rstrip("/"))[-1].removesuffix(".git")
    if not name:
        raise ValueError(f"cannot tell the repository's name from {url!r}")
    return name


def clone(workspace: Path, url: str) -> Path:
    """Clone into the workspace's own directory for the repository.

    Uses GITHUB_TOKEN when it is set; without it the clone is anonymous, which
    works for public repositories and fails for private ones.
    """
    path = workspace / "repos" / _repository_name(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    git(
        path.parent,
        "clone",
        "--",
        url,
        str(path),
        token=os.environ.get(GITHUB_TOKEN_ENV),
    )
    return path


@step
def clone_repo(ctx: StepContext, url: str) -> Repo:
    """Clone into the workspace and check out the run's working branch."""
    path = clone(ctx.workspace, url)
    base = git(path, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
    base = base.removeprefix("origin/")
    # Issue trackers link a pull request to its ticket by finding the ticket's
    # ref in the branch name, so the ref goes in when the work item has one.
    slug = re.sub(r"[^a-z0-9]+", "-", (ctx.work.ref or "").lower()).strip("-")
    short = ctx.run_id.hex[:8]
    branch = f"fledge/{slug}-{short}" if slug else f"fledge/{short}"
    git(path, "switch", "--create", branch)
    ctx.log(f"cloned {url} into {path} on {branch}, based on {base}")
    return Repo(url, path, branch, base)
