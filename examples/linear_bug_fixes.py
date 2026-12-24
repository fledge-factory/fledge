"""Fixes Linear bug tickets.

One run follows each unfinished issue of the Linear team that carries the Bug
label. An agent reproduces the bug in a failing test, fixes it and opens a
pull request. It then answers failing checks, reviews and comments, and the
workflow merges the pull request as soon as GitHub allows it: once the reviews
and checks the repository requires have passed.

`mergeable` is a custom wait: the built-in `merged`, which also passes once
GitHub would allow the merge. It only checks; `merge_unless_merged` merges
after it, so that nothing is merged before the agent has seen a comment that
was already waiting.

Add LINEAR_CLIENT_ID and LINEAR_CLIENT_SECRET to `.env` for the trigger.
"""

from datetime import UTC, datetime

import httpx
from pydantic import BaseModel

from fledge import (
    Agent,
    Passed,
    Pending,
    Run,
    StepContext,
    Verdict,
    WaitContext,
    step,
    wait,
    workflow,
)
from fledge.builtin import linear
from fledge.builtin.github import (
    PullRequest,
    api,
    checks_green,
    mark_ready,
    open_pull_request,
)
from fledge.builtin.github.pulls import merge_pull_request, review_verdict
from fledge.builtin.harnesses import ClaudeCode
from fledge.builtin.triggers import LinearIssues
from fledge.git import clone_repo, git

REPO = "owner/name"

FIX = """\
Fix this bug in the repository in the current working directory.

{work.ref}: {work.title}
{work.url}

{work.body}

1. Find the cause. Read the code the report points at before changing anything.
2. Write a test that fails because of the bug.
3. Fix the cause, not the symptom, and keep the change to what the fix needs.
4. Run the project's checks and commit your work on the current branch.

Do not push and do not open a pull request yet: you will be asked to. End with
a short summary of the cause and the fix.
"""

fixer = Agent("fixer", ClaudeCode())


class _PullRequestState(BaseModel):
    mergeable_state: str
    merged_at: str | None


def _state(client: httpx.Client, pr: PullRequest) -> _PullRequestState:
    response = client.get(f"/repos/{REPO}/pulls/{pr.number}")
    response.raise_for_status()
    return _PullRequestState.model_validate_json(response.content)


@wait
def mergeable(ctx: WaitContext, pr: PullRequest) -> Verdict:
    """Passes when the pull request is merged, or GitHub would allow the merge.

    Until then, the feedback is failing checks and conflicts with the base.
    """
    with api.client(api.token()) as client:
        verdict = review_verdict(
            client,
            pr,
            ctx.record_merge,
            record_pull_request=ctx.record_pull_request,
        )
        # "clean" is GitHub's word for mergeable with every required review
        # and check in place.
        if (
            isinstance(verdict, Pending)
            and _state(client, pr).mergeable_state == "clean"
        ):
            return Passed()
        return verdict


@step
def merge_unless_merged(ctx: StepContext, pr: PullRequest) -> None:
    """Merge the pull request, unless a person did while the wait passed."""
    with api.client(api.token()) as client:
        if _state(client, pr).merged_at is not None:
            return
        sha = git(pr.repo.path, "rev-parse", "HEAD")
        merge_pull_request(client, pr, sha, "squash")
    ctx.record_merge(datetime.now(UTC))
    ctx.record_pull_request(pr.url, "merged")
    ctx.log(f"merged {pr.url} at {sha}")


@workflow(trigger=LinearIssues(team="ENG", label="Bug", repo=REPO))
def linear_bug_fixes(run: Run) -> None:
    repo = clone_repo(run.work.repo_url)
    session = fixer.session(repo)
    # Connected to the issue, the agent can comment on it and move its status,
    # and is given what people write there.
    session.connect(linear.issue(run.work))
    session.prompt(FIX.format(work=run.work))

    # Connected to the pull request, the agent is given its reviews and
    # comments and answers them there. Its commits are pushed after each turn.
    pr = open_pull_request(session, draft=True)
    session.connect(pr)
    session.run(until=checks_green(pr), max_rounds=5)
    mark_ready(pr)

    # If the pull request is closed without merging, the run is cancelled.
    session.run(until=mergeable(pr), max_rounds=20)
    merge_unless_merged(pr)
