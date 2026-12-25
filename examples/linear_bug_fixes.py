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

from datetime import UTC, datetime, timedelta

import httpx
from pydantic import BaseModel

from fledge import (
    Agent,
    Passed,
    Pending,
    Run,
    StepContext,
    StepFailed,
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
    merged,
    open_pull_request,
)
from fledge.builtin.github.pulls import merge_pull_request, review_verdict
from fledge.builtin.harnesses import ClaudeCode
from fledge.builtin.triggers import LinearIssues
from fledge.git import clone_repo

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


class _Head(BaseModel):
    sha: str


class _PullRequestState(BaseModel):
    state: str
    mergeable_state: str
    merged_at: datetime | None
    head: _Head


# What GitHub calls a pull request it would merge: every required review and
# check is in place, whether or not an optional check fails ("unstable").
RETRY_DELAY = timedelta(minutes=2)
MERGE_ATTEMPTS = 3
_MERGEABLE = frozenset({"clean", "unstable", "has_hooks"})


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
        state = _state(client, pr)
        if (
            state.state == "open"
            and state.merged_at is None
            and state.mergeable_state in _MERGEABLE
        ):
            ctx.record_pull_request(pr.url, "open", state.head.sha)
            return Passed()
        return review_verdict(
            client,
            pr,
            ctx.record_merge,
            record_pull_request=ctx.record_pull_request,
        )


@wait
def retry_delay(ctx: WaitContext, pr: PullRequest) -> Verdict:
    """Passes some minutes after the wait began, so that a refused merge is not
    retried at once, or as soon as the pull request is merged. Unlike
    `mergeable` it has no feedback: a failing optional check is no reason to
    wait longer."""
    with api.client(api.token()) as client:
        if _state(client, pr).state == "closed":
            # Merged or closed: `review_verdict` records which, and passes or stops.
            return review_verdict(
                client,
                pr,
                ctx.record_merge,
                record_pull_request=ctx.record_pull_request,
            )
    # The one place this reads the real clock: waits may, workflow bodies may not.
    if datetime.now(UTC) >= ctx.started_at + RETRY_DELAY:
        return Passed()
    return Pending()


@step
def merge_unless_merged(ctx: StepContext, pr: PullRequest) -> None:
    """Merge the pull request, unless a person did while the wait passed.

    It merges the head GitHub has now, which may hold a commit that a person
    pushed after the wait passed. GitHub still refuses it while a required
    check on that commit is missing.
    """
    with api.client(api.token()) as client:
        state = _state(client, pr)
        if state.merged_at is not None:
            ctx.record_merge(state.merged_at)
            ctx.record_pull_request(pr.url, "merged", state.head.sha)
            return
        merge_pull_request(client, pr, state.head.sha, "squash")
    ctx.record_merge(datetime.now(UTC))
    ctx.record_pull_request(pr.url, "merged")
    ctx.log(f"merged {pr.url} at {state.head.sha}")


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
    # GitHub may refuse the merge for a reason the wait cannot see. A brief
    # one, such as another pull request merging into the base at the same
    # moment, clears after a pause. After a few attempts the run stops trying
    # and keeps answering the pull request until a person merges it, so that a
    # lasting refusal, such as squash merging being turned off, does not grow
    # the journal for ever.
    for attempt in range(MERGE_ATTEMPTS):
        try:
            merge_unless_merged(pr)
        except StepFailed:
            if attempt < MERGE_ATTEMPTS - 1:
                session.run(until=retry_delay(pr), max_rounds=20)
                session.run(until=mergeable(pr), max_rounds=20)
        else:
            return
    session.run(until=merged(pr), max_rounds=20)
