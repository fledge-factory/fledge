"""Fixes Linear bug tickets.

One run follows each unfinished issue of the Linear team that carries the Bug
label. An agent reproduces the bug in a failing test, fixes it and opens a
pull request. It then answers failing checks, reviews and comments, and the
workflow merges the pull request as soon as GitHub allows it: once the reviews
and checks the repository requires have passed.

`merged_when_able` is a custom wait: the built-in `merged`, with the merge
added.

Add LINEAR_CLIENT_ID and LINEAR_CLIENT_SECRET to `.env` for the trigger.
"""

from fledge import Agent, Run, Verdict, WaitContext, wait, workflow
from fledge.builtin import linear
from fledge.builtin.github import (
    PullRequest,
    api,
    checks_green,
    mark_ready,
    open_pull_request,
)
from fledge.builtin.github.pulls import review_verdict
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


@wait
def merged_when_able(ctx: WaitContext, pr: PullRequest) -> Verdict:
    """Passes when the pull request is merged, and merges it once GitHub allows.

    Until then, the feedback is failing checks and conflicts with the base.
    """
    with api.client(api.token()) as client:
        # GitHub refuses while a required review or check is missing, and the
        # verdict below is the same whether this merged it or a person did.
        client.put(
            f"/repos/{REPO}/pulls/{pr.number}/merge", json={"merge_method": "squash"}
        )
        return review_verdict(
            client,
            pr,
            ctx.record_merge,
            record_pull_request=ctx.record_pull_request,
        )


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
    session.run(until=merged_when_able(pr), max_rounds=20)
