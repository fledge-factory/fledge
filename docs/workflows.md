---
title: Workflows
nav_order: 3
---

# Workflows

A workflow is a Python function in the `workflows/` directory. It runs once
per work item and calls steps, agents and checks.

```python
# workflows/tickets.py
from fledge import Agent, Run, workflow
from fledge.builtin.github import (
    checks_green,
    mark_ready,
    merged,
    open_pull_request,
)
from fledge.builtin.harnesses import ClaudeCode
from fledge.builtin.triggers import GitHubIssues
from fledge.git import clone_repo

IMPLEMENT = """\
Resolve this ticket: {work.title}
{work.url}

{work.body}

Commit your work on the current branch. Do not push.
"""

implementer = Agent("implementer", ClaudeCode())


@workflow(trigger=GitHubIssues(repo="owner/name", label="fledge"))
def tickets(run: Run) -> None:
    repo = clone_repo(run.work.repo_url)
    session = implementer.session(repo)
    session.prompt(IMPLEMENT.format(work=run.work))

    pr = open_pull_request(session, draft=True)
    session.connect(pr)
    session.run(until=checks_green(pr), max_rounds=5)
    mark_ready(pr)

    session.run(until=merged(pr), max_rounds=20)
```

The function's name is the workflow's name. `run.work` is the ticket:
`external_id`, `title`, `body`, `url` and `repo_url`.

Fledge re-reads the workflows folder every `FLEDGE_POLL_INTERVAL_SECONDS`, so an
added, changed or removed workflow takes effect without a restart. Runs already
in progress finish on the code they started with. If the changed files fail to
load, for example from a syntax error, fledge keeps running the last working
workflows and shows the error on the workflows page until the files load.

## Agents

An agent is a name, a harness and an optional sandbox:

```python
implementer = Agent("implementer", ClaudeCode(model="claude-sonnet-5-5"))
reviewer = Agent("reviewer", Codex())
```

`agent.prompt(prompt, repo)` runs the agent in the repository until it stops,
and returns its final message. An agent keeps one session for the whole run,
so each prompt continues where the last one left off. Give each agent in a
workflow its own name.

### Sessions

`agent.session(repo)` is the agent at work in one repository. Connect it to a
pull request and the agent is given the reviews and comments made there, and
a tool to comment on it with:

```python
session = implementer.session(repo)
session.prompt(IMPLEMENT.format(work=run.work))

pr = open_pull_request(session, draft=True)
session.connect(pr)
session.run(until=merged(pr), max_rounds=20)
```

`session.run(until=check, max_rounds=n)` prompts the agent with each round of
feedback until the check passes. A round is the check's own feedback, such as
failing CI, together with what was said on the connected pull request.

`open_pull_request(session)` also connects the session to the pull request's
branch, so the agent's commits are pushed after each turn. A session that
works on a pull request it did not open connects the branch itself with
`session.connect(pr.branch)`.

Several agents can work on one pull request. Each is given what the others
wrote and not its own comments. Two sessions of the same agent in one run need
different names: `agent.session(repo, name="security")`.

A session that is connected to a pull request and not to its branch follows
it as a reviewer does. Its checkout is moved to the pull request's head before
each turn, and a push is a round of feedback like a comment is. This workflow
has two agents review every pull request, each with its own instructions,
until it is merged or closed:

```python
general = Agent("general", ClaudeCode())
security = Agent("security", ClaudeCode())


def review(agent: Agent, instructions: str, pr: PullRequest) -> None:
    session = agent.session(pr.repo)
    session.connect(pr)
    session.prompt(instructions)
    session.run(until=closed(pr), max_rounds=20)


@workflow(trigger=GitHubPullRequests(repo="owner/name", checks="any"))
def code_review(run: Run) -> None:
    pr = checkout_pull_request(run.work)
    parallel(
        lambda: review(general, GENERAL, pr),
        lambda: review(security, SECURITY, pr),
    )
```

`parallel` runs each function as a branch of the run, with the steps of all
branches running at the same time, and returns what the functions returned.

To decide what each round does, loop over `session.feedback`:

```python
for attempt, feedback in enumerate(session.feedback(until=check, max_rounds=5)):
    if attempt == 0:
        ...  # triage first
    session.prompt(feedback)
```

To use Codex, add `CODEX_API_KEY` to `.env` and to
[`FLEDGE_STEP_SECRETS`](reference.md#settings), or `CODEX_AUTH_JSON` to use
a ChatGPT plan.

### Structured answers

Pass `returns=` with a dataclass or Pydantic model to get a typed value back
and branch on it:

```python
@dataclass(frozen=True)
class Triage:
    actionable: bool
    reason: str


triage = implementer.prompt(TRIAGE.format(work=run.work), repo, returns=Triage)
if not triage.actionable:
    return
```

## Evidence

Have an agent show its work: a demo of what it built, the steps that reproduce
a bug, the results of a review. Collect it on a session, and the agent gets a
tool to record it with:

```python
@dataclass(frozen=True)
class Reproduction:
    result: Literal["reproduced", "not reproduced"]
    steps: list[str]
    screenshot: Image | None = None


session = investigator.session(repo)
reproduction = session.collect("Reproduction", Reproduction, required=True)
session.prompt(REPRODUCE.format(work=run.work))

if reproduction.latest().result == "reproduced":
    implementer.prompt(FIX + reproduction.markdown(), repo)
```

The fields are yours to choose, and so is what the workflow does with them.
Each version is shown on the run page. For free-form evidence leave the type
out, and the agent records text and images. To let the agent take
screenshots, [give it a browser](#give-an-agent-a-browser).

With `required=True` every `prompt` and every round of `run` ends with a new
version. The agent is reminded if it leaves it out, and the turn fails if it
still does.

Show evidence on a pull request with `post_to`:

```python
demo = session.collect("Demo", required=True)
session.prompt(IMPLEMENT.format(work=run.work))

pr = open_pull_request(session)
demo.post_to(pr)
session.connect(pr)
session.run(until=merged(pr), max_rounds=20)
```

The pull request gets one comment with the latest version, updated after each
turn that records a new one. When commits are pushed after the evidence was
recorded, the run page marks it as outdated.

| Call | What it does |
| --- | --- |
| `session.collect(name, type=Note, required=False)` | Gives the agent a tool to record evidence. `type` is a dataclass or Pydantic model. Use `Image` for a field that is a picture: the agent gives the path of a PNG, JPEG or WebP file. |
| `evidence(name)` | Evidence the workflow records itself, with `.record(value)` or, for evidence about a commit, `.record(value, repo)`. |
| `.latest()` | The latest version, as its type. `None` if nothing is recorded and it is not required. |
| `.markdown()` | The latest version as Markdown, for another agent's prompt. |
| `.post_to(pr)` | Keeps a comment on the pull request up to date with the latest version. |

## Gates

`until(check, max_rounds=n)` evaluates a check and yields its feedback until
it passes. The loop body usually hands the feedback to an agent:

```python
for feedback in until(command(["uv", "run", "pytest"], repo), max_rounds=3):
    implementer.prompt(feedback, repo)
```

`session.run` and `session.feedback` are the same gate for a session, with
what was said on its connected handles added to each round.

If the check still has feedback after `max_rounds` rounds, `until` raises
`RoundsExhausted` and the run fails. Catch it to carry on instead:

```python
try:
    for feedback in until(reviewer.approves(REVIEW, repo), max_rounds=3):
        implementer.prompt(feedback, repo)
except RoundsExhausted:
    pass  # open the pull request and let a person decide
```

### Built-in checks

| Check | Passes when | Feedback |
| --- | --- | --- |
| `agent.approves(prompt, repo)` | The agent approves. | The agent's comments. |
| `command(argv, repo)` | The command exits 0 in the repository. | The end of its output. |
| `checks_green(pr)` | CI on the pull request's head commit is green and the branch has no conflicts with its base. | Failing checks, with the end of the failed step's log for GitHub Actions, and conflicts with the base. |
| `merged(pr)` | The pull request is merged. | Failing checks and conflicts with the base. |
| `closed(pr)` | The pull request is merged or closed. | None. |

`command` is in `fledge.builtin.checks`. `checks_green`, `merged` and `closed`
are in `fledge.builtin.github`. Closing the pull request without merging
cancels a run waiting on `checks_green` or `merged`. Reviews and comments are
not a check's feedback: they reach a session connected to the pull request.

A test gate and an agent review before the pull request is opened:

```python
for feedback in until(command(["uv", "run", "pytest"], repo), max_rounds=3):
    implementer.prompt(feedback, repo)

for feedback in until(reviewer.approves(REVIEW, repo), max_rounds=3):
    implementer.prompt(feedback, repo)
```

## Pull requests

| Call | What it does |
| --- | --- |
| `clone_repo(url)` | Clones the repository and creates the run's branch, `fledge/<run id prefix>`. Returns a `Repo`. |
| `open_pull_request(agent, repo, draft=False)` or `open_pull_request(session, draft=False)` | Has the agent commit, push and open a pull request. Returns a `PullRequest`. With a session, the session is connected to `pr.branch`, so the agent's later commits are pushed after each turn. |
| `push(agent, pr)` | Has the agent merge in anything new on the remote branch, commit and push. |
| `mark_ready(pr)` | Takes a draft pull request out of draft. |
| `checkout_pull_request(work)` | Clones the repository and checks out the head of a pull request found by `GitHubPullRequests`. Returns a `PullRequest`. |
| `each_push(pr, checks="passing")` | Loops over the checked-out commit and then each commit pushed to the pull request, moving the checkout to it. Ends when the pull request is merged. |
| `comment(pr, body, key=None)` | Comments on the pull request. With a `key`, later calls edit that comment instead of posting another. |
| `merge(pr, method="squash")` | Merges the pull request if its head is still the checked-out commit. |

The agent does the git work, so it writes the commit messages and the pull
request description and resolves conflicts with commits other people push to
the branch. Fledge then verifies the result: a clean working tree, the branch
on `origin` at the local `HEAD`, and one open pull request.

### Existing pull requests

`GitHubPullRequests(repo="owner/name")` starts one run for each pull request,
whoever opened it, once it is out of draft with passing checks. Later pushes
to the pull request belong to the same run.
Pass `label="name"` to take only pull requests carrying that label. Start the
workflow with `checkout_pull_request`:

```python
@workflow(trigger=GitHubPullRequests(repo="owner/name"))
def label_size(run: Run) -> None:
    pr = checkout_pull_request(run.work)
    files = changed_files(pr.repo)
    comment(pr, f"{len(files)} files changed.", key="size")
```

`pr.repo.base` is the branch the pull request targets, so a step can diff
`origin/{repo.base}...HEAD` to see the change.

To act again whenever someone pushes, loop over `each_push`. It gives the
commit that is checked out, then waits for each new push to pass its checks
and checks it out. The loop ends when the pull request is merged:

```python
@workflow(trigger=GitHubPullRequests(repo="owner/name"))
def label_size(run: Run) -> None:
    pr = checkout_pull_request(run.work)
    for commit in each_push(pr):
        files = changed_files(pr.repo)
        comment(pr, f"{len(files)} files changed at {commit[:7]}.", key="size")
```

[`examples/jev_automerge.py`](https://github.com/fledge-factory/fledge/blob/main/examples/jev_automerge.py)
rates a pull request's risk after each push in a custom step and merges it
once the risk is low.

With `checks="any"` the run starts as soon as a pull request is out of draft,
whatever its checks say, so it can take the pull request from a failing build
to merged:

```python
@workflow(
    trigger=GitHubPullRequests(repo="owner/name", label="dependencies", checks="any")
)
def upgrades(run: Run) -> None:
    pr = checkout_pull_request(run.work)
    session = implementer.session(pr.repo)
    session.connect(pr.branch)
    session.run(until=checks_green(pr), max_rounds=5)
    merge(pr)
```

[`examples/dependency_updates.py`](https://github.com/fledge-factory/fledge/blob/main/examples/dependency_updates.py)
merges Dependabot's pull requests, has an agent fix the code when an update
breaks CI, and leaves updates that need a significant migration for a person.

### Linear issues

`LinearIssues(team="ENG", label="fledge", repo="owner/name")` starts a run for
each unfinished issue of the Linear team with key `ENG` that carries the
label. Add `status="Ready"` to take only the issues in that status. The run
works in the GitHub repository `repo`, and comments people add to the Linear
issue reach the agent as guidance. Set `LINEAR_CLIENT_ID` and
`LINEAR_CLIENT_SECRET` to the [credentials of your Linear app](reference.md#credentials).

Connect a session to the issue and the agent can comment on it too: to ask
the person who filed it a question, answer what they wrote, or report what it
did. It can also move the issue to another of its team's statuses. Both are
done as your Linear app.

```python
from fledge.builtin import linear
from fledge.builtin.triggers import LinearIssues


@workflow(trigger=LinearIssues(team="ENG", label="fledge", repo="owner/name"))
def linear_tickets(run: Run) -> None:
    repo = clone_repo(run.work.repo_url)
    session = implementer.session(repo)
    session.connect(linear.issue(run.work))
    session.prompt(IMPLEMENT.format(work=run.work))
    ...
```

[`examples/linear_bug_fixes.py`](https://github.com/fledge-factory/fledge/blob/main/examples/linear_bug_fixes.py)
opens a pull request for each issue labelled Bug, answers reviews and failing
checks, and merges it once its required reviews and checks pass.

## Schedules

`Cron(schedule="0 6 * * 1", repo="owner/name")` starts one run each time the
five-field cron expression (minute, hour, day, month, weekday; UTC) comes due,
for standing jobs such as checking for doc drift or dead code. The run works in
the GitHub repository `repo`. A time that passes while fledge is not running is
skipped.

```python
from fledge.builtin.triggers import Cron


@workflow(trigger=Cron(schedule="0 6 * * 1", repo="owner/name"))
def weekly_dead_code(run: Run) -> None:
    repo = clone_repo(run.work.repo_url)
    ...
```

## Stages

`stage(name)` groups the calls made inside it. The run page lists them under
the stage's name, with whether the stage is running, failed or done, so you can
see where a run is stuck:

```python
with stage("implement"):
    session.prompt(IMPLEMENT.format(work=run.work))
with stage("review"):
    session.run(until=checks_green(pr), max_rounds=5)
```

A nested stage replaces the outer one for the calls inside it.

## Sandboxes

A sandbox adds services and environment variables to a container. Give one to
an agent, a step or a check:

```python
from fledge import Sandbox, Service

dev = Sandbox(
    services=[
        Service(
            name="postgres",
            image="postgres:17",
            env={"POSTGRES_PASSWORD": "fledge"},
            ready_port=5432,
        )
    ],
    env={"DATABASE_URL": "postgresql://postgres:fledge@postgres/postgres"},
)

implementer = Agent("implementer", ClaudeCode(), sandbox=dev)

tests = command.within(dev)(["uv", "run", "pytest"], repo)
```

Services start fresh for each call and are reached by `name` as the hostname.
With `ready_port` set, the call waits for the port to accept connections
before it starts. Set `command` to run something other than the image's own
command.

### Give an agent a browser

With a browser an agent can try its change in a running app and take
screenshots for its [evidence](#evidence). Run the browser as a service:

```python
browser = Sandbox(
    services=[
        Service(
            name="browser",
            image="mcr.microsoft.com/playwright:v1.66.0-noble",
            command=[
                "npx",
                "-y",
                "playwright@1.66.0",
                "run-server",
                "--port",
                "3000",
                "--host",
                "0.0.0.0",
            ],
            ready_port=3000,
        )
    ]
)

implementer = Agent("implementer", ClaudeCode(), sandbox=browser)
```

The agent controls it with
[`playwright-cli`](https://github.com/microsoft/playwright-cli). Add that to
your [custom image](extending.md#custom-image), with the settings that connect
it to the service:

```dockerfile
FROM fledge:dev
USER root
RUN npm install -g @playwright/cli@0.1.26
ENV NO_UPDATE_NOTIFIER=1
USER fledge
COPY playwright-cli.json /home/fledge/.playwright/cli.config.json
```

```json
{
  "browser": {
    "isolated": true,
    "remoteEndpoint": {
      "endpoint": "ws://browser:3000/?browser=chromium",
      "exposeNetwork": "<loopback>"
    }
  }
}
```

`exposeNetwork` lets the browser open what the agent serves on `localhost`.
The service and `playwright-cli` must use the same Playwright version: 0.1.26
goes with 1.66.

Then say in the prompt how to start the app and what to show:

```python
DEMO = """
Start the app with `npm run dev` in the background and open it with
`playwright-cli open http://localhost:5173`. Run `playwright-cli --help` for
the other commands. Save screenshots of your change under /tmp and record them
as evidence.
"""
```

## Organising workflow code

The directory is a Python package. Put prompts, agents and helpers in their
own modules and use relative imports:

```python
from .prompts import IMPLEMENT, REVIEW
```

To reuse part of a workflow, put it in a function:

```python
def agent_review(repo: Repo) -> None:
    for feedback in until(reviewer.approves(REVIEW, repo), max_rounds=3):
        implementer.prompt(feedback, repo)
```

## How a workflow runs

Fledge runs a workflow by replay. Each time a run can advance, it calls the
function again from the top. Calls that already finished return their recorded
result immediately, and the run pauses at the first call that has not. Because
of this, a run can wait days for a review without holding a process or a
container, and it resumes after a restart.

Replay puts some requirements on the function body:

- Keep the function deterministic. Do I/O, clock reads and randomness inside
  steps and checks. Branching on their results is fine, because results are
  replayed.
- Use `except Exception`, not a bare `except:`. Fledge pauses a run by raising
  a `BaseException` through the function.
- Define steps, checks and harnesses at module level so that containers can
  import them.
- Annotate step arguments and results with built-in types, dataclasses or
  Pydantic models. They are stored as JSON.
