---
title: Extending
nav_order: 5
---

# Extending

Extensions are Python code in the `workflows/` directory, next to the
workflows that use them. Define them at module level and import them like any
other code.

| Extension | Use it to |
| --- | --- |
| [Step](#steps) | Run your own code in a container. |
| [Check](#checks) | Gate on something you compute in a container. |
| [Wait](#waits) | Gate on something outside that takes time. |
| [Harness](#harnesses) | Use another coding agent CLI. |
| [Trigger](#triggers) | Pull work from another system. |
| [Custom image](#custom-image) | Add toolchains and libraries. |

## Steps

A step is a function that runs in its own container with access to the run's
workspace.

```python
from fledge import Repo, StepContext, step
from fledge.git import git


@step
def changed_files(ctx: StepContext, repo: Repo) -> list[str]:
    files = git(repo.path, "diff", "--name-only", f"origin/{repo.base}...HEAD")
    ctx.log(f"{len(files.splitlines())} files changed")
    return files.splitlines()
```

A workflow calls it without the context: `changed_files(repo)`.

Annotate every parameter and the return type. Arguments and results travel as
JSON, so use built-in types, dataclasses or Pydantic models. Use
`@step(sandbox=dev)` to run it with a [sandbox](workflows.md#sandboxes).

`StepContext` gives you:

| Member | Purpose |
| --- | --- |
| `run_id`, `work` | The run's id and work item. |
| `workspace` | The directory shared by the run's containers. |
| `log(message)` | Write a line to the run's event log. |
| `record_usage(agent, usage)` | Add tokens and cost to the run's metrics, for a step that calls a model itself. `usage` is a `fledge.harnesses.Usage`. |
| `record_merge(at)` | Record when the run's pull request merged, which gives the run its time to merge. |

Steps receive the environment variables named in
[`FLEDGE_STEP_SECRETS`](reference.md#settings). Add a name there to pass a
step another credential.

## Checks

A check is a step that returns `Passed()` or `Feedback([...])`, for use with
`until`:

```python
from fledge import Feedback, FeedbackItem, Passed, Repo, StepContext, check
from fledge.git import git

LIMIT = 400


@check
def small_diff(ctx: StepContext, repo: Repo) -> Passed | Feedback:
    stat = git(repo.path, "diff", "--shortstat", f"origin/{repo.base}...HEAD")
    changed = sum(int(part.split()[0]) for part in stat.split(",")[1:])
    if changed <= LIMIT:
        return Passed()
    body = f"The change touches {changed} lines; keep it under {LIMIT}."
    return Feedback([FeedbackItem("small_diff", body)])
```

```python
for feedback in until(small_diff(repo), max_rounds=2):
    implementer.prompt(feedback, repo)
```

Use `@check(sandbox=dev)` or `small_diff.within(dev)` to run it with a
sandbox. When the check is only a command's exit status, use the built-in
`command(argv, repo)`.

## Waits

A wait is a check that fledge polls instead of running in a container. Use
one for anything that finishes outside fledge, such as a deploy or an
approval.

```python
from datetime import UTC, datetime, timedelta

import httpx

from fledge import Feedback, FeedbackItem, Passed, Pending, Verdict, WaitContext, wait

DEADLINE = timedelta(minutes=10)


@wait(poll_interval=timedelta(seconds=15))
def preview_live(ctx: WaitContext, url: str) -> Verdict:
    status = httpx.get(url).status_code
    if status == httpx.codes.OK:
        return Passed()
    if datetime.now(UTC) < ctx.started_at + DEADLINE:
        return Pending()
    return Feedback([FeedbackItem("preview", f"{url} still returns {status}")])
```

Return `Pending()` to be polled again, `Passed()` or `Feedback(...)` to
settle, or `Stopped()` to cancel the run. A wait that raises is polled again,
so you don't need to handle transient network errors.

A wait should only check things. Anything that changes something, such as a
merge, belongs in a step after it: a person's comment that is already waiting
is delivered before the wait passes, but a wait that acts when polled has
acted by then.

`WaitContext` has `run`, `started_at` (when this wait began) and `since` (when
the surrounding `until` loop last yielded feedback). Use `since` to pick out
what is new, as `merged` does for comments. Call `ctx.record_merge(at)` when
the wait sees the run's pull request merged, to give the run its time to merge.

## Harnesses

A harness runs one turn of a coding agent CLI. Write one to use an agent
other than Claude Code or Codex.

```python
from collections.abc import Callable
from dataclasses import dataclass

from fledge.harnesses import Turn, TurnResult, run_cli


@dataclass(frozen=True)
class MyAgent:
    model: str | None = None

    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        argv = ["my-agent", "--session-file", str(turn.state_dir / "session.json")]
        if self.model is not None:
            argv += ["--model", self.model]
        lines: list[str] = []

        def on_line(line: str) -> None:
            lines.append(line.rstrip())
            on_event(line.rstrip())

        returncode, stderr = run_cli(argv, turn, {}, on_line)
        if returncode != 0:
            raise RuntimeError(f"my-agent exited with status {returncode}: {stderr}")
        return TurnResult(session_id="session", final_message=lines[-1])
```

`my-agent` stands in for your CLI. Then use it like the built-in ones:
`Agent("implementer", MyAgent())`.

A harness is a dataclass or Pydantic model, with its options as fields. The
`Turn` it receives has:

| Field | Meaning |
| --- | --- |
| `prompt` | What to send the agent. |
| `workdir` | The repository to run in. |
| `state_dir` | A directory that lasts the whole run. Keep the CLI's session state here so the next turn can resume it. |
| `session_id` | `None` on the agent's first turn, then the id your last `TurnResult` returned. |
| `output_schema` | A JSON Schema when the workflow asked for a structured answer. Return the answer as `TurnResult.structured`. |

Call `on_event` with progress lines to show them in the run's event log.
`run_cli` runs a CLI in the workdir with the prompt on stdin and gives you its
output line by line.

To have the agent's spend show in the run's metrics, return what the turn
used as `TurnResult.usage`, a `fledge.harnesses.Usage`:

| Field | Meaning |
| --- | --- |
| `model` | The model the turn ran on, or `None`. |
| `input_tokens` | Every input token, cached ones included. |
| `cached_input_tokens` | The input tokens read from cache. |
| `output_tokens` | The tokens the agent wrote. |
| `cost_usd` | The turn's cost in dollars, or `None` when the CLI reports tokens only. |

Report the turn's own usage. If the CLI reports a session's running total,
keep the last total in `state_dir` and return the difference.

Run the CLI in its non-interactive mode with permission prompts off. Install
it in a [custom image](#custom-image) and add its API key's variable name to
`FLEDGE_STEP_SECRETS`.

## Triggers

A trigger connects a ticket source. Write a spec to declare in workflow code
and the trigger class that the spec starts:

```python
import os
from dataclasses import dataclass
from datetime import datetime

from fledge import WorkItem
from fledge.triggers import Comment, Source


class TrackerTrigger:
    def __init__(self, project: str, token: str) -> None: ...

    def check(self) -> None: ...

    def poll(self) -> list[WorkItem]: ...

    def poll_guidance(
        self, item_external_id: str, since: datetime
    ) -> list[Comment]: ...


@dataclass(frozen=True)
class Tracker:
    project: str

    @property
    def source(self) -> Source:
        return Source(kind="acme.tracker", label="Tracker ticket")

    def start(self) -> TrackerTrigger:
        return TrackerTrigger(self.project, os.environ["TRACKER_TOKEN"])
```

```python
@workflow(trigger=Tracker(project="API"))
def tracker_tickets(run: Run) -> None: ...
```

| Method | What it does |
| --- | --- |
| `source` | Names what the trigger's items are. The runs list shows `label` next to each run; `kind` is a stable id. |
| `start()` | Builds the trigger when fledge starts. Read credentials here. |
| `check()` | Verifies credentials and access at startup. Raise `TriggerCheckError` with the reason if something is wrong. |
| `poll()` | Returns every item that currently qualifies. Fledge starts one run per `external_id`, so return the full list each time. |
| `poll_guidance(id, since)` | Returns comments people made on the item after `since`. They are delivered to the agent as guidance. |

Set `WorkItem.repo_url` to the repository the workflow should clone. Set
`ref` to the short handle people use for the item, such as `API-142`, and
`url` to its page. Both are shown on the run and are optional.

## Custom image

Every container runs the same image. It includes Python 3.13, `git`, `gh`,
Node.js, and the Claude Code and Codex CLIs. Build on it to add the
toolchains your repositories need, another agent CLI, or libraries your steps
import:

```dockerfile
FROM fledge:dev
USER root
RUN apt-get update && apt-get install -y --no-install-recommends golang \
    && rm -rf /var/lib/apt/lists/*
USER fledge
```

Use your image for the `fledge` service in `compose.yaml` and set
`FLEDGE_IMAGE` to the same tag.
