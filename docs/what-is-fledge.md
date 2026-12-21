---
title: What's fledge?
nav_order: 2
---

# What's fledge?

Fledge runs coding agents on your tickets and follows each change through to
a merged pull request. You define the process as a workflow, which is a Python
function that says which agents do what, which checks must pass, and where a
person steps in.

```python
@workflow(trigger=GitHubIssues(repo="acme/api", label="fledge"))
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

## Follow a change

1. A **trigger** finds work. This walk-through uses the GitHub trigger, which
   watches a repository for issues with a label.
2. Each issue starts a **run** of the workflow.
3. The workflow calls **steps** and prompts **agents**. Each call runs in its
   own container, and all of a run's containers share a workspace holding the
   cloned repository and each agent's session.
4. `until` loops on a **check**, such as an agent's review, a test command,
   CI, or the pull request being merged. While the check has feedback, the
   loop body hands it to an agent.
5. You review the pull request on GitHub. Your comments reach the agent as
   feedback, and it replies on the pull request.
6. When you merge, the run completes.

A run that is waiting on CI or on you uses no container, so many runs can be
open at once.

## The pieces

```mermaid
flowchart LR
    you([You])
    github[GitHub]

    subgraph fledge[fledge serve]
        direction TB
        web[Web view and API]
        engine[Workflow engine]
    end

    containers[Step containers<br/>agents, steps, checks]
    db[(Postgres)]

    you -- watch, cancel --> web
    you -- review, merge --> github
    github -- issues, CI, reviews --> engine
    engine -- start --> containers
    containers -- push, open PR --> github
    engine <--> db
```

`fledge serve` is one process. It polls triggers, advances runs, starts a
container for each step, and serves the web view. Its state is in Postgres.
The bundled `compose.yaml` runs both on your machine with Docker.

## What you can change

| Part | What you can change | Learn more |
| --- | --- | --- |
| Process | The order of work, how many agents, which gates, when a person is involved. | [Workflows](workflows.md) |
| Agents | Claude Code or Codex, the model, the prompts. | [Agents](workflows.md#agents) |
| Environment | Databases and other services next to the agent, environment variables. | [Sandboxes](workflows.md#sandboxes) |
| Steps and checks | Your own Python functions, run in containers or polled. | [Extending](extending.md) |
| Agent CLI | Any coding agent that runs headless. | [Harnesses](extending.md#harnesses) |
| Ticket source | Any system you can poll for work. | [Triggers](extending.md#triggers) |
| Toolchains | The image every container runs. | [Custom image](extending.md#custom-image) |

## Terms

| Term | Meaning |
| --- | --- |
| Workflow | A Python function decorated with `@workflow`, with the trigger that feeds it. |
| Trigger | Finds work items in an outside system. |
| Work item | One ticket: an id, title, body, link and repository URL. |
| Run | One execution of a workflow for one work item. |
| Step | A function that runs in its own container. |
| Agent | A named coding agent with a session that lasts the run. |
| Harness | The adapter for one agent CLI, such as `ClaudeCode` or `Codex`. |
| Check | Something `until` evaluates: it passes or returns feedback. |
| Wait | A check that is polled instead of run in a container, such as `merged`. |
| Sandbox | The services and environment variables a container gets. |
| Guidance | A message from a person to a running agent. |
