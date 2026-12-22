# fledge

[![CI](https://github.com/fledge-factory/fledge/actions/workflows/ci.yml/badge.svg)](https://github.com/fledge-factory/fledge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Fledge is a software factory you write in Python. It picks up tickets, runs
coding agents on them in containers, and follows each change until it is
merged. Workflows are regular Python functions.

Fledge comes with [triggers](src/fledge/builtin/triggers) and
[harnesses](src/fledge/builtin/harnesses) for common tools, such as GitHub
issues and Claude Code. If your tickets live somewhere else or you use a
different agent, you can write your own.

[Website](https://fledge.sh) · [Docs](https://fledge-factory.github.io/fledge/) · [Examples](examples/)

## Quickstart

This quickstart uses the built-in GitHub trigger and Claude Code. You need
Docker with Compose, a GitHub token for the repository the agents will work on,
and an Anthropic API key or Claude subscription. It runs the published
`ghcr.io/fledge-factory/fledge:0.1.0` image for x86 and ARM, so there is
nothing to clone or build.

1. Download the Compose file and generate a workflow for your repository:

   ```bash
   mkdir fledge && cd fledge
   curl -fsSLO https://raw.githubusercontent.com/fledge-factory/fledge/v0.1.0/compose.yaml
   mkdir workflows
   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/workflows:/workspace/workflows" \
     ghcr.io/fledge-factory/fledge:0.1.0 fledge init --repo owner/name
   ```

2. Create `.env`:

   ```
   GITHUB_TOKEN=...
   ANTHROPIC_API_KEY=...
   ```

3. Start fledge, then open http://localhost:8000:

   ```bash
   docker compose up
   ```

4. Add the `fledge` label to an issue. Within 30 seconds a run appears in the
   web view, with a live log of what the agent is doing. It ends with a pull
   request for you to review and merge.

[Get started](https://fledge-factory.github.io/fledge/) covers token permissions
and using a Claude subscription in place of an API key.

## The workflow

`fledge init` writes `workflows/tickets.py`, which contains this workflow:

```python
implementer = Agent("implementer", ClaudeCode())


@workflow(trigger=GitHubIssues(repo="owner/name", label="fledge"))
def tickets(run: Run) -> None:
    repo = clone_repo(run.work.repo_url)
    session = implementer.session(repo)
    session.prompt(IMPLEMENT.format(work=run.work))

    # If CI is still failing after 5 fixes, the run fails.
    pr = open_pull_request(session, draft=True)
    session.connect(pr)
    session.run(until=checks_green(pr), max_rounds=5)
    mark_ready(pr)

    # If the pull request is closed without merging, the run is cancelled.
    session.run(until=merged(pr), max_rounds=20)
```

Edit it and fledge picks the change up within a poll interval. From here you can
[add a reviewer agent or a test gate](https://fledge-factory.github.io/fledge/workflows),
give the agent a database to work against, or merge low-risk changes without a
person, as [`examples/jev_automerge.py`](examples/jev_automerge.py) does.

## How it works

```mermaid
flowchart LR
    you([You])
    tickets[Ticket source]
    host[Code host]

    subgraph fledge[fledge serve]
        direction TB
        web[Web view and API]
        engine[Workflow engine]
    end

    containers[Step containers<br/>agents, steps, checks]
    db[(Postgres)]

    you -- watch, steer --> web
    you -- review, merge --> host
    tickets -- work items, comments --> engine
    host -- CI, reviews --> engine
    engine -- start --> containers
    containers -- push, open PR --> host
    engine <--> db
```

- `fledge serve` is one process backed by Postgres, and it runs on your own
  infrastructure.
- A run's containers share a workspace that holds the cloned repository and
  each agent's session.
- Runs advance by replay. Fledge calls the workflow function again from the
  top and returns recorded results for the calls that already finished. A run
  resumes after a restart, and a run waiting on CI or a reviewer holds no
  container.

## Extension points

Each part a workflow uses has a Python interface you can implement. Your
implementations go in the same directory as your workflows.

| Part | Built in | Add your own |
| --- | --- | --- |
| [Triggers](https://fledge-factory.github.io/fledge/extending#triggers) | For example, GitHub or Linear issues with a label | Any system you can poll for work |
| [Harnesses](https://fledge-factory.github.io/fledge/extending#harnesses) | Claude Code, Codex, on an API key or a subscription | Any coding agent CLI that runs headless |
| [Steps](https://fledge-factory.github.io/fledge/extending#steps) | Clone, push, open, comment on and merge a pull request | Any Python function, run in its own container |
| [Checks](https://fledge-factory.github.io/fledge/extending#checks) | CI green, an agent's approval, a command exiting 0, merged | Anything that passes or returns feedback |
| [Sandboxes](https://fledge-factory.github.io/fledge/workflows#sandboxes) | The bundled image | Databases and other services next to the agent, your own toolchain image |

## Documentation

- [What's fledge?](https://fledge-factory.github.io/fledge/what-is-fledge): the pieces and what you can change.
- [Workflows](https://fledge-factory.github.io/fledge/workflows): agents, gates, pull requests and sandboxes.
- [Extending](https://fledge-factory.github.io/fledge/extending): custom steps, checks, harnesses and triggers.
- [Reference](https://fledge-factory.github.io/fledge/reference): settings, credentials, CLI and HTTP API.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and how to
build the image from source and run
fledge from your checkout.

## License

[MIT](LICENSE)
