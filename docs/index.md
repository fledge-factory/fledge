---
title: Get started
nav_order: 1
---

# Get started

Fledge is an open source software factory that turns a repository's issues
into pull requests. Coding agents implement each issue in containers, then fix
CI failures and respond to review comments until the pull request is merged.
The process is a Python function you can read and change.

This page takes one GitHub issue to a pull request on your machine.

## Before you start

You need:

- Docker with Compose.
- A GitHub repository for the agents to work on.
- A GitHub token for that repository. For a fine-grained token, grant
  Contents and Pull requests read/write, and Issues, Checks, Commit statuses
  and Actions read.
- An Anthropic API key, or a Claude Pro or Max subscription.

## Create a workflow

Download the Compose file for the release and generate a workflow for your
repository. The `ghcr.io/fledge-factory/fledge:0.1.0` image is published for
x86 and ARM, so it runs natively on Apple Silicon.

```bash
mkdir fledge && cd fledge
curl -fsSLO https://raw.githubusercontent.com/fledge-factory/fledge/v0.1.0/compose.yaml
mkdir workflows
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/workflows:/workspace/workflows" \
  ghcr.io/fledge-factory/fledge:0.1.0 fledge init --repo owner/name
```

This writes `workflows/tickets.py`. It implements each issue labelled
`fledge`, opens a draft pull request, and handles CI failures and review
comments until the pull request is merged.

## Add credentials

Create `.env` next to `compose.yaml`:

```
GITHUB_TOKEN=...
ANTHROPIC_API_KEY=...
```

To use a Claude subscription, set `CLAUDE_CODE_OAUTH_TOKEN` to the output of
`claude setup-token` in place of `ANTHROPIC_API_KEY`.

## Start fledge

```bash
docker compose up
```

Compose starts the control plane and runs every step container from the same
image. To use another image or version, set `FLEDGE_IMAGE` before running it.

Open <http://localhost:8000>. If your Docker socket is not at
`/var/run/docker.sock`, set `DOCKER_SOCKET` to its path first.

## Run your first issue

Create an issue in your repository and add the `fledge` label. Pick a small
change for the first run:

```
Title: Add contribution guidance to the README

Add a Contributing section explaining how to propose a change and open a
pull request. Keep the change limited to documentation.
```

Within 30 seconds a run appears in the web view. Open it to follow along:

1. `clone_repo` clones the repository onto a new branch.
2. `implementer` works on the issue. The agent's activity streams into the
   event log.
3. The agent pushes and opens a draft pull request.
4. `checks_green` waits for CI. If a check fails or the branch conflicts with
   its base, the agent gets the failure and pushes a fix.
5. `mark_ready` takes the pull request out of draft.
6. `merged` waits for you.

Review the pull request on GitHub as you would any other. Comments and
requested changes go back to the agent, which pushes fixes. When you merge the
pull request, the run completes.

## Next steps

- [What's fledge?](what-is-fledge.md) explains the pieces and what you can
  change.
- [Workflows](workflows.md) shows how to add a reviewer agent, a test gate or
  a database for the agent to use.
- [Runs](runs.md) covers starting, steering and cancelling.
