---
title: Reference
nav_order: 6
---

# Reference

## Settings

Fledge is configured with environment variables. With the bundled
`compose.yaml`, put them in `.env`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLEDGE_MAX_CONCURRENT_STEPS` | `1` | Containers running at once, across all runs. |
| `FLEDGE_POLL_INTERVAL_SECONDS` | `30` | How often triggers and waits are polled. |
| `FLEDGE_STEP_TIMEOUT_MINUTES` | `60` | How long one step or agent prompt may run. |
| `FLEDGE_STEP_MEMORY_LIMIT` | None | Memory cap for each step container, such as `2g`. A step that goes over the cap is killed by Docker and the step fails. |
| `FLEDGE_STEP_SECRETS` | `GITHUB_TOKEN,ANTHROPIC_API_KEY,CLAUDE_CODE_OAUTH_TOKEN` | Variables passed to step containers, comma-separated. |
| `FLEDGE_PUBLIC_URL` | None | Where you open Fledge in a browser, such as `https://fledge.example.com`. Evidence posted to a pull request then links to its run. |
| `FLEDGE_WORKFLOWS_DIR` | `workflows` | Directory of workflow files. |
| `FLEDGE_IMAGE` | `fledge:dev` | Image for step containers. |
| `FLEDGE_API_URL` | `http://fledge:8000` | Where step containers reach `fledge serve`. |
| `FLEDGE_DOCKER_NETWORK` | `fledge` | Docker network step containers join. |
| `DATABASE_URL` | Set by `compose.yaml` | Postgres connection URL. |
| `DOCKER_SOCKET` | `/var/run/docker.sock` | Host path of the Docker socket, read by `compose.yaml`. |

## Credentials

| Variable | Used for |
| --- | --- |
| `GITHUB_TOKEN` | Reading issues, cloning, pushing, pull requests and CI status. |
| `LINEAR_CLIENT_ID`, `LINEAR_CLIENT_SECRET` | Reading Linear issues and commenting on them as your Linear app. Create an OAuth application in Linear's API settings and turn on client credentials tokens. |
| `ANTHROPIC_API_KEY` | Claude Code, with an API key. |
| `CLAUDE_CODE_OAUTH_TOKEN` | Claude Code, with a Pro or Max subscription. Get one from `claude setup-token`. |
| `CODEX_API_KEY` | Codex, with an API key. Add it to `FLEDGE_STEP_SECRETS` as well. |
| `CODEX_AUTH_JSON` | Codex, with a ChatGPT plan. The contents of `~/.codex/auth.json` after `codex login`. Add it to `FLEDGE_STEP_SECRETS` as well. |

## CLI

| Command | Purpose |
| --- | --- |
| `fledge init --repo owner/name` | Write a starter workflow. Options: `--label` (default `fledge`), `--name` (default `tickets`), `--dir` (default `workflows`). |
| `fledge serve` | Run fledge. Options: `--host`, `--port` (default 8000). |
| `fledge migrate` | Apply database migrations. `serve` does this at startup. |

## HTTP API

The web view uses a JSON API under `/api`. An interactive
schema is served at `/docs`.

| Method and path | Purpose |
| --- | --- |
| `GET /api/runs` | List runs, newest first. |
| `GET /api/runs/{id}` | One run with its calls, evidence and inbox. |
| `GET /api/runs/{id}/events?after={event_id}` | Events after a cursor. |
| `POST /api/runs/{id}/cancel` | Cancel a run. |
