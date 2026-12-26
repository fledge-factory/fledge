---
title: Runs
nav_order: 4
---

# Runs

A run is one execution of a workflow for one ticket. The web view at
<http://localhost:8000> opens on a list of your workflows, each with its runs
in progress and the step each run is on. A workflow's page lists its runs in
progress and its finished runs. **All runs** searches every run by title or
ticket number and filters by workflow and status.

## Start a run

Label an issue and the trigger picks it up on its next poll, every 30 seconds
by default. Each issue gets one run per workflow.

## Follow a run

The run page shows:

- The [evidence](workflows.md#evidence) recorded so far, with the call and
  commit each piece is from, and its earlier versions.
- Every agent in the run, with the status of its latest call. An agent that
  reviews shows whether it approved or asked for changes.
- The chosen agent's calls as a conversation: the prompt it was given, what it
  did, and its final message and review.
- Every call the workflow has made, in order, with its status and result.
- Guidance from issue comments and whether it has been delivered.
- A live log of the run's other events.

| Status | Meaning |
| --- | --- |
| `pending` | Created and about to start. |
| `running` | Working, or waiting on CI or a person. |
| `succeeded` | The workflow finished. |
| `failed` | The workflow raised an error, shown on the run page. |
| `cancelled` | You cancelled it, or closed the pull request without merging. |

## Steer an agent

Comment on the issue when you want to redirect an agent. The comment reaches
the agent as guidance. Comments that are waiting for the agent, and the ones
already delivered, are listed under **Inbox** on the run page.

The agent receives guidance when its current turn ends, and continues in the
same session. If the run is waiting on CI or review, the guidance is handed to
the workflow as feedback on its next poll.

Once the pull request is open, review it on GitHub. Reviews, review comments
and conversation comments all reach the agent whose session is connected to
the pull request, including when `GITHUB_TOKEN` is your own.

## Cancel a run

Use the cancel button on the run page. Fledge stops the running container and
removes the run's workspace. The branch and pull request stay as they are.

## Run more at once

`FLEDGE_MAX_CONCURRENT_STEPS` sets how many containers run at the same time
across all runs. The default is 1. Raise it when you want several agents
working in parallel. Runs waiting on CI or review do not count towards it.
