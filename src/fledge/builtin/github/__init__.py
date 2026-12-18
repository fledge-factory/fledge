"""GitHub pull requests, and the API client the GitHub trigger shares."""

from fledge.builtin.github.pulls import (
    PullRequest,
    checkout_pull_request,
    checks_green,
    closed,
    comment,
    each_push,
    mark_ready,
    merge,
    merged,
    open_pull_request,
    push,
)

__all__ = [
    "PullRequest",
    "checkout_pull_request",
    "checks_green",
    "closed",
    "comment",
    "each_push",
    "mark_ready",
    "merge",
    "merged",
    "open_pull_request",
    "push",
]
