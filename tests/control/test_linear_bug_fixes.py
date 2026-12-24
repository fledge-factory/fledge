import importlib.util
import sys
from pathlib import Path

import httpx
import pytest
import test_orchestrator as t
from test_orchestrator import runner, store  # noqa: F401 - pytest fixtures

from fledge import core
from fledge.agents import Agent
from fledge.builtin.github import api, pulls
from fledge.builtin.linear.issues import LinearIssue
from fledge.core import Repo
from fledge.engine import workflow
from fledge.handles import Event

_SPEC = importlib.util.spec_from_file_location(
    "linear_bug_fixes_example",
    Path(__file__).parents[2] / "examples" / "linear_bug_fixes.py",
)
assert _SPEC is not None
assert _SPEC.loader is not None
example = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = example
_SPEC.loader.exec_module(example)

pytestmark = pytest.mark.anyio
ISSUE = LinearIssue("iss", "ENG-1", None)
PULL_URL = f"https://github.com/{example.REPO}/pull/1"


@workflow(trigger=t._NoTrigger())
def waiting_to_merge(run: core.Run) -> None:
    repo = Repo(f"https://github.com/{example.REPO}", Path("/w/repo"), "f/abc", "main")
    session = Agent("fixer", t._Harness()).session(repo)
    pr = pulls.PullRequest(repo, 1, PULL_URL)
    session.connect(ISSUE, pr.branch, pr)
    session.run(until=example.mergeable(pr), max_rounds=20)


async def test_a_comment_already_waiting_is_delivered_before_a_merge_could_be_sent(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[str] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requests.append(f"{request.method} {path}")
        if path.endswith("/pulls/1"):
            return httpx.Response(
                200,
                json={
                    "number": 1,
                    "html_url": PULL_URL,
                    "node_id": "n",
                    "state": "open",
                    "draft": False,
                    "merged_at": None,
                    "mergeable": True,
                    "mergeable_state": "clean",
                    "head": {"sha": "abc", "ref": "f/abc"},
                    "base": {"ref": "main"},
                },
            )
        if path.endswith("check-runs"):
            return httpx.Response(200, json={"check_runs": []})
        if path.endswith("status"):
            return httpx.Response(200, json={"statuses": []})
        return httpx.Response(200, json=[])

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    t.WORKFLOWS["waiting_to_merge"] = waiting_to_merge
    orch = t.orchestrator(store, runner)
    run = await t.make_run(store, waiting_to_merge)
    await store.add_to_inbox(
        run.id, Event(ISSUE.key, "c1", "ann", "Do not merge yet, the fix is wrong")
    )

    await orch.tick()
    await orch.tick()

    waited = (await t.journal(store, run))[0]
    assert waited.kind == "wait"
    assert "Do not merge yet" in str(waited.result)
    assert not any(request.startswith("PUT") for request in requests)


async def test_a_wait_passes_when_github_would_allow_the_merge(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/pulls/1"):
            return httpx.Response(
                200,
                json={
                    "number": 1,
                    "html_url": PULL_URL,
                    "node_id": "n",
                    "state": "open",
                    "draft": False,
                    "merged_at": None,
                    "mergeable": True,
                    "mergeable_state": "clean",
                    "head": {"sha": "abc", "ref": "f/abc"},
                    "base": {"ref": "main"},
                },
            )
        if path.endswith("check-runs"):
            return httpx.Response(200, json={"check_runs": []})
        if path.endswith("status"):
            return httpx.Response(200, json={"statuses": []})
        return httpx.Response(200, json=[])

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    t.WORKFLOWS["waiting_to_merge"] = waiting_to_merge
    orch = t.orchestrator(store, runner)
    run = await t.make_run(store, waiting_to_merge)

    await orch.tick()
    await orch.tick()

    assert (await t.get_run(store, run)).status == "succeeded"
