import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import test_orchestrator as t
from pydantic import JsonValue
from test_github_pulls import FakeContext, repo_json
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


def pull_request_json(mergeable_state: str, head: str = "abc") -> dict[str, object]:
    return {
        "number": 1,
        "html_url": PULL_URL,
        "node_id": "n",
        "state": "open",
        "draft": False,
        "merged_at": None,
        "mergeable": True,
        "mergeable_state": mergeable_state,
        "head": {"sha": head, "ref": "f/abc"},
        "base": {"ref": "main"},
    }


FAILED_OPTIONAL_CHECK = {
    "id": 1,
    "name": "codecov/patch",
    "status": "completed",
    "conclusion": "failure",
    "details_url": None,
    "output": {"title": None, "summary": None},
    "app": None,
}


PASSED_CHECK = FAILED_OPTIONAL_CHECK | {"name": "test", "conclusion": "success"}


@pytest.mark.parametrize(
    ("mergeable_state", "status"),
    [("clean", "succeeded"), ("unstable", "succeeded"), ("blocked", "running")],
)
async def test_the_wait_passes_when_github_would_allow_the_merge(
    mergeable_state: str,
    status: str,
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/pulls/1"):
            return httpx.Response(200, json=pull_request_json(mergeable_state))
        if path.endswith("check-runs"):
            failed = [FAILED_OPTIONAL_CHECK] if mergeable_state == "unstable" else []
            return httpx.Response(200, json={"check_runs": failed})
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

    assert (await t.get_run(store, run)).status == status


def test_the_merge_step_merges_the_head_a_person_pushed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent: list[dict[str, str]] = []

    def github(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT":
            sent.append(json.loads(request.content))
            return httpx.Response(200, json={"merged": True})
        return httpx.Response(200, json=pull_request_json("clean", head="b" * 40))

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    repo = Repo(f"https://github.com/{example.REPO}", tmp_path, "f/abc", "main")
    ctx = FakeContext(tmp_path)

    example.merge_unless_merged.execute(
        ctx, {"pr": {"repo": repo_json(repo), "number": 1, "url": PULL_URL}}
    )

    assert sent == [{"merge_method": "squash", "sha": "b" * 40}]
    assert ctx.pull_requests == [(PULL_URL, "merged")]


REPO_JSON: dict[str, JsonValue] = {
    "url": f"https://github.com/{example.REPO}",
    "path": "/w/repo",
    "branch": "f/abc",
    "base": "main",
}
PR_JSON: dict[str, JsonValue] = {"repo": REPO_JSON, "number": 1, "url": PULL_URL}
AGENT_TURN: dict[str, JsonValue] = {
    "message": "done",
    "structured": None,
    "evidence": {},
}


STEP_RESULTS: dict[str, JsonValue] = {
    "clone_repo": REPO_JSON,
    "verify_opened": PR_JSON,
    "mark_ready": None,
    "push_commits": "unchanged",
}


async def answer_running_step(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    run: t.RunRow,
    workspace: Path | None = None,
) -> None:
    """Report the run's running step as the container would.

    A merge step is refused outright, unless it is given a workspace to run in."""
    calls = await t.journal(store, run)
    if not calls or calls[-1].kind != "step" or calls[-1].status != "running":
        return
    call = calls[-1]
    if call.name == "merge_unless_merged" and workspace is not None:
        try:
            example.merge_unless_merged.execute(FakeContext(workspace), call.args)
        except RuntimeError as err:
            await store.finish_call(call.id, "failed", error=str(err))
        else:
            await t.report(store, runner, call)
    elif call.name == "merge_unless_merged":
        await store.finish_call(call.id, "failed", error="refused")
    else:
        await t.report(store, runner, call, STEP_RESULTS.get(call.name, AGENT_TURN))


async def test_a_merge_github_keeps_refusing_leaves_the_run_waiting_for_a_person(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    merged_at: list[str] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/pulls/1/merge"):
            return httpx.Response(405, json={"message": "Squash merges are off."})
        if path.endswith("/pulls/1"):
            state = pull_request_json("clean")
            if merged_at:
                state |= {"state": "closed", "merged_at": merged_at[0]}
            return httpx.Response(200, json=state)
        if path.endswith("check-runs"):
            return httpx.Response(200, json={"check_runs": [PASSED_CHECK]})
        if path.endswith("status"):
            return httpx.Response(200, json={"statuses": []})
        return httpx.Response(200, json=[])

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    t.WORKFLOWS[example.linear_bug_fixes.name] = example.linear_bug_fixes
    orch = t.orchestrator(store, runner, poll_interval_seconds=0)
    run = await t.make_run(store, example.linear_bug_fixes)
    for tick in range(30):
        if tick == 25:
            merged_at.append("2026-12-24T00:00:00Z")
        await orch.tick()
        await answer_running_step(store, runner, run, tmp_path)

    names = [(call.name, call.status) for call in await t.journal(store, run)]
    assert (await t.get_run(store, run)).status == "succeeded"
    assert names.count(("merge_unless_merged", "failed")) == 1


async def test_the_workflow_waits_and_answers_a_comment_before_it_merges(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[str] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requests.append(f"{request.method} {path}")
        if path.endswith("/pulls/1"):
            return httpx.Response(200, json=pull_request_json("clean"))
        if path.endswith("check-runs"):
            return httpx.Response(200, json={"check_runs": [PASSED_CHECK]})
        if path.endswith("status"):
            return httpx.Response(200, json={"statuses": []})
        return httpx.Response(200, json=[])

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    t.WORKFLOWS[example.linear_bug_fixes.name] = example.linear_bug_fixes
    orch = t.orchestrator(store, runner, poll_interval_seconds=0)
    run = await t.make_run(store, example.linear_bug_fixes)
    said = False

    for _ in range(30):
        await orch.tick()
        calls = await t.journal(store, run)
        if calls and calls[-1].name == "mark_ready" and not said:
            said = True
            comment = Event("linear.issue:1", "c1", "ann", "do not merge yet")
            await store.add_to_inbox(run.id, comment)
        await answer_running_step(store, runner, run)

    names = [call.name for call in await t.journal(store, run)]
    after_ready = names[names.index("mark_ready") + 1 :]
    assert after_ready.index("fixer") < after_ready.index("merge_unless_merged")
    inbox = await store.list_inbox(run.id)
    assert inbox
    assert all(item.delivered_at is not None for item in inbox)


@pytest.mark.parametrize("optional_failed", [False, True])
async def test_a_merge_github_refuses_once_is_tried_again(
    optional_failed: bool,
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    merge_requests: list[int] = []
    merged_at: list[str] = []
    ready: list[bool] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/pulls/1/merge"):
            merge_requests.append(1)
            if len(merge_requests) == 1:
                return httpx.Response(
                    405, json={"message": "Base branch was modified."}
                )
            merged_at.append("2026-12-24T00:00:00Z")
            return httpx.Response(200, json={})
        if path.endswith("/pulls/1"):
            state = pull_request_json("unstable" if optional_failed else "clean")
            if merged_at:
                state |= {"state": "closed", "merged_at": merged_at[0]}
            return httpx.Response(200, json=state)
        if path.endswith("check-runs"):
            failed = [FAILED_OPTIONAL_CHECK] if optional_failed and ready else []
            return httpx.Response(200, json={"check_runs": [PASSED_CHECK, *failed]})
        if path.endswith("status"):
            return httpx.Response(200, json={"statuses": []})
        return httpx.Response(200, json=[])

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setattr(example, "RETRY_DELAY", timedelta(0))
    t.WORKFLOWS[example.linear_bug_fixes.name] = example.linear_bug_fixes
    orch = t.orchestrator(store, runner, poll_interval_seconds=0)
    run = await t.make_run(store, example.linear_bug_fixes)

    for _ in range(40):
        await orch.tick()
        if any(call.name == "mark_ready" for call in await t.journal(store, run)):
            ready.append(True)
        await answer_running_step(store, runner, run, tmp_path)

    assert len(merge_requests) == 2
    assert (await t.get_run(store, run)).status == "succeeded"
    names = [call.name for call in await t.journal(store, run)]
    assert names.count("fixer") == 2


async def test_a_merge_github_never_allows_stops_after_a_few_attempts(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    merged_at: list[str] = []

    def github(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/pulls/1/merge"):
            return httpx.Response(405, json={"message": "Squash merges are off."})
        if path.endswith("/pulls/1"):
            state = pull_request_json("clean")
            if merged_at:
                state |= {"state": "closed", "merged_at": merged_at[0]}
            return httpx.Response(200, json=state)
        if path.endswith("check-runs"):
            return httpx.Response(200, json={"check_runs": [PASSED_CHECK]})
        if path.endswith("status"):
            return httpx.Response(200, json={"statuses": []})
        return httpx.Response(200, json=[])

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    monkeypatch.setattr(example, "RETRY_DELAY", timedelta(0))
    t.WORKFLOWS[example.linear_bug_fixes.name] = example.linear_bug_fixes
    orch = t.orchestrator(store, runner, poll_interval_seconds=0)
    run = await t.make_run(store, example.linear_bug_fixes)

    for tick in range(60):
        if tick == 50:
            merged_at.append("2026-12-24T00:00:00Z")
        await orch.tick()
        await answer_running_step(store, runner, run, tmp_path)

    names = [call.name for call in await t.journal(store, run)]
    assert names.count("merge_unless_merged") == example.MERGE_ATTEMPTS
    assert names[-1] == "merged"
    assert (await t.get_run(store, run)).status == "succeeded"


def test_the_merge_step_records_a_merge_a_person_made_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requests: list[str] = []

    def github(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        state = pull_request_json("clean", head="b" * 40)
        return httpx.Response(
            200, json=state | {"state": "closed", "merged_at": "2026-12-24T00:00:00Z"}
        )

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    repo = Repo(f"https://github.com/{example.REPO}", tmp_path, "f/abc", "main")
    ctx = FakeContext(tmp_path)

    example.merge_unless_merged.execute(
        ctx, {"pr": {"repo": repo_json(repo), "number": 1, "url": PULL_URL}}
    )

    assert requests == ["GET"]
    assert ctx.merges == [datetime(2026, 12, 24, tzinfo=UTC)]
    assert ctx.pull_requests == [(PULL_URL, "merged")]


@workflow(trigger=t._NoTrigger())
def pausing(run: core.Run) -> None:
    repo = Repo(f"https://github.com/{example.REPO}", Path("/w/repo"), "f/abc", "main")
    session = Agent("fixer", t._Harness()).session(repo)
    pr = pulls.PullRequest(repo, 1, PULL_URL)
    session.run(until=example.retry_delay(pr), max_rounds=20)


async def test_a_pull_request_closed_during_the_pause_is_recorded_as_closed(
    store: t.Store,  # noqa: F811
    runner: t.FakeRunner,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def github(request: httpx.Request) -> httpx.Response:
        state = pull_request_json("clean") | {"state": "closed"}
        return httpx.Response(200, json=state)

    real = api.client
    monkeypatch.setattr(
        api, "client", lambda token: real(token, httpx.MockTransport(github))
    )
    monkeypatch.setenv("GITHUB_TOKEN", "x")
    t.WORKFLOWS["pausing"] = pausing
    orch = t.orchestrator(store, runner, poll_interval_seconds=0)
    run = await t.make_run(store, pausing)

    await orch.tick()
    await orch.tick()

    assert (await t.get_run(store, run)).status == "cancelled"
    [pull] = await store.list_pull_requests(run.id)
    assert pull.state == "closed"
