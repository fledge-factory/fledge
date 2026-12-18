"""The internal API route that runs a tool for a step container."""

import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from fledge import engine
from fledge.agents import Agent, run_turn
from fledge.builtin.github import api
from fledge.builtin.github.pulls import PullRequest
from fledge.control.store import CallRow, Store, WorkflowRef, hash_token
from fledge.control.web.app import create_app
from fledge.core import Repo, WorkItem
from fledge.harnesses import Turn, TurnResult
from fledge.tools import Tool
from fledge.triggers import Source
from fledge.workflows import snapshot_hash

pytestmark = pytest.mark.anyio

CREDENTIAL = "step-run-credential"
GITHUB_CREDENTIAL = "github-credential"
PULL = PullRequest(
    Repo("https://github.com/acme/api", Path("/w/repos/api"), "fledge/abc", "main"),
    5,
    "https://github.com/acme/api/pull/5",
)


@dataclass(frozen=True)
class UnusedHarness:
    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        raise NotImplementedError


SESSION = Agent("fixer", UnusedHarness()).session(PULL.repo)
SNAPSHOT_FILES = {
    "flow.py": """\
from fledge import Run, workflow
from fledge.tools import ToolResult


class NoTrigger:
    def start(self):
        raise AssertionError("the tests start no trigger")


@workflow(trigger=NoTrigger())
def tickets(run: Run) -> None:
    del run


def ask(question: str) -> ToolResult:
    return ToolResult(f"asked {question!r}", awaiting=True)


def explode(why: str) -> ToolResult:
    raise ValueError(why)
"""
}
SNAPSHOT = snapshot_hash(SNAPSHOT_FILES)


def snapshot_tool(name: str) -> Tool:
    """A tool whose function is defined in the run's workflow files."""
    function = f"fledge_workflows_{SNAPSHOT[:16]}.flow:{name}"
    return Tool(
        name, f"The {name} tool.", {"type": "object"}, "linear.issue:7", function, {}
    )


@pytest.fixture
async def store(database_url: str) -> AsyncIterator[Store]:
    async with Store(database_url) as store:
        await store.save_snapshot(SNAPSHOT, SNAPSHOT_FILES)
        yield store


@pytest.fixture
async def client(store: Store) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app(store, {}, {}))
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {CREDENTIAL}"},
    ) as client:
        yield client


@pytest.fixture
def github(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, JsonValue]]:
    """Replaces the network under the GitHub client; returns the requests made
    as (token, path, body)."""
    requests: list[tuple[str, str, JsonValue]] = []
    real_client = api.client

    def client(token: str) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            requests.append((token, request.url.path, json.loads(request.content)))
            return httpx.Response(201, json={})

        return real_client(token, httpx.MockTransport(handler))

    monkeypatch.setenv("GITHUB_TOKEN", GITHUB_CREDENTIAL)
    monkeypatch.setattr(api, "client", client)
    return requests


async def turn_step(store: Store, tools: list[Tool]) -> CallRow:
    """A running agent turn that was given `tools`, as `Session.prompt` records one."""
    work = WorkItem("1", "Fix it", "Body", None, "https://github.com/acme/api")
    run = await store.create_run(
        WorkflowRef("tickets", SNAPSHOT), Source("test.issue", "Test issue"), work
    )
    assert run is not None
    return await store.create_call(
        run.id,
        0,
        kind="step",
        name="fixer",
        function=engine.ref(run_turn.fn),
        args={"tools": TypeAdapter(list[Tool]).dump_python(tools, mode="json")},
        token_hash=hash_token(CREDENTIAL),
    )


async def call(
    client: httpx.AsyncClient, step: CallRow, name: str, arguments: dict[str, JsonValue]
) -> httpx.Response:
    return await client.post(
        f"/internal/step-runs/{step.id}/tools/call",
        json={"name": name, "arguments": arguments},
    )


async def tool_events(store: Store, step: CallRow) -> list[str]:
    events = await store.list_events(step.run_id)
    assert all(event.call_id == step.id for event in events)
    return [event.message for event in events if event.kind == "tool"]


async def test_a_call_runs_the_tool_on_the_pull_request_it_is_bound_to(
    client: httpx.AsyncClient, store: Store, github: list[tuple[str, str, JsonValue]]
) -> None:
    step = await turn_step(store, list(PULL.tools(SESSION)))

    response = await call(client, step, "comment", {"body": "Pushed a fix."})

    assert response.status_code == 200
    assert response.json() == {
        "text": "commented on https://github.com/acme/api/pull/5",
        "awaiting": False,
        "is_error": False,
    }
    assert github == [
        (
            GITHUB_CREDENTIAL,
            "/repos/acme/api/issues/5/comments",
            {"body": "Pushed a fix.\n\n<!-- fledge-agent:fixer -->"},
        )
    ]
    assert await tool_events(store, step) == [
        'comment {"body": "Pushed a fix."} succeeded: '
        "commented on https://github.com/acme/api/pull/5"
    ]


async def test_a_call_cannot_change_what_the_tool_is_bound_to(
    client: httpx.AsyncClient, store: Store, github: list[tuple[str, str, JsonValue]]
) -> None:
    step = await turn_step(store, list(PULL.tools(SESSION)))
    other = TypeAdapter(PullRequest).dump_python(PULL, mode="json") | {"number": 6}

    response = await call(client, step, "comment", {"body": "hi", "pr": other})

    assert response.json()["is_error"]
    assert github == []


async def test_a_tool_the_turn_was_not_given_is_refused_and_does_not_run(
    client: httpx.AsyncClient, store: Store, github: list[tuple[str, str, JsonValue]]
) -> None:
    with_none = await turn_step(store, [])

    response = await call(client, with_none, "comment", {"body": "Pushed a fix."})

    assert response.status_code == 404
    assert github == []
    assert await tool_events(store, with_none) == [
        'comment {"body": "Pushed a fix."} refused: '
        "this step was not given a tool of that name"
    ]


async def test_a_tool_that_raises_is_recorded_as_failed_and_the_agent_is_told_why(
    client: httpx.AsyncClient, store: Store
) -> None:
    step = await turn_step(store, [snapshot_tool("explode")])

    response = await call(client, step, "explode", {"why": "no such thread"})

    assert response.status_code == 200
    assert response.json() == {
        "text": "ValueError: no such thread",
        "awaiting": False,
        "is_error": True,
    }
    assert await tool_events(store, step) == [
        'explode {"why": "no such thread"} failed: ValueError: no such thread'
    ]


async def test_a_tool_that_asks_a_person_reports_that_it_is_awaiting(
    client: httpx.AsyncClient, store: Store
) -> None:
    step = await turn_step(store, [snapshot_tool("ask")])

    response = await call(client, step, "ask", {"question": "tabs?"})

    assert response.json() == {
        "text": "asked 'tabs?'",
        "awaiting": True,
        "is_error": False,
    }
