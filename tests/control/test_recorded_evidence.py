"""Recording evidence through the internal API, and showing it on the run page."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter
from test_tool_calls import SNAPSHOT, SNAPSHOT_FILES

from fledge import engine
from fledge.agents import run_turn
from fledge.control.store import CallRow, RunRow, Store, WorkflowRef, hash_token
from fledge.control.web.app import create_app
from fledge.core import WorkItem
from fledge.evidence import Evidence, Note
from fledge.tools import Tool
from fledge.triggers import Source

pytestmark = pytest.mark.anyio

CREDENTIAL = "step-run-credential"
COMMIT = "7be0d13" + "0" * 33


@dataclass(frozen=True)
class Finding:
    result: Literal["pass", "concern"]
    reason: str


@dataclass(frozen=True)
class PolicyReview:
    security: Finding
    architecture: Finding


REVIEW = Evidence("Review", PolicyReview)
DEMO = Evidence("Demo", Note)
FINE: JsonValue = {"result": "pass", "reason": "No new inputs."}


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
async def run(store: Store) -> RunRow:
    work = WorkItem("1", "Fix it", "Body", None, "https://github.com/acme/api")
    run = await store.create_run(
        WorkflowRef("tickets", SNAPSHOT), Source("test.issue", "Test issue"), work
    )
    assert run is not None
    return run


async def turn(store: Store, run: RunRow, position: int, *tools: Tool) -> CallRow:
    """A running agent turn that was given `tools`, as `Session.prompt` records one."""
    return await store.create_call(
        run.id,
        position,
        kind="step",
        name="reviewer",
        function=engine.ref(run_turn.fn),
        args={
            "agent": {"name": "reviewer", "harness_type": "x:Fake", "harness": {}},
            "prompt": "Review it.",
            "schema": None,
            "tools": TypeAdapter(list[Tool]).dump_python(list(tools), mode="json"),
        },
        token_hash=hash_token(CREDENTIAL),
    )


async def record(
    client: httpx.AsyncClient, step: CallRow, name: str, value: JsonValue
) -> JsonValue:
    response = await client.post(
        f"/internal/step-runs/{step.id}/tools/call",
        json={"name": name, "arguments": value},
    )
    assert response.status_code == 200
    answer: JsonValue = response.json()
    return answer


async def settle(
    client: httpx.AsyncClient, step: CallRow, commit: str = COMMIT
) -> JsonValue:
    response = await client.post(
        f"/internal/step-runs/{step.id}/evidence", json={"commit": commit}
    )
    assert response.status_code == 200
    values: JsonValue = response.json()["values"]
    return values


async def test_a_step_is_told_the_last_version_it_recorded_of_each_name(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    earlier = await turn(store, run, 0, DEMO.tool())
    await record(client, earlier, "record_demo", {"body": "from an earlier turn"})
    step = await turn(store, run, 1, DEMO.tool(), REVIEW.tool())

    assert await settle(client, step) == {}

    review: JsonValue = {"security": FINE, "architecture": FINE}
    for body in ("first try", "second try"):
        answer = await record(client, step, "record_demo", {"body": body})
        assert answer == {"text": "recorded 'Demo'", "is_error": False}
    await record(client, step, "record_review", review)

    assert await settle(client, step) == {
        "Demo": {"body": "second try"},
        "Review": review,
    }
    later = "9" * 40
    await record(client, step, "record_demo", {"body": "after guidance"})
    assert await settle(client, step, later) == {"Demo": {"body": "after guidance"}}

    versions = await store.list_evidence(run.id)
    assert [(v.name, v.commit) for v in versions] == [
        ("Demo", None),
        ("Demo", COMMIT),
        ("Demo", COMMIT),
        ("Review", COMMIT),
        ("Demo", later),
    ]


async def test_a_value_that_does_not_fit_the_type_is_refused_and_not_stored(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    step = await turn(store, run, 0, REVIEW.tool())

    answer = await record(client, step, "record_review", {"security": FINE})

    assert isinstance(answer, dict)
    assert answer["is_error"]
    assert "architecture" in str(answer["text"])
    assert await store.list_evidence(run.id) == []


async def test_the_run_page_shows_fields_in_the_order_the_type_declares(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    step = await turn(store, run, 0, REVIEW.tool())
    concern: JsonValue = {"result": "concern", "reason": "<b>Imports</b> web."}
    await record(
        client, step, "record_review", {"architecture": concern, "security": FINE}
    )
    await settle(client, step)

    page = (await client.get(f"/runs/{run.id}")).text

    assert "call #0, reviewer" in page
    assert COMMIT[:7] in page
    assert page.index("<dt>security</dt>") < page.index("<dt>architecture</dt>")
    assert '<span class="tag">concern</span>' in page
    assert "&lt;b&gt;Imports&lt;/b&gt; web." in page
    assert page.index('id="evidence"') < page.index('class="run-grid"')


async def test_the_run_page_folds_away_all_but_the_newest_version(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    for position, body in enumerate(["oldest", "older", "newest"]):
        step = await turn(store, run, position, DEMO.tool())
        await record(client, step, "record_demo", {"body": body})

    for path in (f"/runs/{run.id}", f"/runs/{run.id}/live?agent=reviewer&shown=3"):
        page = (await client.get(path)).text
        panel = page[page.index('id="evidence"') :]
        assert panel.count('class="card flush evidence"') == 1
        newest, first, second = panel.split("<details")[:3]
        assert "newest" in newest
        assert "older" in first
        assert "oldest" in second


async def test_a_run_without_evidence_has_no_evidence_heading(
    client: httpx.AsyncClient, run: RunRow
) -> None:
    page = (await client.get(f"/runs/{run.id}")).text

    assert "<h2>Evidence</h2>" not in page
