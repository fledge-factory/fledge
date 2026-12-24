"""Recording evidence through the internal API, and showing it on the run page."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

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
        "Demo": {"body": "second try", "images": []},
        "Review": review,
    }
    later = "9" * 40
    await record(client, step, "record_demo", {"body": "after guidance"})
    assert await settle(client, step, later) == {
        "Demo": {"body": "after guidance", "images": []}
    }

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


@pytest.mark.parametrize("commit", [COMMIT, None])
async def test_a_step_records_evidence_of_its_own(
    client: httpx.AsyncClient, store: Store, run: RunRow, commit: str | None
) -> None:
    step = await turn(store, run, 0)

    response = await client.post(
        f"/internal/step-runs/{step.id}/evidence/values",
        json={
            "name": "Risk",
            "value": FINE,
            "value_schema": TypeAdapter(Finding).json_schema(),
            "commit": commit,
        },
    )

    assert response.status_code == 204
    [version] = await store.list_evidence(run.id)
    assert (version.name, version.value, version.commit) == ("Risk", FINE, commit)
    page = (await client.get(f"/runs/{run.id}")).text
    assert '<span class="tag">pass</span>' in page


PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


async def upload(
    client: httpx.AsyncClient, step: CallRow, data: bytes
) -> httpx.Response:
    return await client.post(f"/internal/step-runs/{step.id}/images", content=data)


async def test_the_run_page_shows_a_copy_of_an_image(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    step = await turn(store, run, 0, DEMO.tool())
    image_id = (await upload(client, step, PNG)).json()["id"]
    await record(client, step, "record_demo", {"body": "Look.", "images": [image_id]})

    path = f"/runs/{run.id}/images/{image_id}"
    page = (await client.get(f"/runs/{run.id}")).text
    image = await client.get(path)
    elsewhere = await client.get(f"/runs/{uuid4()}/images/{image_id}")

    assert f'<img src="{path}"' in page
    # The caption is inline, so the images need a block to start on a new line.
    assert f'Look.</span><div><a class="picture" href="{path}"' in page
    assert (image.content, image.headers["content-type"]) == (PNG, "image/png")
    assert image.headers["x-content-type-options"] == "nosniff"
    assert elsewhere.status_code == 404


async def test_an_image_the_page_should_not_show_is_refused(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    step = await turn(store, run, 0, DEMO.tool())

    script = await upload(client, step, b"<svg onload='alert(1)'/>")
    large = await upload(client, step, PNG + bytes(10 * 1024 * 1024))

    assert (script.status_code, large.status_code) == (415, 413)
    assert "PNG, JPEG or WebP" in script.text
    assert "up to 10 MB" in large.text


PULL = "https://github.com/acme/api/pull/5"


async def post(client: httpx.AsyncClient, step: CallRow, head: str | None) -> None:
    """What the step that posts a Demo to PULL reports."""
    base = f"/internal/step-runs/{step.id}"
    pull: JsonValue = {"url": PULL, "state": "open", "head": head}
    posted: JsonValue = {"name": "Demo", "pull_request_url": PULL}
    for path, body in (("/pull-requests", pull), ("/evidence/posts", posted)):
        response = await client.post(base + path, json=body)
        assert response.status_code == 204


async def test_posted_evidence_is_outdated_once_its_pull_request_moves_on(
    client: httpx.AsyncClient, store: Store, run: RunRow
) -> None:
    step = await turn(store, run, 0, DEMO.tool(), REVIEW.tool())
    await record(client, step, "record_demo", {"body": "It works."})
    review: JsonValue = {"security": FINE, "architecture": FINE}
    await record(client, step, "record_review", review)
    await settle(client, step)

    async def outdated() -> list[str]:
        detail = (await client.get(f"/api/runs/{run.id}")).json()
        shown = [e["name"] for e in detail["evidence"] if e["outdated"]]
        page = (await client.get(f"/runs/{run.id}")).text
        assert page.count(">outdated<") == len(shown)
        return shown

    assert await outdated() == []
    await post(client, step, COMMIT)
    assert await outdated() == []
    await store.record_pull_request(run.id, PULL, "open", "9" * 40)
    # The review is posted nowhere, so nothing makes it outdated.
    assert await outdated() == ["Demo"]
    # A step that does not know the latest commit leaves the one that is known.
    await store.record_pull_request(run.id, PULL, "merged")
    assert await outdated() == ["Demo"]


@pytest.mark.parametrize("public_url", [None, "https://fledge.example.com"])
async def test_a_step_is_told_its_workflow_and_the_address_of_its_run(
    store: Store, run: RunRow, public_url: str | None
) -> None:
    step = await turn(store, run, 0)
    app = create_app(store, {}, {}, public_url)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(
            f"/internal/step-runs/{step.id}",
            headers={"Authorization": f"Bearer {CREDENTIAL}"},
        )

    context = response.json()
    assert context["workflow"] == "tickets"
    expected = None if public_url is None else f"{public_url}/runs/{run.id}"
    assert context["run_url"] == expected


async def test_a_run_without_evidence_has_no_evidence_heading(
    client: httpx.AsyncClient, run: RunRow
) -> None:
    page = (await client.get(f"/runs/{run.id}")).text

    assert "<h2>Evidence</h2>" not in page
