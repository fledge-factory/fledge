from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest

from fledge.control.store import CallRow, RunRow, Store, WorkflowRef
from fledge.control.web import views
from fledge.control.web.app import create_app
from fledge.control.web.run_metrics import RunMetrics
from fledge.control.web.schemas import CallOut, RunDetail, RunOut
from fledge.core import WorkItem
from fledge.engine import CallKind
from fledge.harnesses import Usage
from fledge.triggers import Source

WORKFLOW = WorkflowRef("ticket_to_pr", "snapshot-under-test")
STARTED = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
async def store(database_url: str) -> AsyncIterator[Store]:
    async with Store(database_url) as store:
        await store.save_snapshot(WORKFLOW.snapshot_hash, {"ticket_to_pr.py": ""})
        yield store


@pytest.fixture
async def client(store: Store) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app(store, {}, {}))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def make_call(store: Store, run: RunRow, position: int, name: str) -> CallRow:
    return await store.create_call(
        run.id, position, "step", name, function=f"fledge.steps:{name}", args={}
    )


def usage(cost_usd: str | None, model: str | None = "model-a") -> Usage:
    return Usage(
        model=model,
        input_tokens=1_200_000,
        cached_input_tokens=1_000_000,
        output_tokens=15_400,
        cost_usd=None if cost_usd is None else Decimal(cost_usd),
    )


@pytest.mark.anyio
async def test_run_page_shows_cost_by_agent_and_cost_per_call(
    client: httpx.AsyncClient, store: Store
) -> None:
    item = WorkItem("1", "Fix the thing", "Body", None, "https://example.test/repo.git")
    run = await store.create_run(WORKFLOW, Source("test.issue", "Test issue"), item)
    assert run is not None
    await make_call(store, run, 0, "clone_repo")
    first = await make_call(store, run, 1, "implement")
    second = await make_call(store, run, 2, "fix")
    review = await make_call(store, run, 3, "review")
    await store.record_usage(run.id, first.id, "dev", usage("0.50"))
    await store.record_usage(run.id, first.id, "dev", usage("0.25", "model-b"))
    await store.record_usage(run.id, second.id, "dev", usage("1.10"))
    await store.record_usage(run.id, review.id, "reviewer", usage(None, None))

    page = (await client.get(f"/runs/{run.id}")).text
    live = (await client.get(f"/runs/{run.id}/live")).text

    dev = (
        '<td><strong>dev</strong><div class="mono muted">model-a, model-b</div></td>'
        '<td class="num">3</td>'
        '<td class="num" title="3,600,000 in, 46,200 out">3.6M / 46k</td>'
        '<td class="num">$1.85</td>'
    )
    reviewer = (
        '<td><strong>reviewer</strong><div class="mono muted"></div></td>'
        '<td class="num">1</td>'
        '<td class="num" title="1,200,000 in, 15,400 out">1.2M / 15k</td>'
        '<td class="num">\N{EM DASH}</td>'
    )
    cost = '<span class="mono call-cost">'
    for html in (page, live):
        assert dev in html
        assert reviewer in html
        assert html.index("<strong>dev") < html.index("<strong>reviewer")
        # One cost per call that has usage; clone_repo has none and shows nothing.
        assert [part.partition("<")[0] for part in html.split(cost)[1:]] == [
            "$0.75",
            "$1.10",
            "\N{EM DASH}",
        ]
    assert '<div id="agent-costs">' in page
    assert '<div id="agent-costs" hx-swap-oob="true">' in live


def call(
    position: int, kind: CallKind, name: str, start: int, minutes: int | None
) -> CallOut:
    """A call that started `start` minutes into the run and took `minutes`."""
    started_at = STARTED + timedelta(minutes=start)
    return CallOut(
        id=uuid4(),
        position=position,
        kind=kind,
        name=name,
        function=f"fledge.steps:{name}",
        args={},
        status="running" if minutes is None else "succeeded",
        result=None,
        error=None,
        started_at=started_at,
        finished_at=None
        if minutes is None
        else started_at + timedelta(minutes=minutes),
    )


def detail(calls: list[CallOut]) -> RunDetail:
    run = RunOut(
        id=uuid4(),
        external_id="1",
        workflow="ticket_to_pr",
        title="Fix the thing",
        body="Body",
        url=None,
        repo_url="https://example.test/repo.git",
        ref=None,
        source_kind="test.issue",
        source_label="Test issue",
        status="running",
        cancel_requested=False,
        error=None,
        created_at=STARTED,
        started_at=STARTED,
        finished_at=None,
        merged_at=None,
        cost_usd=None,
    )
    return RunDetail(run=run, pull_requests=[], calls=calls, inbox=[], evidence=[])


def test_run_page_splits_elapsed_time_into_steps_and_each_wait() -> None:
    run = detail(
        [
            call(0, "step", "clone_repo", 0, 20),
            call(1, "wait", "checks_green", 20, 11),
            call(2, "step", "fix", 31, 15),
            call(3, "wait", "checks_green", 46, 11),
            # Still running: counted up to now, 3h 13m after it started.
            call(4, "wait", "merged", 57, None),
        ]
    )
    metrics = RunMetrics(usage=[], now=STARTED + timedelta(minutes=57 + 193))

    page = str(views.run_page(run, [], None, metrics))
    live = str(views.run_live(run, [], 0, None, 0, metrics=metrics))

    bar = (
        '<div class="time-bar" role="img"'
        ' aria-label="steps 35m 00s, checks_green 22m 00s, merged 3h 13m">'
        '<span class="seg seg-0" style="flex-grow: 2100"></span>'
        '<span class="seg seg-1" style="flex-grow: 1320"></span>'
        '<span class="seg seg-2" style="flex-grow: 11580"></span>'
        "</div>"
    )
    legend = (
        '<li><span class="seg seg-1" aria-hidden="true"></span>'
        'checks_green <span class="mono">22m 00s</span></li>'
    )
    assert f'<div id="time-split">{bar}' in page
    assert f'<div id="time-split" hx-swap-oob="true">{bar}' in live
    assert legend in page
    assert legend in live


def test_run_page_has_no_time_bar_before_the_first_call() -> None:
    metrics = RunMetrics(usage=[], now=STARTED)

    page = str(views.run_page(detail([]), [], None, metrics))

    assert '<div id="time-split"><p class="muted">No calls yet.</p></div>' in page
    assert "time-bar" not in page
