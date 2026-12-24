from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from fledge import engine
from fledge.agents import Review, run_turn
from fledge.control.store import CallRow, RunRow, Store, WorkflowRef, hash_token
from fledge.control.web.app import create_app
from fledge.core import WorkItem
from fledge.handles import Event
from fledge.triggers import Source

pytestmark = pytest.mark.anyio


def web_event(body: str, external_id: str, author: str = "web") -> Event:
    return Event("web", external_id, author, body)


UNTRUSTED_TITLE = "<script>alert(1)</script>"
SNAPSHOT_FILES = {"ticket_to_pr.py": "# workflow source"}
TICKET_TO_PR = WorkflowRef("ticket_to_pr", "snapshot-under-test")
ISSUES = Source("test.issue", "Test issue")


def work_item(external_id: str, title: str = "Fix the thing") -> WorkItem:
    return WorkItem(
        external_id=external_id,
        title=title,
        body="Body",
        url=f"https://example.test/issues/{external_id}",
        repo_url="https://example.test/repo.git",
        ref=f"acme/api#{external_id}",
    )


@pytest.fixture
async def store(database_url: str) -> AsyncIterator[Store]:
    async with Store(database_url) as store:
        await store.save_snapshot(TICKET_TO_PR.snapshot_hash, SNAPSHOT_FILES)
        yield store


@pytest.fixture
async def client(store: Store) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(store, {}, {})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def make_run(
    store: Store, title: str = "Fix the thing", external_id: str = "1"
) -> RunRow:
    run = await store.create_run(TICKET_TO_PR, ISSUES, work_item(external_id, title))
    assert run is not None
    return run


async def make_step(
    store: Store,
    run: RunRow,
    index: int = 0,
    name: str = "clone_repo",
    args: dict[str, JsonValue] | None = None,
) -> tuple[CallRow, str]:
    token = f"token-{uuid4()}"
    step = await store.create_call(
        run.id,
        index,
        kind="step",
        name=name,
        function=f"fledge.steps:{name}",
        args={} if args is None else args,
        token_hash=hash_token(token),
    )
    return step, token


async def make_turn(
    store: Store,
    run: RunRow,
    agent: str,
    prompt: str,
    *,
    review: bool = False,
) -> CallRow:
    """The run's next call, recorded the way `Agent.prompt` records one."""
    return await store.create_call(
        run.id,
        len(await store.list_journal(run.id)),
        kind="step",
        name=agent,
        function=engine.ref(run_turn.fn),
        args={
            "agent": {
                "name": agent,
                "harness_type": "fledge.builtin.harnesses.claude_code:ClaudeCode",
                "harness": {},
            },
            "prompt": prompt,
            "repo": {"path": "/workspace/repo"},
            "schema": TypeAdapter(Review).json_schema() if review else None,
        },
        token_hash=hash_token(f"token-{uuid4()}"),
    )


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


TURN_USAGE: dict[str, JsonValue] = {
    "agent": "dev",
    "model": "claude-test",
    "input_tokens": 1200,
    "cached_input_tokens": 1000,
    "output_tokens": 30,
    "cost_usd": "0.625",
}


async def test_list_runs_newest_first(client: httpx.AsyncClient, store: Store) -> None:
    first = await make_run(store, external_id="1")
    second = await make_run(store, external_id="2")
    response = await client.get("/api/runs")
    assert response.status_code == 200
    assert [run["id"] for run in response.json()] == [str(second.id), str(first.id)]


async def test_get_run_includes_steps_and_guidance(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    step, _ = await make_step(store, run)
    await store.finish_call(step.id, "succeeded", {"branch": "fledge/1"})
    await store.add_to_inbox(run.id, web_event("first", "w1"))
    await store.claim_inbox(run.id, [])
    await store.add_to_inbox(run.id, Event("github.issue:1", "c1", "alice", "second"))

    response = await client.get(f"/api/runs/{run.id}")
    assert response.status_code == 200
    body = response.json()
    assert body["run"]["id"] == str(run.id)
    [step_out] = body["calls"]
    assert step_out["name"] == "clone_repo"
    assert step_out["kind"] == "step"
    assert step_out["status"] == "succeeded"
    assert step_out["result"] == {"branch": "fledge/1"}
    assert "token_hash" not in step_out
    assert [(g["body"], g["delivered"]) for g in body["inbox"]] == [
        ("first", True),
        ("second", False),
    ]


@pytest.mark.parametrize(
    "path",
    [
        "/api/runs/{id}",
        "/api/runs/{id}/events",
        "/runs/{id}",
        "/runs/{id}/live",
    ],
)
async def test_unknown_run_is_404(client: httpx.AsyncClient, path: str) -> None:
    response = await client.get(path.format(id=uuid4()))
    assert response.status_code == 404


async def test_events_after_cursor(client: httpx.AsyncClient, store: Store) -> None:
    run = await make_run(store)
    first, second, third = await store.append_events(
        run.id, [("state", "a"), ("log", "b"), ("agent", "c")]
    )

    response = await client.get(f"/api/runs/{run.id}/events")
    assert [e["message"] for e in response.json()] == ["a", "b", "c"]

    response = await client.get(f"/api/runs/{run.id}/events?after={first.id}")
    assert response.status_code == 200
    assert [(e["id"], e["kind"]) for e in response.json()] == [
        (second.id, "log"),
        (third.id, "agent"),
    ]


async def test_cancel_active_run_then_finished_run_conflicts(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    response = await client.post(f"/api/runs/{run.id}/cancel")
    assert response.status_code == 200
    assert response.json()["cancel_requested"] is True

    await store.finish_run(run.id, "cancelled")
    response = await client.post(f"/api/runs/{run.id}/cancel")
    assert response.status_code == 409

    response = await client.post(f"/api/runs/{uuid4()}/cancel")
    assert response.status_code == 404


@pytest.mark.parametrize("path", ["/api/runs/{id}/guidance", "/runs/{id}/guidance"])
async def test_guidance_cannot_be_sent_from_the_web_or_api(
    client: httpx.AsyncClient, store: Store, path: str
) -> None:
    run = await make_run(store)
    response = await client.post(path.format(id=run.id), data={"body": "use tabs"})
    assert response.status_code == 404
    assert await store.list_inbox(run.id) == []
    page = (await client.get(f"/runs/{run.id}")).text
    assert "Comments on the issue reach the agents as guidance." in page
    assert "guidance-form" not in page


@pytest.mark.parametrize(
    "route",
    [
        ("GET", "", None),
        ("POST", "/events", {"events": []}),
        ("POST", "/inbox/claim", {"handles": []}),
        ("POST", "/result", {"status": "succeeded"}),
        ("POST", "/usage", TURN_USAGE),
        ("POST", "/merged", {"at": "2026-11-01T12:00:00Z"}),
    ],
)
@pytest.mark.parametrize(
    "headers",
    [{}, bearer("wrong"), {"Authorization": "Basic abc"}],
    ids=["missing", "wrong", "not-bearer"],
)
async def test_internal_routes_require_the_step_token(
    client: httpx.AsyncClient,
    store: Store,
    route: tuple[str, str, object],
    headers: dict[str, str],
) -> None:
    method, suffix, payload = route
    run = await make_run(store)
    step, _ = await make_step(store, run)
    await store.add_to_inbox(run.id, web_event("pending", "w1"))
    response = await client.request(
        method, f"/internal/step-runs/{step.id}{suffix}", json=payload, headers=headers
    )
    assert response.status_code == 401
    refreshed = await store.get_call(step.id)
    assert refreshed is not None
    assert refreshed.status == "running"
    [guidance] = await store.list_inbox(run.id)
    assert guidance.delivered_at is None
    assert await store.list_usage(run.id) == []
    assert (await store.get_run(run.id)) == run


async def test_a_wait_has_no_token_to_authenticate_with(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    wait = await store.create_call(
        run.id,
        0,
        "wait",
        "merged",
        function="fledge.builtin.github.pulls:merged",
        args={},
    )
    assert wait.token_hash is None

    response = await client.get(
        f"/internal/step-runs/{wait.id}", headers=bearer("anything")
    )

    assert response.status_code == 401


async def test_internal_unknown_step_run_is_404(client: httpx.AsyncClient) -> None:
    response = await client.get(f"/internal/step-runs/{uuid4()}", headers=bearer("x"))
    assert response.status_code == 404


async def test_internal_context_has_the_calls_function_and_arguments(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    clone, _ = await make_step(store, run, 0, "clone_repo")
    await store.finish_call(clone.id, "succeeded", {"branch": "fledge/1"})
    implement, token = await make_step(
        store, run, 1, "run_turn", {"agent": "implementer", "prompt": "Fix it"}
    )

    response = await client.get(
        f"/internal/step-runs/{implement.id}", headers=bearer(token)
    )
    assert response.status_code == 200
    assert response.json() == {
        "run_id": str(run.id),
        "work": {
            "external_id": "1",
            "title": "Fix the thing",
            "body": "Body",
            "url": "https://example.test/issues/1",
            "repo_url": "https://example.test/repo.git",
            "ref": "acme/api#1",
        },
        "workflow": "ticket_to_pr",
        "run_url": None,
        "function": "fledge.steps:run_turn",
        "args": {"agent": "implementer", "prompt": "Fix it"},
        "workflow_files": SNAPSHOT_FILES,
    }


async def test_internal_events_are_stored(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    step, token = await make_step(store, run)
    response = await client.post(
        f"/internal/step-runs/{step.id}/events",
        json={
            "events": [
                {"kind": "log", "message": "cloning"},
                {"kind": "agent", "message": "thinking"},
            ]
        },
        headers=bearer(token),
    )
    assert response.status_code == 204
    events = await store.list_events(run.id)
    assert [(e.kind, e.message, e.call_id) for e in events] == [
        ("log", "cloning", step.id),
        ("agent", "thinking", step.id),
    ]


async def test_internal_guidance_is_claimed_once(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    step, token = await make_step(store, run)
    await store.add_to_inbox(run.id, web_event("first", "w1"))
    await store.add_to_inbox(run.id, Event("linear.issue:1", "c1", "ann", "second"))
    url = f"/internal/step-runs/{step.id}/inbox/claim"
    claim = {"handles": ["linear.issue:1"]}

    response = await client.post(url, json=claim, headers=bearer(token))
    assert response.status_code == 200
    assert response.json() == {
        "events": [
            {
                "handle": "web",
                "external_id": "w1",
                "author": "web",
                "body": "first",
            },
            {
                "handle": "linear.issue:1",
                "external_id": "c1",
                "author": "ann",
                "body": "second",
            },
        ]
    }

    response = await client.post(url, json=claim, headers=bearer(token))
    assert response.json() == {"events": []}


@pytest.mark.parametrize(
    ("result", "event"),
    [
        (
            {"status": "succeeded", "result": {"branch": "fledge/1"}},
            "step clone_repo succeeded",
        ),
        (
            {"status": "failed", "error": "RuntimeError: clone failed"},
            "step clone_repo failed: RuntimeError: clone failed",
        ),
    ],
    ids=["succeeded", "failed"],
)
async def test_internal_result_is_recorded_once_with_a_state_event(
    client: httpx.AsyncClient,
    store: Store,
    result: dict[str, JsonValue],
    event: str,
) -> None:
    run = await make_run(store)
    step, token = await make_step(store, run)
    url = f"/internal/step-runs/{step.id}/result"

    response = await client.post(url, json=result, headers=bearer(token))
    assert response.status_code == 204
    finished = await store.get_call(step.id)
    assert finished is not None
    assert (finished.status, finished.result, finished.error) == (
        result["status"],
        result.get("result"),
        result.get("error"),
    )
    events = await store.list_events(run.id)
    assert [(e.kind, e.message, e.call_id) for e in events] == [
        ("state", event, step.id)
    ]

    response = await client.post(
        url, json={"status": "succeeded", "result": "late"}, headers=bearer(token)
    )
    assert response.status_code == 409
    unchanged = await store.get_call(step.id)
    assert unchanged == finished
    assert len(await store.list_events(run.id)) == 1


async def test_index_page_lists_runs_escaped(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store, UNTRUSTED_TITLE)
    response = await client.get("/")
    assert response.status_code == 200
    html = response.text
    assert f'href="/runs/{run.id}"' in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert UNTRUSTED_TITLE not in html
    assert "<form" not in html


async def test_runs_show_their_source(client: httpx.AsyncClient, store: Store) -> None:
    linked = await make_run(store)
    unlinked = await store.create_run(
        TICKET_TO_PR, ISSUES, replace(work_item("2"), url="javascript:x", ref=None)
    )
    assert unlinked is not None
    linked_chip = (
        '<a class="source" href="https://example.test/issues/1">'
        '<span class="source-kind">Test issue</span>'
        '<span class="source-ref" title="acme/api#1">acme/api#1</span></a>'
    )
    unlinked_chip = (
        '<span class="source"><span class="source-kind">Test issue</span></span>'
    )

    index = (await client.get("/runs")).text
    linked_page = (await client.get(f"/runs/{linked.id}")).text
    unlinked_page = (await client.get(f"/runs/{unlinked.id}")).text

    assert linked_chip in index
    assert unlinked_chip in index
    assert 'href="javascript:x"' not in index
    assert linked_chip in linked_page
    assert unlinked_chip in unlinked_page


async def test_run_page_links_the_pull_requests_the_run_opened(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    step, token = await make_step(store, run, 0, "open")
    url = "https://github.com/acme/api/pull/7"
    for body in [
        {"url": url, "state": "draft", "head": None},
        {"url": url, "state": "open", "head": None},
        {"url": "javascript:x", "state": "open", "head": None},
    ]:
        response = await client.post(
            f"/internal/step-runs/{step.id}/pull-requests",
            json=body,
            headers=bearer(token),
        )
        assert response.status_code == 204

    page = (await client.get(f"/runs/{run.id}")).text
    live = (await client.get(f"/runs/{run.id}/live?after=0")).text
    detail = (await client.get(f"/api/runs/{run.id}")).json()

    link = (
        f'<a class="source" href="{url}"><span class="source-kind">PR</span>'
        f'<span class="source-ref" title="{url}">#7</span>'
        '<span class="pill pill-open">open</span></a>'
    )
    assert link in page
    assert link in live
    assert 'href="javascript:x"' not in page
    assert detail["pull_requests"] == [
        {"url": url, "state": "open"},
        {"url": "javascript:x", "state": "open"},
    ]


async def test_run_page_renders_calls_and_guidance(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store, UNTRUSTED_TITLE)
    results: list[JsonValue] = [
        "https://example.test/pull/3",
        "javascript:x",
        {"branch": "<b>main</b>"},
        [1, "two"],
        None,
    ]
    for index, result in enumerate(results):
        step, _ = await make_step(store, run, index, f"call_{index}")
        await store.finish_call(step.id, "succeeded", result)
    await store.add_to_inbox(run.id, web_event("<b>bold</b>", "w1"))

    response = await client.get(f"/runs/{run.id}")
    assert response.status_code == 200
    html = response.text
    assert UNTRUSTED_TITLE not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<h2>Calls</h2>" in html
    assert '<ol id="calls" class="calls">' in html
    assert '<a href="https://example.test/pull/3">' in html
    assert 'href="javascript:x"' not in html
    result = '<div class="call-result mono">'
    assert f"{result}javascript:x</div>" in html
    assert (
        f"{result}{{&#34;branch&#34;:&#34;&lt;b&gt;main&lt;/b&gt;&#34;}}</div>" in html
    )
    assert f"{result}[1,&#34;two&#34;]</div>" in html
    assert "None</div>" not in html
    assert "&lt;b&gt;bold&lt;/b&gt;" in html
    assert "not delivered" in html
    assert 'id="cancel" type="button">' in html


async def test_run_page_links_back_to_its_workflow(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)

    html = (await client.get(f"/runs/{run.id}")).text

    assert '<a href="/">Workflows</a>' in html
    assert f'<a href="/workflows/{run.workflow}">{run.workflow}</a> / ' in html


async def test_run_page_hides_cancel_for_finished_run(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    await store.finish_run(run.id, "succeeded")
    response = await client.get(f"/runs/{run.id}")
    assert 'id="cancel" type="button" hidden>' in response.text


async def test_cancel_button_requests_cancel_then_reports_finished(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    response = await client.post(f"/runs/{run.id}/cancel")
    assert response.status_code == 200
    assert response.headers["HX-Trigger"] == "refresh"
    refreshed = await store.get_run(run.id)
    assert refreshed is not None
    assert refreshed.cancel_requested

    await store.finish_run(run.id, "cancelled")
    response = await client.post(f"/runs/{run.id}/cancel")
    assert response.status_code == 409
    assert response.text == "run has already finished"


async def test_live_fragment_appends_new_events_and_polls_while_active(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    first, second = await store.append_events(run.id, [("log", "a"), ("log", "<b>")])

    page = (await client.get(f"/runs/{run.id}")).text
    assert f'hx-get="/runs/{run.id}/live?after={second.id}"' in page
    assert "[log] a</div>" in page

    response = await client.get(f"/runs/{run.id}/live?after={first.id}")
    assert response.status_code == 200
    live = response.text
    assert "every 2s" in live
    assert f"/live?after={second.id}" in live
    assert '<div hx-swap-oob="beforeend:#events"><div>' in live
    assert "[log] &lt;b&gt;</div>" in live
    assert "[log] a</div>" not in live
    assert '<ol id="calls" class="calls" hx-swap-oob="true">' in live

    await store.finish_run(run.id, "succeeded")
    live = (await client.get(f"/runs/{run.id}/live?after={second.id}")).text
    assert "every 2s" not in live
    assert 'hx-trigger="refresh from:body"' in live


@pytest.mark.parametrize(
    ("path", "content_type"),
    [("/static/fledge.css", "text/css"), ("/static/logo.svg", "image/svg+xml")],
)
async def test_pages_link_static_files_that_are_served(
    client: httpx.AsyncClient, path: str, content_type: str
) -> None:
    assert path in (await client.get("/")).text
    response = await client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)


async def test_run_page_shows_one_agents_calls_as_a_conversation(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    first = await make_turn(store, run, "implementer", "Implement <issue>")
    await store.append_events(run.id, [("agent", "Bash: ls")], first.id)
    await store.finish_call(
        first.id, "succeeded", {"message": "Done <b>it</b>", "structured": None}
    )
    review = await make_turn(store, run, "reviewer", "Review it", review=True)
    await store.append_events(run.id, [("agent", "command: git diff")], review.id)
    await store.finish_call(
        review.id,
        "succeeded",
        {
            "message": "Two things",
            "structured": {"approved": False, "comments": ["<b>Cap it</b>"]},
        },
    )
    running = await make_turn(store, run, "implementer", "Address these findings")
    await store.append_event(run.id, "state", "call 2 started")

    html = (await client.get(f"/runs/{run.id}")).text
    implementer_href = f'href="/runs/{run.id}?agent=implementer"'
    assert f'{implementer_href} aria-current="page"' in html
    assert '<span class="pill pill-changes">changes</span>' in html
    assert "ClaudeCode · #0, #2" in html
    assert "Implement &lt;issue&gt;" in html
    assert "Address these findings" in html
    assert "Bash: ls</li>" in html
    assert "Done &lt;b&gt;it&lt;/b&gt;" in html
    assert f'<details id="call-{running.id}" class="turn" open>' in html
    assert f'<details id="call-{first.id}" class="turn">' in html
    assert "Call #2 is running" in html
    assert "Review it" not in html
    assert "command: git diff" not in html
    assert "[state] call 2 started" in html
    assert "[agent]" not in html

    html = (await client.get(f"/runs/{run.id}?agent=reviewer")).text
    assert "Review · approved: false" in html
    assert "<li>&lt;b&gt;Cap it&lt;/b&gt;</li>" in html
    assert "command: git diff</li>" in html
    assert "Implement &lt;issue&gt;" not in html

    html = (await client.get(f"/runs/{run.id}?agent=nobody")).text
    assert f'{implementer_href} aria-current="page"' in html


async def test_live_fragment_updates_the_shown_agents_thread(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    first = await make_turn(store, run, "implementer", "Implement it")
    page = (await client.get(f"/runs/{run.id}")).text
    assert "agent=implementer&amp;shown=1" in page

    await store.append_events(run.id, [("agent", "Edit: a.py")], first.id)
    await store.finish_call(
        first.id, "succeeded", {"message": "Done", "structured": None}
    )
    second = await make_turn(store, run, "implementer", "Fix the findings")
    [event] = await store.append_events(run.id, [("agent", "Read: b.py")], second.id)

    live = (
        await client.get(f"/runs/{run.id}/live?after=0&agent=implementer&shown=1")
    ).text
    assert f'hx-swap-oob="beforeend:#call-{first.id}-activity"><li' in live
    assert "Edit: a.py</li>" in live
    assert f'<div id="call-{first.id}-outcome" hx-swap-oob="true">' in live
    assert "Done</div>" in live
    assert '<div hx-swap-oob="beforeend:#thread">' in live
    assert f'<details id="call-{second.id}" class="turn" open>' in live
    assert "Fix the findings" in live
    assert "Read: b.py</li>" in live
    assert f"after={event.id}&amp;agent=implementer&amp;shown=2" in live


async def test_live_fragment_reloads_a_page_opened_before_any_agent_ran(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    response = await client.get(f"/runs/{run.id}/live")
    assert "HX-Refresh" not in response.headers

    await make_turn(store, run, "implementer", "Implement it")
    response = await client.get(f"/runs/{run.id}/live")
    assert response.headers["HX-Refresh"] == "true"


async def make_runs(store: Store, count: int, title: str = "Run") -> list[RunRow]:
    return [
        await make_run(store, f"{title} {n:02d}", f"{title}-{n}") for n in range(count)
    ]


async def test_home_lists_busy_workflows_with_their_current_step(
    client: httpx.AsyncClient, store: Store
) -> None:
    first, *_ = await make_runs(store, 6)
    assert await store.mark_run_running(first.id)
    await store.create_call(first.id, 0, "wait", "merged", function="m:merged", args={})

    html = (await client.get("/")).text

    assert '<a href="/" aria-current="page">Workflows</a>' in html
    assert "1 running · 5 queued" in html
    assert "waiting on merged" in html
    assert "Run 04" in html
    assert "Run 05" not in html
    assert (
        '<a class="more" href="/workflows/ticket_to_pr">1 more in ticket_to_pr</a>'
        in html
    )
    assert "Nothing running" not in html


async def test_home_lists_idle_workflows(
    client: httpx.AsyncClient, store: Store
) -> None:
    assert "No runs yet." in (await client.get("/")).text

    [run] = await make_runs(store, 1)
    await store.finish_run(run.id, "succeeded")
    html = (await client.get("/")).text

    assert "Nothing running" in html
    assert "last run" in html
    assert "In progress" not in html


async def test_workflow_page_caps_runs_in_progress_and_pages_finished_ones(
    client: httpx.AsyncClient, store: Store
) -> None:
    finished = await make_runs(store, 26, "Done")
    for run in finished:
        await store.finish_run(run.id, "failed")
    await make_runs(store, 11, "Active")

    html = (await client.get("/workflows/ticket_to_pr")).text
    assert "Showing 10 of 11" in html
    assert "Active 10" not in html
    assert "Done 25" in html
    assert "Done 00" not in html
    assert "26 runs" in html
    older = f'href="/workflows/ticket_to_pr?before={finished[1].id}">Older</a>'
    assert older in html
    assert '<span class="page-link" aria-disabled="true">Newer</span>' in html

    all_active = (await client.get("/workflows/ticket_to_pr?active=all")).text
    assert "Active 10" in all_active
    last_page = (
        await client.get(f"/workflows/ticket_to_pr?before={finished[1].id}")
    ).text
    assert "Done 00" in last_page
    assert "Done 01" not in last_page
    assert f'?after={finished[0].id}">Newer</a>' in last_page


async def test_loaded_workflow_without_runs_is_listed_and_has_a_page(
    store: Store,
) -> None:
    app = create_app(
        store, {"tickets": "watching acme/api for issues labelled fledge"}, {}
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        html = (await client.get("/")).text
        page = await client.get("/workflows/tickets")

    assert "tickets" in html
    assert "no runs yet" in html
    assert "watching acme/api for issues labelled fledge" in html
    assert page.status_code == 200


async def test_unknown_workflow_page_is_404(client: httpx.AsyncClient) -> None:
    response = await client.get("/workflows/nope")
    assert response.status_code == 404


async def test_runs_page_filters_and_keeps_filters_when_paging(
    client: httpx.AsyncClient, store: Store
) -> None:
    runs = await make_runs(store, 3, UNTRUSTED_TITLE)
    await store.finish_run(runs[0].id, "failed")

    html = (await client.get("/runs", params={"q": "script", "status": "pending"})).text
    assert '<a href="/runs" aria-current="page">All runs</a>' in html
    assert "2 runs" in html
    assert UNTRUSTED_TITLE not in html
    assert '<option value="pending" selected>pending</option>' in html
    assert 'value="script"' in html
    assert '<a class="clear" href="/runs">Clear</a>' in html

    empty = (await client.get("/runs", params={"q": "nothing like it"})).text
    assert "No runs match." in empty

    response = await client.get("/runs", params={"status": "bogus"})
    assert response.status_code == 422


async def test_runs_page_links_keep_the_filters(
    client: httpx.AsyncClient, store: Store
) -> None:
    runs = await make_runs(store, 51)

    html = (
        await client.get("/runs", params={"workflow": "ticket_to_pr", "q": "Run"})
    ).text

    assert "51 runs" in html
    query = f"q=Run&amp;workflow=ticket_to_pr&amp;status=&amp;before={runs[1].id}"
    assert f'href="/runs?{query}">Older</a>' in html


async def test_usage_is_stored_against_its_call_and_kept_when_the_step_fails(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    step, token = await make_step(store, run, name="dev")
    base = f"/internal/step-runs/{step.id}"
    tokens_only = {**TURN_USAGE, "model": None, "cost_usd": None}

    for usage in [TURN_USAGE, tokens_only]:
        response = await client.post(f"{base}/usage", json=usage, headers=bearer(token))
        assert response.status_code == 204
    failed = {"status": "failed", "error": "RuntimeError: turn 3 failed"}
    response = await client.post(f"{base}/result", json=failed, headers=bearer(token))
    assert response.status_code == 204

    stored = await store.list_usage(run.id)
    assert [
        (u.call_id, u.agent, u.model, u.input_tokens, u.cached_input_tokens)
        for u in stored
    ] == [
        (step.id, "dev", "claude-test", 1200, 1000),
        (step.id, "dev", None, 1200, 1000),
    ]
    assert [(u.output_tokens, u.cost_usd) for u in stored] == [
        (30, Decimal("0.625")),
        (30, None),
    ]
    refreshed = await store.get_run(run.id)
    assert refreshed is not None
    assert refreshed.cost_usd == Decimal("0.625")


async def test_run_page_shows_the_total_cost_and_the_time_to_merge(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    for index in range(2):
        turn, turn_token = await make_step(store, run, index, "dev")
        await client.post(
            f"/internal/step-runs/{turn.id}/usage",
            json=TURN_USAGE,
            headers=bearer(turn_token),
        )
    step, token = await make_step(store, run, 2, "merge")
    merged_at = run.created_at + timedelta(hours=1, minutes=5)
    response = await client.post(
        f"/internal/step-runs/{step.id}/merged",
        json={"at": merged_at.isoformat()},
        headers=bearer(token),
    )
    assert response.status_code == 204

    html = (await client.get(f"/runs/{run.id}")).text

    assert '<dt>cost</dt><dd class="mono">$1.25</dd>' in html
    assert '<dt>time to merge</dt><dd class="mono">1h 05m</dd>' in html
    detail = (await client.get(f"/api/runs/{run.id}")).json()["run"]
    assert Decimal(detail["cost_usd"]) == Decimal("1.25")
    assert detail["merged_at"] == merged_at.isoformat().replace("+00:00", "Z")


async def test_run_page_shows_no_cost_or_time_to_merge_for_a_run_without_them(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)

    html = (await client.get(f"/runs/{run.id}")).text

    assert '<dt>cost</dt><dd class="mono">\N{EM DASH}</dd>' in html
    assert "$0.00" not in html
    assert "time to merge" not in html


async def test_workflows_that_failed_to_load_are_shown(store: Store) -> None:
    app = create_app(store, {}, {"review": "ConnectionError: 301"})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        html = (await client.get("/")).text
        errors = (await client.get("/api/workflow-errors")).json()

    assert "Failed to load" in html
    assert "ConnectionError: 301" in html
    assert errors == {"review": "ConnectionError: 301"}


async def test_a_call_made_in_a_branch_is_listed_with_its_branch(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    await make_step(store, run, 0, "checkout")
    for index, name in enumerate(["general", "security"]):
        await store.create_call(
            run.id,
            0,
            kind="step",
            name=name,
            function=f"fledge.steps:{name}",
            args={},
            branch=f"1.{index}",
        )

    body = (await client.get(f"/api/runs/{run.id}")).json()
    assert [(c["name"], c["branch"], c["position"]) for c in body["calls"]] == [
        ("checkout", "", 0),
        ("general", "1.0", 0),
        ("security", "1.1", 0),
    ]

    html = (await client.get(f"/runs/{run.id}")).text
    for ref in ["#0", "#1.0/0", "#1.1/0"]:
        assert f'<span class="mono muted">{ref}</span>' in html


async def test_calls_are_listed_under_the_stage_they_were_made_in(
    client: httpx.AsyncClient, store: Store
) -> None:
    run = await make_run(store)
    for position, (name, stage) in enumerate(
        [("checkout", "setup"), ("implement", "build"), ("lint", "setup")]
    ):
        await store.create_call(
            run.id,
            position,
            kind="step",
            name=name,
            function=f"fledge.steps:{name}",
            args={},
            stage=stage,
        )

    body = (await client.get(f"/api/runs/{run.id}")).json()
    assert [(c["name"], c["stage"]) for c in body["calls"]] == [
        ("checkout", "setup"),
        ("implement", "build"),
        ("lint", "setup"),
    ]

    html = (await client.get(f"/runs/{run.id}")).text
    names = ["setup", "checkout", "lint", "build", "implement"]
    positions = [
        html.index(f'<span class="mono">{n}</span>')
        if n in {"setup", "build"}
        else html.index(f'<span class="mono call-name">{n}</span>')
        for n in names
    ]
    assert positions == sorted(positions)
