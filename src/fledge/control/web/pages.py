"""The server-rendered web view.

Buttons post here rather than to the JSON API so that htmx gets HTML back: a
message to show on failure, or a refresh on success.
"""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal, get_args
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response, status
from fastapi.responses import HTMLResponse

from fledge.control.store import (
    RunPage,
    RunRow,
    RunSearch,
    RunStatus,
    Store,
    TerminalRunStatus,
)
from fledge.control.web import metrics_page, views, workflow_metrics
from fledge.control.web.run_metrics import RunMetrics
from fledge.control.web.schemas import (
    CallOut,
    EventOut,
    RunOut,
    existing_run,
    run_detail,
)

_REFRESH = {"HX-Trigger": views.REFRESH_EVENT}
_FINISHED_PAGE = 25
_RUNS_PAGE = 50


async def _events(store: Store, run_id: UUID, after: int) -> list[EventOut]:
    return [
        EventOut.model_validate(event)
        for event in await store.list_events(run_id, after=after)
    ]


async def _metrics(store: Store, run_id: UUID) -> RunMetrics:
    return RunMetrics(await store.list_usage(run_id), datetime.now(UTC))


async def _live(
    store: Store, run_id: UUID, after: int, agent: str | None, shown: int
) -> Response:
    detail = await run_detail(store, run_id)
    if agent is None and views.agent_turns(detail.calls):
        # The page was rendered before any agent ran, so it has no thread to
        # update. Reloading opens it on the agent that is now running.
        return Response(headers={"HX-Refresh": "true"})
    events = await _events(store, run_id, after)
    metrics = await _metrics(store, run_id)
    return HTMLResponse(
        str(views.run_live(detail, events, after, agent, shown, metrics=metrics))
    )


async def _items(store: Store, runs: Sequence[RunRow]) -> list[views.RunItem]:
    calls = await store.running_calls([run.id for run in runs])
    return [
        views.RunItem(
            RunOut.model_validate(run),
            CallOut.model_validate(calls[run.id]) if run.id in calls else None,
        )
        for run in runs
    ]


async def _run_list(store: Store, page: RunPage) -> views.RunList:
    return views.RunList(
        items=await _items(store, page.runs),
        total=page.total,
        newer=page.newer,
        older=page.older,
    )


def _list_routes(
    store: Store, triggers: Mapping[str, str], load_errors: Mapping[str, str]
) -> APIRouter:
    """The pages that list runs: the workflows, one workflow, and all runs."""
    router = APIRouter(default_response_class=HTMLResponse)

    # The loaded workflows are listed even without runs; a removed workflow
    # stays listed, and reachable, for as long as it has runs.

    @router.get("/")
    async def index() -> str:
        active = await _items(store, await store.list_active_runs())
        last_run = await store.last_run_times()
        return str(views.workflows_page(active, last_run, triggers, load_errors))

    @router.get("/workflows/{name}")
    async def workflow(
        name: str,
        active: Literal["all", ""] = "",
        before: UUID | None = None,
        after: UUID | None = None,
    ) -> str:
        if name not in triggers and name not in await store.last_run_times():
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"no workflow {name!r}")
        runs = [run for run in await store.list_active_runs() if run.workflow == name]
        search = RunSearch(workflow=name, statuses=get_args(TerminalRunStatus))
        page = await store.search_runs(
            search, before=before, after=after, limit=_FINISHED_PAGE
        )
        return str(
            views.workflow_page(
                name,
                await _items(store, runs),
                show_all=active == "all",
                finished=await _run_list(store, page),
                metrics=await store.workflow_metrics(
                    name, datetime.now(UTC) - workflow_metrics.WINDOW
                ),
            )
        )

    @router.get("/runs")
    async def runs(
        q: str = "",
        workflow: str = "",
        run_status: Annotated[RunStatus | Literal[""], Query(alias="status")] = "",
        before: UUID | None = None,
        after: UUID | None = None,
    ) -> str:
        search = RunSearch(
            workflow=workflow or None,
            statuses=(run_status,) if run_status else (),
            text=q.strip(),
        )
        page = await store.search_runs(
            search, before=before, after=after, limit=_RUNS_PAGE
        )
        query = {"q": q, "workflow": workflow, "status": run_status}
        names = sorted(await store.last_run_times())
        return str(views.runs_page(names, query, await _run_list(store, page)))

    @router.get("/metrics")
    async def metrics(days: metrics_page.Period = "30") -> str:
        return str(metrics_page.metrics_page(await metrics_page.load(store, days)))

    return router


def page_routes(
    store: Store, triggers: Mapping[str, str], load_errors: Mapping[str, str]
) -> APIRouter:
    router = APIRouter(default_response_class=HTMLResponse)
    router.include_router(_list_routes(store, triggers, load_errors))

    @router.get("/runs/{run_id}")
    async def run_page(run_id: UUID, agent: str | None = None) -> str:
        detail = await run_detail(store, run_id)
        events = await _events(store, run_id, 0)
        return str(views.run_page(detail, events, agent, await _metrics(store, run_id)))

    @router.get("/runs/{run_id}/images/{image_id}")
    async def run_image(run_id: UUID, image_id: UUID) -> Response:
        image = await store.get_image(run_id, image_id)
        if image is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "image not found")
        headers = {
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        }
        return Response(image.data, media_type=image.media_type, headers=headers)

    @router.get("/runs/{run_id}/live")
    async def run_live(
        run_id: UUID,
        after: Annotated[int, Query(ge=0)] = 0,
        agent: str | None = None,
        shown: Annotated[int, Query(ge=0)] = 0,
    ) -> Response:
        return await _live(store, run_id, after, agent, shown)

    @router.post("/runs/{run_id}/cancel")
    async def cancel(run_id: UUID) -> Response:
        await existing_run(store, run_id)
        if not await store.request_cancel(run_id):
            return HTMLResponse(
                "run has already finished",
                status_code=status.HTTP_409_CONFLICT,
                headers=_REFRESH,
            )
        return HTMLResponse("", headers=_REFRESH)

    return router
