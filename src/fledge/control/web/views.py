"""HTML for the web view, built with htpy and made live with htmx.

Styles live in static/fledge.css.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal, get_args
from urllib.parse import urlencode
from uuid import UUID

from htpy import (
    Element,
    Node,
    a,
    body,
    button,
    dd,
    details,
    div,
    dl,
    dt,
    form,
    fragment,
    h1,
    h2,
    head,
    header,
    html,
    img,
    label,
    li,
    link,
    main,
    meta,
    nav,
    ol,
    option,
    p,
    script,
    section,
    select,
    span,
    summary,
    table,
    tbody,
    td,
    th,
    thead,
    title,
    tr,
    ul,
)
from htpy import input as input_
from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from fledge import engine
from fledge.agents import AgentRef, Review, TurnOutput, run_turn
from fledge.control.store import CallStatus, RunStatus
from fledge.control.web import run_metrics
from fledge.control.web.schemas import (
    CallOut,
    EventOut,
    EvidenceOut,
    InboxItemOut,
    PullRequestOut,
    RunDetail,
    RunOut,
)
from fledge.control.web.workflow_metrics import WINDOW_LABEL, WorkflowMetrics, tiles
from fledge.evidence import Fields, Items, Outline, Pictures, Tag, Text, outline

HTMX_URL = "https://unpkg.com/htmx.org@2.0.11/dist/htmx.min.js"
HTMX_INTEGRITY = (
    "sha384-2OatzQy1H+Zd/IIrjr1TcuDGqLXeHhbooAyJY1KdQMKnr4LZ22k31GBLdYKHmVjg"
)

# By default htmx ignores the body of 4xx responses. Swapping them lets the
# page routes answer a refused action with a 4xx whose body is the message to show.
_HTMX_CONFIG = json.dumps(
    {
        "responseHandling": [
            {"code": "204", "swap": False},
            {"code": "[23]..", "swap": True},
            {"code": "[45]..", "swap": True, "error": True},
        ]
    }
)

# Cancel responses send this event so the run status refreshes at once instead
# of on the next poll.
REFRESH_EVENT = "refresh"

DOCS_URL = "https://fledge-factory.github.io/fledge/"

# Runs listed per workflow card on the home page, and in progress on a
# workflow's page, before the rest are behind a link.
_CARD_RUNS = 5
_ACTIVE_SHOWN = 10

type _Section = Literal["workflows", "runs", "metrics"] | None

_POLL_SECONDS = 2
_ACTIVE_STATUSES = ("pending", "running")

_RUN_TURN = engine.ref(run_turn.fn)
_REVIEW = TypeAdapter(Review)
_REVIEW_SCHEMA = _REVIEW.json_schema()
_TURN_OUTPUT = TypeAdapter(TurnOutput)


class _TurnArgs(BaseModel):
    """The arguments `run_turn` is recorded with, as far as the page uses them."""

    agent: AgentRef
    prompt: str
    output_schema: dict[str, JsonValue] | None = Field(alias="schema")


@dataclass(frozen=True)
class AgentTurn:
    """A `run_turn` call, read back from the journal for display."""

    call: CallOut
    agent: str
    harness: str
    prompt: str
    output: TurnOutput | None
    review: Review | None


def agent_turns(calls: Sequence[CallOut]) -> list[AgentTurn]:
    turns = []
    for call in calls:
        if call.function != _RUN_TURN:
            continue
        args = _TurnArgs.model_validate(call.args)
        output = (
            None if call.result is None else _TURN_OUTPUT.validate_python(call.result)
        )
        review = None
        if (
            output is not None
            and output.structured is not None
            and args.output_schema == _REVIEW_SCHEMA
        ):
            review = _REVIEW.validate_python(output.structured)
        turns.append(
            AgentTurn(
                call=call,
                agent=args.agent.name,
                harness=args.agent.harness_type.rpartition(":")[2],
                prompt=args.prompt,
                output=output,
                review=review,
            )
        )
    return turns


def default_agent(turns: Sequence[AgentTurn]) -> str | None:
    """The agent a run page opens on: the one running, else the latest."""
    for turn in reversed(turns):
        if turn.call.status == "running":
            return turn.agent
    return turns[-1].agent if turns else None


def _result_text(result: JsonValue) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _is_web_url(value: str) -> bool:
    return value.lower().startswith(("http://", "https://"))


def _link_or_text(value: JsonValue) -> Node:
    if isinstance(value, str) and _is_web_url(value):
        return a(href=value)[value]
    return _result_text(value)


def _source(run: RunOut) -> Element:
    """Where the run's work came from: the trigger's label, the item's ref and a link."""
    parts = [span(".source-kind")[run.source_label]]
    if run.ref is not None:
        parts.append(span(".source-ref", title=run.ref)[run.ref])
    # Triggers are operator code, so a URL with another scheme is shown as
    # nothing rather than trusted as a link.
    if run.url is not None and _is_web_url(run.url):
        return a(".source", href=run.url)[parts]
    return span(".source")[parts]


def _pull_requests(pulls: Sequence[PullRequestOut], *, oob: bool) -> Element:
    """Keyed by id so the live poll can replace it as pull requests appear."""
    links = [
        a(".source", href=pr.url)[
            span(".source-kind")["PR"],
            span(".source-ref", title=pr.url)["#" + pr.url.rsplit("/", 1)[-1]],
            span(f".pill.pill-{pr.state}")[pr.state],
        ]
        # Same trust rule as `_source`: only web URLs become links.
        for pr in pulls
        if _is_web_url(pr.url)
    ]
    return span("#pull-requests", hx_swap_oob="true" if oob else None)[links]


def _full_time(value: datetime) -> str:
    return value.isoformat(sep=" ", timespec="seconds")


def _time(value: datetime | None) -> Node:
    """A short timestamp for tables, with the full one on hover."""
    if value is None:
        return "-"
    return span(title=_full_time(value))[value.strftime("%m-%d %H:%M:%S")]


def _duration(start: datetime | None, end: datetime | None) -> str:
    if start is None or end is None:
        return "-"
    minutes, seconds = divmod(int((end - start).total_seconds()), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _cost(cost_usd: Decimal | None) -> str:
    return "\N{EM DASH}" if cost_usd is None else f"${cost_usd:.2f}"


def _call_ref(call: CallOut) -> str:
    """`#3` for a call of the workflow function, `#1.0/3` for one in a branch."""
    return f"#{call.branch}/{call.position}" if call.branch else f"#{call.position}"


def _pill(status: RunStatus | CallStatus) -> Element:
    return span(f".pill.pill-{status}")[status]


def _nav_link(href: str, label: str, *, current: bool) -> Element:
    return a(href=href, aria_current="page" if current else None)[label]


def _page(page_title: str, content: Node, *, section: _Section = None) -> Element:
    return html(lang="en")[
        head[
            meta(charset="utf-8"),
            meta(name="viewport", content="width=device-width, initial-scale=1"),
            meta(name="htmx-config", content=_HTMX_CONFIG),
            title[page_title],
            link(rel="stylesheet", href="/static/fledge.css"),
            script(src=HTMX_URL, integrity=HTMX_INTEGRITY, crossorigin="anonymous"),
        ],
        body[
            header(".topbar")[
                div[
                    a(".brand", href="/")[
                        img(src="/static/logo.svg", alt=""), "fledge"
                    ],
                    nav(".topnav", aria_label="Main")[
                        _nav_link("/", "Workflows", current=section == "workflows"),
                        _nav_link("/runs", "All runs", current=section == "runs"),
                        _nav_link("/metrics", "Metrics", current=section == "metrics"),
                        a(href=DOCS_URL)["Docs"],
                    ],
                ]
            ],
            main[content],
        ],
    ]


@dataclass(frozen=True)
class RunItem:
    run: RunOut
    call: CallOut | None
    """The run's running call, if it has one."""


@dataclass(frozen=True)
class RunList:
    """One page of runs, and the runs to page from to reach its neighbours."""

    items: Sequence[RunItem]
    total: int
    newer: UUID | None
    older: UUID | None


def _step(item: RunItem) -> str:
    if item.run.status == "pending":
        return "not started"
    if item.call is None:
        return ""
    if item.call.kind == "wait":
        return f"waiting on {item.call.name}"
    return item.call.name


def _run_link(run: RunOut) -> Element:
    return a(".ellip", href=f"/runs/{run.id}", title=run.title)[run.title]


def _active_counts(items: Sequence[RunItem]) -> str:
    running = sum(item.run.status == "running" for item in items)
    queued = len(items) - running
    parts = [f"{running} running"] if running else []
    if queued:
        parts.append(f"{queued} queued")
    return " · ".join(parts)


def _workflow_card(name: str, items: Sequence[RunItem]) -> Element:
    href = f"/workflows/{name}"
    hidden = len(items) - _CARD_RUNS
    return section(".card.flush.workflow-card")[
        a(".workflow-head", href=href)[h2(".mono")[name], span[_active_counts(items)]],
        ul(".run-rows")[
            (
                li[
                    _pill(item.run.status),
                    _run_link(item.run),
                    span(".mono.muted.nowrap")[_step(item)],
                ]
                for item in items[:_CARD_RUNS]
            )
        ],
        hidden > 0 and a(".more", href=href)[f"{hidden} more in {name}"],
    ]


def workflows_page(
    active: Sequence[RunItem],
    last_run: Mapping[str, datetime],
    triggers: Mapping[str, str],
    load_errors: Mapping[str, str],
) -> Element:
    by_workflow: dict[str, list[RunItem]] = {name: [] for name in last_run}
    for name in triggers:
        by_workflow.setdefault(name, [])
    for item in active:
        by_workflow.setdefault(item.run.workflow, []).append(item)
    busy = sorted(
        (name for name, items in by_workflow.items() if items),
        key=lambda name: (-len(by_workflow[name]), name),
    )
    idle = sorted(name for name, items in by_workflow.items() if not items)
    return _page(
        "fledge",
        [
            h1["Workflows"],
            load_errors
            and [
                h2["Failed to load"],
                ul(".card.flush.idle-list")[
                    (
                        li[span(".mono")[name], span(".muted")[reason]]
                        for name, reason in sorted(load_errors.items())
                    )
                ],
            ],
            not last_run
            and p(".muted")["No runs yet. Runs appear here when a trigger starts one."],
            busy
            and [
                h2["In progress"],
                div(".workflow-grid")[
                    (_workflow_card(name, by_workflow[name]) for name in busy)
                ],
            ],
            idle
            and [
                h2["Nothing running"],
                ul(".card.flush.idle-list")[
                    (
                        li[
                            a(href=f"/workflows/{name}")[
                                span(".mono")[name],
                                span(".muted")[
                                    "last run ",
                                    _time(last_run[name]),
                                ]
                                if name in last_run
                                else span(".muted")["no runs yet"],
                                name in triggers and span(".muted")[triggers[name]],
                            ]
                        ]
                        for name in idle
                    )
                ],
            ],
        ],
        section="workflows",
    )


def _pager(runs: RunList, path: str, query: Mapping[str, str]) -> Element:
    def link(label: str, key: str, cursor: UUID | None) -> Element:
        if cursor is None:
            return span(".page-link", aria_disabled="true")[label]
        params = urlencode({**query, key: str(cursor)})
        return a(".page-link", href=f"{path}?{params}")[label]

    noun = "run" if runs.total == 1 else "runs"
    return div(".pager")[
        span(".mono")[f"{runs.total} {noun}"],
        span(".pager-links")[
            link("Newer", "after", runs.newer), link("Older", "before", runs.older)
        ],
    ]


def workflow_page(
    name: str,
    active: Sequence[RunItem],
    *,
    show_all: bool,
    finished: RunList,
    metrics: WorkflowMetrics,
) -> Element:
    shown = active if show_all else active[:_ACTIVE_SHOWN]
    path = f"/workflows/{name}"
    merges = metrics.merged > 0
    return _page(
        f"{name} · fledge",
        [
            nav(".breadcrumb.mono", aria_label="Breadcrumb")[
                a(href="/")["Workflows"], f" / {name}"
            ],
            h1(".workflow-title")[name],
            h2[WINDOW_LABEL],
            tiles(metrics),
            h2["In progress ", span(".muted")[str(len(active))]],
            div(".card.flush")[
                table(".run-table")[
                    thead[
                        tr[
                            th["Status"],
                            th["Run"],
                            th["Current step"],
                            th["Cost"],
                            th["Started"],
                        ]
                    ],
                    tbody[
                        [
                            tr[
                                td[_pill(item.run.status)],
                                td(".title-cell")[
                                    _run_link(item.run), _source(item.run)
                                ],
                                td(".mono")[_step(item)],
                                td(".mono")[_cost(item.run.cost_usd)],
                                td(".mono")[_time(item.run.created_at)],
                            ]
                            for item in shown
                        ]
                        or tr[td(".muted", colspan="5")["No runs in progress."]]
                    ],
                ],
                len(shown) < len(active)
                and div(".pager")[
                    span[f"Showing {len(shown)} of {len(active)}"],
                    a(href=f"{path}?active=all")[f"Show all {len(active)}"],
                ],
            ],
            div(".section-head")[
                h2["Finished"],
                a(href=f"/runs?{urlencode({'workflow': name})}")[f"Search {name} runs"],
            ],
            div(".card.flush")[
                table(".run-table")[
                    thead[
                        tr[
                            th["Status"],
                            th["Run"],
                            th["Cost"],
                            merges and th["Time to merge"],
                            th["Finished"],
                            th["Duration"],
                        ]
                    ],
                    tbody[
                        [
                            tr[
                                td[_pill(item.run.status)],
                                td(".title-cell")[
                                    _run_link(item.run), _source(item.run)
                                ],
                                td(".mono")[_cost(item.run.cost_usd)],
                                merges
                                and td(".mono")[
                                    _duration(item.run.created_at, item.run.merged_at)
                                    if item.run.merged_at is not None
                                    else "\N{EM DASH}"
                                ],
                                td(".mono")[_time(item.run.finished_at)],
                                td(".mono")[
                                    _duration(item.run.started_at, item.run.finished_at)
                                ],
                            ]
                            for item in finished.items
                        ]
                        or tr[
                            td(".muted", colspan="6" if merges else "5")[
                                "No finished runs yet."
                            ]
                        ]
                    ],
                ],
                _pager(finished, path, {}),
            ],
        ],
        section="workflows",
    )


def runs_page(
    workflows: Sequence[str],
    search: Mapping[str, str],
    runs: RunList,
) -> Element:
    """`search` holds the filters as query parameters: q, workflow and status."""
    filtered = any(search.values())
    return _page(
        "All runs · fledge",
        [
            h1["All runs"],
            form(".filters", action="/runs", method="get")[
                label[
                    span(".label")["Search"],
                    input_(
                        type="search",
                        name="q",
                        value=search.get("q", ""),
                        placeholder="Title or ticket",
                    ),
                ],
                label[
                    span(".label")["Workflow"],
                    select(name="workflow")[
                        option(value="")["All workflows"],
                        (
                            option(value=name, selected=name == search.get("workflow"))[
                                name
                            ]
                            for name in workflows
                        ),
                    ],
                ],
                label[
                    span(".label")["Status"],
                    select(name="status")[
                        option(value="")["Any status"],
                        (
                            option(value=value, selected=value == search.get("status"))[
                                value
                            ]
                            for value in get_args(RunStatus)
                        ),
                    ],
                ],
                button(type="submit")["Filter"],
                filtered and a(".clear", href="/runs")["Clear"],
            ],
            div(".card.flush")[
                table(".run-table")[
                    thead[
                        tr[
                            th["Status"],
                            th["Run"],
                            th["Workflow"],
                            th["Current step"],
                            th["Started"],
                            th["Duration"],
                        ]
                    ],
                    tbody[
                        [
                            tr[
                                td[_pill(item.run.status)],
                                td(".title-cell")[
                                    _run_link(item.run), _source(item.run)
                                ],
                                td(".mono")[item.run.workflow],
                                td(".mono")[_step(item)],
                                td(".mono")[_time(item.run.created_at)],
                                td(".mono")[
                                    _duration(item.run.started_at, item.run.finished_at)
                                ],
                            ]
                            for item in runs.items
                        ]
                        or tr[
                            td(".muted", colspan="6")[
                                "No runs match." if filtered else "No runs yet."
                            ]
                        ]
                    ],
                ],
                _pager(runs, "/runs", search),
            ],
        ],
        section="runs",
    )


@dataclass(frozen=True)
class _View:
    """Where the page is: the run, the agent it shows and what it has rendered."""

    run_id: UUID
    agent: str | None
    cursor: int
    shown_turns: int

    def agent_href(self, agent: str) -> str:
        return f"/runs/{self.run_id}?{urlencode({'agent': agent})}"

    def live_href(self) -> str:
        query: dict[str, str | int] = {"after": self.cursor}
        if self.agent is not None:
            query |= {"agent": self.agent, "shown": self.shown_turns}
        return f"/runs/{self.run_id}/live?{urlencode(query)}"


def _run_status(run: RunOut, view: _View) -> Element:
    """The part of the run page that polls for changes while the run is active.

    Each response replaces this element, carrying the event cursor and the
    count of turns shown forward, and dropping the timer once the run has
    finished.
    """
    active = run.status in _ACTIVE_STATUSES
    trigger = f"{REFRESH_EVENT} from:body"
    if active:
        trigger = f"every {_POLL_SECONDS}s, {trigger}"
    facts: dict[str, Node] = {
        "workflow": run.workflow,
        "created": _time(run.created_at),
        "started": _time(run.started_at),
        "finished": _time(run.finished_at),
        "duration": _duration(run.started_at, run.finished_at),
        "cost": _cost(run.cost_usd),
    }
    if run.merged_at is not None:
        facts["time to merge"] = _duration(run.created_at, run.merged_at)
    return div(
        "#run-status.card",
        hx_get=view.live_href(),
        hx_trigger=trigger,
        hx_swap="outerHTML",
        hx_sync="this:drop",
    )[
        dl(".facts")[
            div[
                dt["status"],
                dd[
                    span(f"#status.pill.pill-{run.status}")[run.status],
                    " ",
                    span(
                        "#cancel-requested.muted",
                        hidden=not (active and run.cancel_requested),
                    )["(cancel requested)"],
                ],
            ],
            (div[dt[label], dd(".mono")[value]] for label, value in facts.items()),
            div[
                button(
                    class_="danger",
                    hx_post=f"/runs/{run.id}/cancel",
                    hx_target="#cancel-message",
                    # Without this it inherits outerHTML from #run-status and
                    # the empty success response would delete the message.
                    hx_swap="innerHTML",
                    id="cancel",
                    type="button",
                    hidden=not active,
                )["Cancel run"],
            ],
        ],
        p("#run-error.error")[run.error or ""],
    ]


def _badge(turn: AgentTurn) -> Element:
    if turn.review is not None and turn.call.status == "succeeded":
        if turn.review.approved:
            return span(".pill.pill-approved")["approved"]
        return span(".pill.pill-changes")["changes"]
    return _pill(turn.call.status)


def _agent_list(turns: Sequence[AgentTurn], view: _View, *, oob: bool) -> Element:
    by_agent: dict[str, list[AgentTurn]] = {}
    for turn in turns:
        by_agent.setdefault(turn.agent, []).append(turn)
    items = [
        li[
            a(
                href=view.agent_href(agent),
                aria_current="page" if agent == view.agent else False,
            )[
                span(".agent-name")[agent],
                _badge(own[-1]),
                span(".agent-calls.muted")[
                    own[0].harness,
                    " · ",
                    ", ".join(_call_ref(t.call) for t in own),
                ],
            ]
        ]
        for agent, own in by_agent.items()
    ]
    return ul("#agents.agents", hx_swap_oob="true" if oob else False)[
        items or li(".muted")["No agents yet."]
    ]


def _turn_meta(turn: AgentTurn, *, oob: bool) -> Element:
    call = turn.call
    return span(
        f"#call-{call.id}-meta.turn-meta", hx_swap_oob="true" if oob else False
    )[
        _pill(call.status),
        " ",
        _time(call.started_at),
        " · ",
        _duration(call.started_at, call.finished_at),
    ]


def _turn_outcome(turn: AgentTurn, *, oob: bool) -> Element:
    call = turn.call
    content: list[Node] = []
    if call.status == "running":
        content.append(p(".muted.working")[f"Call {_call_ref(call)} is running"])
    if call.error:
        content.append(p(".error")[call.error])
    if turn.output is not None:
        content.append(
            div(".final")[
                span(".label")["Final message"],
                div(".bubble")[turn.output.message],
            ]
        )
    if turn.review is not None:
        verdict = "approved" if turn.review.approved else "changes"
        content.append(
            div(f".review.review-{verdict}")[
                span(".label")[
                    f"Review · approved: {str(turn.review.approved).lower()}"
                ],
                ul[(li[comment] for comment in turn.review.comments)],
            ]
        )
    return div(f"#call-{call.id}-outcome", hx_swap_oob="true" if oob else False)[
        content
    ]


def _activity_lines(events: Sequence[EventOut]) -> list[Element]:
    return [li(title=_full_time(event.at))[event.message] for event in events]


def _turn_block(turn: AgentTurn, events: Sequence[EventOut], *, open_: bool) -> Element:
    call = turn.call
    return details(f"#call-{call.id}.turn", open=open_)[
        summary[
            span(".mono")[f"Call {_call_ref(call)}"],
            _turn_meta(turn, oob=False),
        ],
        div(".prompt")[span(".label")["Prompt"], turn.prompt],
        ol(f"#call-{call.id}-activity.activity")[_activity_lines(events)],
        _turn_outcome(turn, oob=False),
    ]


def _agent_events(events: Sequence[EventOut], call_id: UUID) -> list[EventOut]:
    return [e for e in events if e.kind == "agent" and e.call_id == call_id]


def _thread(
    turns: Sequence[AgentTurn], events: Sequence[EventOut], view: _View
) -> Element:
    if view.agent is None:
        return section(".thread-pane.card")[
            p(".muted")["No agent has run yet. Its conversation appears here."]
        ]
    mine = [t for t in turns if t.agent == view.agent]
    return section(".thread-pane.card")[
        h2(".thread-head")[view.agent],
        div("#thread")[
            (
                _turn_block(
                    turn,
                    _agent_events(events, turn.call.id),
                    open_=index == len(mine) - 1,
                )
                for index, turn in enumerate(mine)
            )
        ],
    ]


def _calls_list(
    calls: Sequence[CallOut],
    view: _View,
    costs: Mapping[UUID, Decimal | None],
    *,
    oob: bool,
) -> Element:
    turns = {t.call.id: t for t in agent_turns(calls)}
    rows: list[Element] = []
    for stage_name, stage_calls in _by_stage(calls):
        if stage_name:
            rows.append(
                li(".call-stage")[
                    span(".mono")[stage_name],
                    _pill(_stage_status(stage_calls)),
                ]
            )
        rows.extend(
            _call_row(call, turns.get(call.id), view, costs) for call in stage_calls
        )
    return ol("#calls.calls", hx_swap_oob="true" if oob else False)[
        rows or li(".muted")["No calls yet."]
    ]


def _by_stage(calls: Sequence[CallOut]) -> list[tuple[str, list[CallOut]]]:
    """Calls grouped by stage, in the order each stage first made a call."""
    groups: dict[str, list[CallOut]] = {}
    for call in calls:
        groups.setdefault(call.stage, []).append(call)
    return list(groups.items())


def _stage_status(calls: Sequence[CallOut]) -> CallStatus:
    statuses = {call.status for call in calls}
    if "failed" in statuses:
        return "failed"
    if "running" in statuses:
        return "running"
    return "succeeded"


def _call_row(
    call: CallOut,
    turn: AgentTurn | None,
    view: _View,
    costs: Mapping[UUID, Decimal | None],
) -> Element:
    name: Node = (
        call.name if turn is None else a(href=view.agent_href(turn.agent))[call.name]
    )
    return li[
        span(".mono.muted")[_call_ref(call)],
        span(".mono.call-name")[name],
        span(".call-status")[
            _pill(call.status) if turn is None else _badge(turn),
            " ",
            span(".mono.muted")[_duration(call.started_at, call.finished_at)],
            (
                [" ", span(".mono.call-cost")[_cost(costs[call.id])]]
                if call.id in costs
                else None
            ),
        ],
        (
            div(".call-result.mono")[_link_or_text(call.result)]
            if turn is None and call.result is not None
            else None
        ),
        div(".error")[call.error] if call.error else None,
    ]


def _inbox_list(guidance: Sequence[InboxItemOut], *, oob: bool) -> Element:
    if not guidance:
        return p("#inbox.muted", hx_swap_oob="true" if oob else False)[
            "Comments on the issue reach the agents as guidance."
        ]
    return ul("#inbox", hx_swap_oob="true" if oob else False)[
        (
            li[
                span(".mono.muted")[f"{item.author}/{item.handle}"],
                " ",
                item.body,
                " ",
                span(".muted")["delivered" if item.delivered else "not delivered"],
            ]
            for item in guidance
        )
    ]


def _outline(node: Outline, run_id: UUID) -> Node:
    match node:
        case Tag(text):
            return span(".tag")[text]
        case Text(text):
            return span(".text")[text]
        case Pictures(ids):
            return [_picture(run_id, image_id) for image_id in ids] or "none"
        case Items(items):
            listed = (li[_outline(item, run_id)] for item in items)
            return ul[listed] if items else "none"
        case Fields():
            return _object(node, run_id)


def _picture(run_id: UUID, image_id: str) -> Element:
    source = f"/runs/{run_id}/images/{image_id}"
    return a(".picture", href=source)[img(src=source, alt="Recorded image")]


def _object(node: Fields, run_id: UUID) -> Node:
    captioned = node.captioned()
    if captioned is not None:
        text, pictures = captioned
        shown = [_outline(one, run_id) for one in pictures if one.ids]
        return [_outline(text, run_id), div[shown] if shown else None]
    tagged = node.tagged_text()
    if tagged is not None:
        tag, text = tagged
        return [_outline(tag, run_id), " ", _outline(text, run_id)]
    return _fields(node.fields, run_id)


def _fields(fields: Sequence[tuple[str, Outline]], run_id: UUID) -> Element:
    return dl(".evidence-fields")[
        ([dt[name], dd[_outline(value, run_id)]] for name, value in fields)
    ]


def _evidence_value(version: EvidenceOut, run_id: UUID) -> Node:
    laid_out = outline(version.value, version.value_schema)
    if isinstance(laid_out, Fields) and laid_out.captioned() is None:
        return _fields(laid_out.fields, run_id)
    return div(".evidence-text")[_outline(laid_out, run_id)]


def _evidence_source(version: EvidenceOut, calls: Mapping[UUID, CallOut]) -> Element:
    call = calls[version.call_id]
    return span(".mono.muted")[
        f"call {_call_ref(call)}, {call.name}",
        f" · {version.commit[:7]}" if version.commit is not None else None,
        " · ",
        _time(version.recorded_at),
    ]


def _evidence_panel(detail: RunDetail, *, oob: bool) -> Element:
    """The newest version of each name, with the versions before it folded away."""
    run_id = detail.run.id
    by_id = {call.id: call for call in detail.calls}
    by_name: dict[str, list[EvidenceOut]] = {}
    for version in detail.evidence:
        by_name.setdefault(version.name, []).insert(0, version)
    return div("#evidence", hx_swap_oob="true" if oob else False)[
        h2["Evidence"] if by_name else None,
        (
            section(".card.flush.evidence")[
                div(".evidence-head")[
                    span(".evidence-name")[
                        name,
                        span(".tag.outdated")["outdated"] if newest.outdated else None,
                    ],
                    _evidence_source(newest, by_id),
                ],
                _evidence_value(newest, run_id),
                (
                    # A version never changes, so the page keeps the element it
                    # has, and with it whether a reader opened it.
                    details(f"#evidence-{version.id}", hx_preserve=True)[
                        summary["Earlier: ", _evidence_source(version, by_id)],
                        _evidence_value(version, run_id),
                    ]
                    for version in earlier
                ),
            ]
            for name, (newest, *earlier) in by_name.items()
        ),
    ]


def _event_lines(events: Sequence[EventOut]) -> list[Element]:
    """Run events other than agent output, which belongs in the agent threads."""
    return [
        div[f"{_full_time(event.at)} [{event.kind}] {event.message}"]
        for event in events
        if event.kind != "agent"
    ]


def _cursor(events: Sequence[EventOut], after: int) -> int:
    return events[-1].id if events else after


def run_page(
    detail: RunDetail,
    events: Sequence[EventOut],
    agent: str | None,
    metrics: run_metrics.RunMetrics,
) -> Element:
    """The run page, showing `agent`'s conversation, or the default agent's."""
    run = detail.run
    turns = agent_turns(detail.calls)
    names = {t.agent for t in turns}
    shown = agent if agent in names else default_agent(turns)
    view = _View(
        run.id,
        shown,
        _cursor(events, 0),
        sum(1 for t in turns if t.agent == shown),
    )
    return _page(
        f"{run.title} - fledge",
        [
            nav(".breadcrumb.mono", aria_label="Breadcrumb")[
                a(href="/")["Workflows"],
                " / ",
                a(href=f"/workflows/{run.workflow}")[run.workflow],
                f" / {run.title}",
            ],
            h1[run.title],
            p(".run-source")[
                _source(run), _pull_requests(detail.pull_requests, oob=False)
            ],
            _run_status(run, view),
            p("#cancel-message.error"),
            run_metrics.breakdown(detail.calls, metrics),
            _evidence_panel(detail, oob=False),
            div(".run-grid")[
                nav(".agents-pane.card.flush", aria_label="Agents")[
                    h2["Agents"], _agent_list(turns, view, oob=False)
                ],
                _thread(turns, events, view),
                div(".side-pane")[
                    section[
                        h2["Calls"],
                        div(".card.flush")[
                            _calls_list(
                                detail.calls,
                                view,
                                run_metrics.call_costs(metrics.usage),
                                oob=False,
                            )
                        ],
                    ],
                    section[
                        h2["Inbox"],
                        div(".card")[_inbox_list(detail.inbox, oob=False)],
                    ],
                    section[
                        h2["Events"],
                        div("#events.card.log")[_event_lines(events)],
                    ],
                ],
            ],
        ],
    )


def run_live(  # noqa: PLR0913 - one argument per thing the poll carries
    detail: RunDetail,
    events: Sequence[EventOut],
    after: int,
    agent: str | None,
    shown_turns: int,
    *,
    metrics: run_metrics.RunMetrics,
) -> Node:
    """What the polling element receives: itself, plus out-of-band updates.

    Turns of `agent` already on the page get their new activity appended and
    their status and outcome replaced; turns past `shown_turns` are added.
    """
    turns = agent_turns(detail.calls)
    mine = [t for t in turns if t.agent == agent]
    view = _View(detail.run.id, agent, _cursor(events, after), len(mine))
    updates: list[Node] = []
    for turn in mine[:shown_turns]:
        new_lines = _activity_lines(_agent_events(events, turn.call.id))
        if new_lines:
            updates.append(
                ol(hx_swap_oob=f"beforeend:#call-{turn.call.id}-activity")[new_lines]
            )
        updates.append(_turn_meta(turn, oob=True))
        updates.append(_turn_outcome(turn, oob=True))
    added = [
        _turn_block(turn, _agent_events(events, turn.call.id), open_=True)
        for turn in mine[shown_turns:]
    ]
    if added:
        updates.append(div(hx_swap_oob="beforeend:#thread")[added])
    return fragment[
        _run_status(detail.run, view),
        _pull_requests(detail.pull_requests, oob=True),
        _agent_list(turns, view, oob=True),
        run_metrics.live(detail.calls, metrics),
        _calls_list(
            detail.calls, view, run_metrics.call_costs(metrics.usage), oob=True
        ),
        _inbox_list(detail.inbox, oob=True),
        _evidence_panel(detail, oob=True),
        div(hx_swap_oob="beforeend:#events")[_event_lines(events)],
        updates,
    ]
