"""Response and request bodies of the public API, and how they are read from the store."""

from collections.abc import Set
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from fledge.control.store import (
    CallStatus,
    EventKind,
    EvidenceRow,
    InboxItem,
    RunRow,
    RunStatus,
    Store,
)
from fledge.core import PullRequestState
from fledge.engine import CallKind


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    external_id: str
    workflow: str
    title: str
    body: str
    url: str | None
    repo_url: str
    ref: str | None
    source_kind: str
    source_label: str
    status: RunStatus
    cancel_requested: bool
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    merged_at: datetime | None
    cost_usd: Decimal | None
    """None when the run has no usage with a cost."""


class CallOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    branch: str = ""
    """Which branch of the run made the call. Empty unless `parallel` did."""
    stage: str = ""
    """The workflow's named stage the call was made in. Empty outside any."""
    position: int
    kind: CallKind
    name: str
    function: str
    args: dict[str, JsonValue]
    status: CallStatus
    result: JsonValue
    error: str | None
    started_at: datetime
    finished_at: datetime | None


class InboxItemOut(BaseModel):
    id: UUID
    handle: str
    author: str
    body: str
    created_at: datetime
    delivered: bool
    delivered_at: datetime | None


class PullRequestOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    url: str
    state: PullRequestState


class EvidenceOut(BaseModel):
    """One version of some evidence."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: int
    call_id: UUID
    name: str
    value: JsonValue
    value_schema: dict[str, JsonValue] = Field(alias="schema")
    """JSON Schema of the type the value was collected as."""
    commit: str | None
    recorded_at: datetime
    outdated: bool = False
    """Whether a pull request it is posted to is now at another commit."""


class RunDetail(BaseModel):
    run: RunOut
    pull_requests: list[PullRequestOut]
    calls: list[CallOut]
    inbox: list[InboxItemOut]
    evidence: list[EvidenceOut]
    """Oldest first."""


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    call_id: UUID | None
    at: datetime
    kind: EventKind
    message: str


def inbox_item_out(guidance: InboxItem) -> InboxItemOut:
    return InboxItemOut(
        id=guidance.id,
        handle=guidance.handle,
        author=guidance.author,
        body=guidance.body,
        created_at=guidance.created_at,
        delivered=guidance.delivered_at is not None,
        delivered_at=guidance.delivered_at,
    )


def _evidence(row: EvidenceRow, heads: Set[str]) -> EvidenceOut:
    """`heads` are the latest commits of the pull requests it is posted to."""
    out = EvidenceOut.model_validate(row)
    known = row.commit is not None and bool(heads)
    return out.model_copy(update={"outdated": known and row.commit not in heads})


async def run_detail(store: Store, run_id: UUID) -> RunDetail:
    run = await store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    # Branches of a run make calls at the same time, so the calls are listed
    # in the order they started. Within a branch that is the call order.
    journal = sorted(await store.list_journal(run_id), key=lambda c: c.started_at)
    heads = await store.list_posted_heads(run_id)
    return RunDetail(
        run=RunOut.model_validate(run),
        pull_requests=[
            PullRequestOut.model_validate(pr)
            for pr in await store.list_pull_requests(run_id)
        ],
        calls=[CallOut.model_validate(c) for c in journal],
        inbox=[inbox_item_out(g) for g in await store.list_inbox(run_id)],
        evidence=[
            _evidence(row, heads.get(row.name, set()))
            for row in await store.list_evidence(run_id)
        ],
    )


async def existing_run(store: Store, run_id: UUID) -> RunRow:
    run = await store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    return run
