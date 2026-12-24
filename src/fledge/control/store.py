"""Postgres persistence for runs, their calls, events, inbox and workflow snapshots."""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import date, datetime, timedelta
from decimal import Decimal
from types import TracebackType
from typing import TYPE_CHECKING, Literal, Self
from uuid import UUID

from psycopg import sql
from psycopg.rows import class_row
from psycopg.types.json import Json, Jsonb
from psycopg_pool import AsyncConnectionPool
from pydantic import JsonValue, TypeAdapter

from fledge import handles
from fledge.control.web.workflow_metrics import WorkflowMetrics
from fledge.core import PullRequestState, WorkItem
from fledge.engine import CallKind
from fledge.harnesses import Usage
from fledge.tools import RecordedEvidence
from fledge.triggers import Source

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

RunStatus = Literal["pending", "running", "succeeded", "failed", "cancelled"]
TerminalRunStatus = Literal["succeeded", "failed", "cancelled"]
CallStatus = Literal["running", "succeeded", "failed", "cancelled"]
TerminalCallStatus = Literal["succeeded", "failed", "cancelled"]
EventKind = Literal["log", "agent", "state", "tool"]


@dataclass(frozen=True)
class WorkflowRef:
    """What a new run records about the workflow it runs."""

    name: str
    snapshot_hash: str


@dataclass(frozen=True)
class RunRow:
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
    snapshot_hash: str
    merged_at: datetime | None
    """When the run's pull request merged."""
    cost_usd: Decimal | None
    """What the run's agent turns cost in total. None when none reported a cost."""

    @property
    def work(self) -> WorkItem:
        return WorkItem(
            external_id=self.external_id,
            title=self.title,
            body=self.body,
            url=self.url,
            repo_url=self.repo_url,
            ref=self.ref,
        )


@dataclass(frozen=True)
class CallRow:
    """One call a workflow made: a row of the run's journal."""

    id: UUID
    run_id: UUID
    position: int
    """The call's position among the calls of its branch, from 0."""
    kind: CallKind
    name: str
    function: str
    """`module:qualname` of the step or wait function."""
    args: dict[str, JsonValue]
    status: CallStatus
    result: JsonValue
    error: str | None
    token_hash: str | None
    """Of the token a step's container authenticates with. None for a wait."""
    started_at: datetime
    finished_at: datetime | None
    branch: str = ""
    """Which branch of the run made the call: see `engine.PendingCall.branch`."""


@dataclass(frozen=True)
class Event:
    id: int
    run_id: UUID
    call_id: UUID | None
    at: datetime
    kind: EventKind
    message: str


@dataclass(frozen=True)
class UsageRow:
    """What one agent turn consumed."""

    id: UUID
    run_id: UUID
    call_id: UUID
    agent: str
    model: str | None
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    at: datetime


@dataclass(frozen=True)
class EvidenceRow:
    """One version of some evidence."""

    id: int
    run_id: UUID
    call_id: UUID
    name: str
    value: JsonValue
    schema: dict[str, JsonValue]
    """JSON Schema of the type the value was collected as."""
    commit: str | None
    """What was checked out when the agent that recorded it yielded.
    None until then, and for evidence that is about no repository."""
    recorded_at: datetime


@dataclass(frozen=True)
class ImageRow:
    media_type: str
    data: bytes


@dataclass(frozen=True)
class InboxItem:
    id: UUID
    run_id: UUID
    handle: str
    external_id: str
    author: str
    body: str
    created_at: datetime
    delivered_at: datetime | None

    @property
    def event(self) -> handles.Event:
        return handles.Event(self.handle, self.external_id, self.author, self.body)


@dataclass(frozen=True)
class RunSearch:
    """Filters for listing runs. The defaults match every run."""

    workflow: str | None = None
    statuses: Sequence[RunStatus] = ()
    """Any of these. Empty matches every status."""
    text: str = ""
    """Matched anywhere in the title or the external id, ignoring case."""


@dataclass(frozen=True)
class RunPage:
    runs: list[RunRow]
    total: int
    """How many runs match the search, across all pages."""
    newer: UUID | None
    """Pass as `after` to get the page of newer runs. None on the first page."""
    older: UUID | None
    """Pass as `before` to get the page of older runs. None on the last page."""


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _columns(row_type: "type[DataclassInstance]") -> sql.Composed:
    # class_row builds each dataclass from columns of the same names, so the
    # select list is derived from the fields to keep the two in step.
    return sql.SQL(", ").join(sql.Identifier(field.name) for field in fields(row_type))


@dataclass(frozen=True)
class PullRequestRow:
    run_id: UUID
    url: str
    state: PullRequestState
    created_at: datetime


# A run's cost is not a column of runs but the sum over its usage rows, which
# is NULL when none of them has a cost.
_RUN = sql.SQL(", ").join(
    sql.SQL("(SELECT sum(cost_usd) FROM usage WHERE run_id = runs.id) AS cost_usd")
    if field.name == "cost_usd"
    else sql.Identifier(field.name)
    for field in fields(RunRow)
)
_CALL = _columns(CallRow)
_EVENT = _columns(Event)
_INBOX = _columns(InboxItem)
_USAGE = _columns(UsageRow)
_EVIDENCE = _columns(EvidenceRow)
_PULL_REQUEST = _columns(PullRequestRow)
_FILES = TypeAdapter(dict[str, str])


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    """Use as `async with Store(url) as store:`, or call open() and close()."""

    def __init__(self, conninfo: str) -> None:
        self._pool = AsyncConnectionPool(conninfo, open=False)

    async def open(self) -> None:
        await self._pool.open(wait=True)

    async def close(self) -> None:
        await self._pool.close()

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def save_snapshot(self, snapshot_hash: str, files: Mapping[str, str]) -> None:
        """Store workflow source under its hash. A repeated hash is a no-op."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO workflow_snapshots (hash, files) VALUES (%s, %s) "
                "ON CONFLICT (hash) DO NOTHING",
                (snapshot_hash, Jsonb(dict(files))),
            )

    async def get_snapshot_files(self, snapshot_hash: str) -> dict[str, str]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT files FROM workflow_snapshots WHERE hash = %s",
                (snapshot_hash,),
            )
            row = await cur.fetchone()
        if row is None:
            raise LookupError(f"no workflow snapshot {snapshot_hash}")
        return _FILES.validate_python(row[0])

    async def create_run(
        self, workflow: WorkflowRef, source: Source, work: WorkItem
    ) -> RunRow | None:
        """Insert a pending run unless one exists for (workflow, external_id).

        Returns None when one already exists.
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(RunRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "INSERT INTO runs (workflow, snapshot_hash, source_kind, "
                    "source_label, external_id, title, body, url, repo_url, ref) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (workflow, external_id) DO NOTHING "
                    "RETURNING {}"
                ).format(_RUN),
                (
                    workflow.name,
                    workflow.snapshot_hash,
                    source.kind,
                    source.label,
                    work.external_id,
                    work.title,
                    work.body,
                    work.url,
                    work.repo_url,
                    work.ref,
                ),
            )
            return await cur.fetchone()

    async def get_run(self, run_id: UUID) -> RunRow | None:
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(RunRow)) as cur,
        ):
            await cur.execute(
                sql.SQL("SELECT {} FROM runs WHERE id = %s").format(_RUN), (run_id,)
            )
            return await cur.fetchone()

    async def list_runs(self, limit: int = 100) -> list[RunRow]:
        """Newest first."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(RunRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM runs ORDER BY created_at DESC, id DESC LIMIT %s"
                ).format(_RUN),
                (limit,),
            )
            return await cur.fetchall()

    async def list_runs_with_status(self, status: RunStatus) -> list[RunRow]:
        """Oldest first, so pending runs come out in the order they arrived."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(RunRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM runs WHERE status = %s ORDER BY created_at, id"
                ).format(_RUN),
                (status,),
            )
            return await cur.fetchall()

    async def list_active_runs(self) -> list[RunRow]:
        """Pending and running runs, oldest first."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(RunRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM runs WHERE status IN ('pending', 'running') "
                    "ORDER BY created_at, id"
                ).format(_RUN)
            )
            return await cur.fetchall()

    async def search_runs(
        self,
        search: RunSearch,
        *,
        before: UUID | None = None,
        after: UUID | None = None,
        limit: int,
    ) -> RunPage:
        """One page of matching runs, newest first.

        `before` pages to older runs than the given one, `after` to newer ones.
        Paging by a run rather than an offset keeps pages stable while new
        runs arrive.
        """
        conditions: list[sql.Composable] = [sql.SQL("TRUE")]
        params: list[str | list[str]] = []
        if search.workflow is not None:
            conditions.append(sql.SQL("workflow = %s"))
            params.append(search.workflow)
        if search.statuses:
            conditions.append(sql.SQL("status = ANY(%s)"))
            params.append(list(search.statuses))
        if search.text:
            conditions.append(sql.SQL("(title ILIKE %s OR external_id ILIKE %s)"))
            pattern = f"%{_escape_like(search.text)}%"
            params += [pattern, pattern]
        where = sql.SQL(" AND ").join(conditions)

        cursor = after if after is not None else before
        if cursor is not None:
            op = sql.SQL(">" if after is not None else "<")
            where = sql.SQL(
                "{} AND (created_at, id) {} (SELECT created_at, id FROM runs WHERE id = %s)"
            ).format(where, op)
        order = sql.SQL("ASC" if after is not None else "DESC")
        async with self._pool.connection() as conn:
            count_cur = await conn.execute(
                sql.SQL("SELECT count(*) FROM runs WHERE {}").format(
                    sql.SQL(" AND ").join(conditions)
                ),
                params,
            )
            total: int = _one(await count_cur.fetchone())[0]
            async with conn.cursor(row_factory=class_row(RunRow)) as cur:
                await cur.execute(
                    sql.SQL(
                        "SELECT {} FROM runs WHERE {} "
                        "ORDER BY created_at {}, id {} LIMIT %s"
                    ).format(_RUN, where, order, order),
                    [*params, *([cursor] if cursor is not None else []), limit + 1],
                )
                fetched = await cur.fetchall()
        runs = fetched[:limit]
        more = len(fetched) > limit
        if after is not None:
            runs.reverse()
            return RunPage(
                runs=runs,
                total=total,
                newer=runs[0].id if more else None,
                older=runs[-1].id if runs else None,
            )
        return RunPage(
            runs=runs,
            total=total,
            newer=runs[0].id if before is not None and runs else None,
            older=runs[-1].id if more else None,
        )

    async def workflow_metrics(self, workflow: str, since: datetime) -> WorkflowMetrics:
        """Totals over the workflow's runs created at or after `since`."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(WorkflowMetrics)) as cur,
        ):
            await cur.execute(
                "SELECT count(*) AS runs, "
                "count(*) FILTER (WHERE finished) AS finished, "
                "count(*) FILTER (WHERE status = 'succeeded') AS succeeded, "
                "count(merged_at) AS merged, "
                "count(cost_usd) AS costed, "
                "sum(cost_usd) AS spend, "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY merged_at - created_at) "
                "AS median_time_to_merge, "
                "percentile_cont(0.9) WITHIN GROUP (ORDER BY merged_at - created_at) "
                "AS p90_time_to_merge, "
                "percentile_cont(0.5) WITHIN GROUP (ORDER BY finished_at - started_at) "
                "FILTER (WHERE finished) AS median_duration, "
                "percentile_cont(0.9) WITHIN GROUP (ORDER BY finished_at - started_at) "
                "FILTER (WHERE finished) AS p90_duration "
                "FROM (SELECT status, created_at, started_at, finished_at, merged_at, "
                "status IN ('succeeded', 'failed', 'cancelled') AS finished, "
                "(SELECT sum(cost_usd) FROM usage WHERE run_id = runs.id) AS cost_usd "
                "FROM runs WHERE workflow = %s AND created_at >= %s) AS recent",
                (workflow, since),
            )
            return _one(await cur.fetchone())

    async def last_run_times(self) -> dict[str, datetime]:
        """When each workflow's newest run was created, by workflow name."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT workflow, max(created_at) FROM runs GROUP BY workflow"
            )
            rows: list[tuple[str, datetime]] = await cur.fetchall()
        return dict(rows)

    async def metrics_by_workflow(
        self, since: datetime
    ) -> list[tuple[str, int, int, Decimal | None, int, int, timedelta | None]]:
        """Totals over the runs created since then, for each workflow that has any.

        Each row is the workflow, its runs, how many finished, what they cost in
        all, how many have a known cost, how many merged a pull request and the
        median time from a run's creation to its merge.
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT r.workflow, count(*), count(r.finished_at), "
                "sum(c.cost_usd), count(c.cost_usd), count(r.merged_at), "
                "percentile_cont(0.5) WITHIN GROUP "
                "(ORDER BY r.merged_at - r.created_at) "
                "FROM runs r LEFT JOIN ("
                "SELECT run_id, sum(cost_usd) AS cost_usd FROM usage GROUP BY run_id"
                ") c ON c.run_id = r.id "
                "WHERE r.created_at >= %s GROUP BY r.workflow ORDER BY r.workflow",
                (since,),
            )
            return await cur.fetchall()

    async def daily_spend(self, since: datetime) -> list[tuple[date, str, Decimal]]:
        """What each workflow's turns since then cost on each UTC day they ran."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT (u.at AT TIME ZONE 'UTC')::date AS day, r.workflow, "
                "sum(u.cost_usd) FROM usage u JOIN runs r ON r.id = u.run_id "
                "WHERE u.at >= %s AND u.cost_usd IS NOT NULL "
                "GROUP BY day, r.workflow ORDER BY day, r.workflow",
                (since,),
            )
            return await cur.fetchall()

    async def running_calls(self, run_ids: Sequence[UUID]) -> dict[UUID, CallRow]:
        """Each run's most recently started running call, for runs that have one."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(CallRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT DISTINCT ON (run_id) {} FROM calls "
                    "WHERE run_id = ANY(%s) AND status = 'running' "
                    "ORDER BY run_id, started_at DESC, branch, position DESC"
                ).format(_CALL),
                (list(run_ids),),
            )
            return {call.run_id: call for call in await cur.fetchall()}

    async def mark_run_running(self, run_id: UUID) -> bool:
        """Move a pending run to running. False if it was not pending."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE runs SET status = 'running', started_at = now() "
                "WHERE id = %s AND status = 'pending'",
                (run_id,),
            )
            return cur.rowcount == 1

    async def finish_run(
        self, run_id: UUID, status: TerminalRunStatus, error: str | None = None
    ) -> bool:
        """Give a pending or running run its final status. False if it had one."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE runs SET status = %s, error = %s, finished_at = now() "
                "WHERE id = %s AND status IN ('pending', 'running')",
                (status, error, run_id),
            )
            return cur.rowcount == 1

    async def request_cancel(self, run_id: UUID) -> bool:
        """Flag a pending or running run for cancel. False if it already finished."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE runs SET cancel_requested = true "
                "WHERE id = %s AND status IN ('pending', 'running')",
                (run_id,),
            )
            return cur.rowcount == 1

    async def create_call(  # noqa: PLR0913 - one argument per column
        self,
        run_id: UUID,
        position: int,
        kind: CallKind,
        name: str,
        *,
        function: str,
        args: dict[str, JsonValue],
        token_hash: str | None = None,
        branch: str = "",
    ) -> CallRow:
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(CallRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "INSERT INTO calls "
                    "(run_id, branch, position, kind, name, function, args, token_hash) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING {}"
                ).format(_CALL),
                (
                    run_id,
                    branch,
                    position,
                    kind,
                    name,
                    function,
                    Jsonb(args),
                    token_hash,
                ),
            )
            return _one(await cur.fetchone())

    async def get_call(self, call_id: UUID) -> CallRow | None:
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(CallRow)) as cur,
        ):
            await cur.execute(
                sql.SQL("SELECT {} FROM calls WHERE id = %s").format(_CALL),
                (call_id,),
            )
            return await cur.fetchone()

    async def list_journal(self, run_id: UUID) -> list[CallRow]:
        """By branch, and in call order within a branch."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(CallRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM calls WHERE run_id = %s ORDER BY branch, position"
                ).format(_CALL),
                (run_id,),
            )
            return await cur.fetchall()

    async def finish_call(
        self,
        call_id: UUID,
        status: TerminalCallStatus,
        result: JsonValue = None,
        error: str | None = None,
        finished_at: datetime | None = None,
    ) -> bool:
        """Record the call's outcome if it is still running.

        `finished_at` is now unless given.

        False means an outcome was already recorded (for example a cancel or
        timeout) and this one was discarded.
        """
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE calls SET status = %s, result = %s, error = %s, "
                "finished_at = coalesce(%s, now()) WHERE id = %s AND status = 'running'",
                (status, Jsonb(result), error, finished_at, call_id),
            )
            return cur.rowcount == 1

    async def count_running_steps(self) -> int:
        """Running calls of kind step across all runs: the step containers in use."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT count(*) FROM calls WHERE kind = 'step' AND status = 'running'"
            )
            row = _one(await cur.fetchone())
        count: int = row[0]
        return count

    async def append_event(
        self,
        run_id: UUID,
        kind: EventKind,
        message: str,
        call_id: UUID | None = None,
    ) -> Event:
        [event] = await self.append_events(run_id, [(kind, message)], call_id)
        return event

    async def append_events(
        self,
        run_id: UUID,
        events: Sequence[tuple[EventKind, str]],
        call_id: UUID | None = None,
    ) -> list[Event]:
        """Insert events so their ids follow the given order. Returns them in that order."""
        if not events:
            return []
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(Event)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "INSERT INTO events (run_id, call_id, kind, message) "
                    "SELECT %s, %s, e.kind, e.message "
                    "FROM unnest(%s::text[], %s::text[]) "
                    "WITH ORDINALITY AS e(kind, message, n) ORDER BY e.n "
                    "RETURNING {}"
                ).format(_EVENT),
                (
                    run_id,
                    call_id,
                    [kind for kind, _ in events],
                    [message for _, message in events],
                ),
            )
            return sorted(await cur.fetchall(), key=lambda event: event.id)

    async def list_events(
        self, run_id: UUID, after: int = 0, limit: int = 1000
    ) -> list[Event]:
        """Events with id greater than `after`, ascending."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(Event)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM events WHERE run_id = %s AND id > %s "
                    "ORDER BY id LIMIT %s"
                ).format(_EVENT),
                (run_id, after, limit),
            )
            return await cur.fetchall()

    async def record_usage(
        self, run_id: UUID, call_id: UUID, agent: str, usage: Usage
    ) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO usage (run_id, call_id, agent, model, input_tokens, "
                "cached_input_tokens, output_tokens, cost_usd) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    run_id,
                    call_id,
                    agent,
                    usage.model,
                    usage.input_tokens,
                    usage.cached_input_tokens,
                    usage.output_tokens,
                    usage.cost_usd,
                ),
            )

    async def list_usage(self, run_id: UUID) -> list[UsageRow]:
        """Oldest first."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(UsageRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM usage WHERE run_id = %s ORDER BY at, id"
                ).format(_USAGE),
                (run_id,),
            )
            return await cur.fetchall()

    async def record_evidence(
        self,
        run_id: UUID,
        call_id: UUID,
        evidence: RecordedEvidence,
        commit: str | None = None,
    ) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO evidence (run_id, call_id, name, value, schema, commit) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    run_id,
                    call_id,
                    evidence.name,
                    Json(evidence.value),
                    Json(evidence.schema),
                    commit,
                ),
            )

    async def settle_evidence(self, call_id: UUID, commit: str) -> dict[str, JsonValue]:
        """Mark what the call has recorded since the last time as being about
        `commit`, and return the last value of each name."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(EvidenceRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "UPDATE evidence SET commit = %s "
                    "WHERE call_id = %s AND commit IS NULL RETURNING {}"
                ).format(_EVIDENCE),
                (commit, call_id),
            )
            rows = sorted(await cur.fetchall(), key=lambda row: row.id)
        return {row.name: row.value for row in rows}

    async def list_evidence(self, run_id: UUID) -> list[EvidenceRow]:
        """Every version, oldest first."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(EvidenceRow)) as cur,
        ):
            await cur.execute(
                sql.SQL("SELECT {} FROM evidence WHERE run_id = %s ORDER BY id").format(
                    _EVIDENCE
                ),
                (run_id,),
            )
            return await cur.fetchall()

    async def add_image(self, run_id: UUID, media_type: str, data: bytes) -> UUID:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "INSERT INTO evidence_images (run_id, media_type, data) "
                "VALUES (%s, %s, %s) RETURNING id",
                (run_id, media_type, data),
            )
            image_id: UUID = _one(await cur.fetchone())[0]
            return image_id

    async def get_image(self, run_id: UUID, image_id: UUID) -> ImageRow | None:
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(ImageRow)) as cur,
        ):
            await cur.execute(
                "SELECT media_type, data FROM evidence_images "
                "WHERE run_id = %s AND id = %s",
                (run_id, image_id),
            )
            return await cur.fetchone()

    async def record_evidence_post(
        self, run_id: UUID, name: str, pull_request_url: str
    ) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO evidence_posts (run_id, name, pull_request_url) "
                "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (run_id, name, pull_request_url),
            )

    async def list_posted_heads(self, run_id: UUID) -> dict[str, set[str]]:
        """The latest commits of the pull requests each name is posted to."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT name, head FROM evidence_posts JOIN pull_requests "
                "ON pull_requests.run_id = evidence_posts.run_id "
                "AND url = pull_request_url "
                "WHERE evidence_posts.run_id = %s AND head IS NOT NULL",
                (run_id,),
            )
            heads: dict[str, set[str]] = {}
            for name, head in await cur.fetchall():
                heads.setdefault(name, set()).add(head)
            return heads

    async def record_merge(self, run_id: UUID, at: datetime) -> None:
        """Set when the run's pull request merged. The latest report wins."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE runs SET merged_at = %s WHERE id = %s", (at, run_id)
            )

    async def record_pull_request(
        self,
        run_id: UUID,
        url: str,
        state: PullRequestState,
        head: str | None = None,
    ) -> None:
        """Add the pull request to the run, or update it. Latest report wins,
        and one without a `head` leaves the one that is known."""
        async with self._pool.connection() as conn:
            await conn.execute(
                "INSERT INTO pull_requests (run_id, url, state, head) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (run_id, url) DO UPDATE "
                "SET state = excluded.state, "
                "head = coalesce(excluded.head, pull_requests.head)",
                (run_id, url, state, head),
            )

    async def list_pull_requests(self, run_id: UUID) -> list[PullRequestRow]:
        """Oldest first."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(PullRequestRow)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM pull_requests WHERE run_id = %s "
                    "ORDER BY created_at, url"
                ).format(_PULL_REQUEST),
                (run_id,),
            )
            return await cur.fetchall()

    async def add_to_inbox(
        self, run_id: UUID, event: handles.Event
    ) -> InboxItem | None:
        """Store an event for the run. None if it is already stored.

        Every source of events calls this, whether it polls or is called by
        a webhook.
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(InboxItem)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "INSERT INTO inbox "
                    "(run_id, handle, external_id, author, body) "
                    "VALUES (%s, %s, %s, %s, %s) "
                    "ON CONFLICT (run_id, handle, external_id) DO NOTHING RETURNING {}"
                ).format(_INBOX),
                (
                    run_id,
                    event.handle,
                    event.external_id,
                    event.author,
                    event.body,
                ),
            )
            return await cur.fetchone()

    async def claim_inbox(
        self, run_id: UUID, connected: Sequence[str]
    ) -> list[InboxItem]:
        """Mark undelivered guidance delivered and return it, oldest first.

        `connected` are the handles the claiming session is connected to, and
        are recorded as connected. The claim takes their guidance, and the
        guidance of handles that no session of the run is connected to.
        """
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(InboxItem)) as cur,
        ):
            if connected:
                await cur.execute(
                    "INSERT INTO connected_handles (run_id, handle) "
                    "SELECT %s, unnest(%s::text[]) ON CONFLICT DO NOTHING",
                    (run_id, list(connected)),
                )
            # SKIP LOCKED keeps two concurrent claims from both returning a row.
            await cur.execute(
                sql.SQL(
                    "UPDATE inbox SET delivered_at = now() WHERE id IN ("
                    "SELECT id FROM inbox "
                    "WHERE run_id = %s AND delivered_at IS NULL "
                    "AND (handle = ANY(%s) OR handle NOT IN ("
                    "SELECT handle FROM connected_handles WHERE run_id = %s)) "
                    "FOR UPDATE SKIP LOCKED) RETURNING {}"
                ).format(_INBOX),
                (run_id, list(connected), run_id),
            )
            return sorted(
                await cur.fetchall(), key=lambda row: (row.created_at, str(row.id))
            )

    async def has_guidance(self, run_id: UUID, connected: Sequence[str]) -> bool:
        """Whether `claim_inbox` with the same arguments would return anything."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT EXISTS (SELECT 1 FROM inbox "
                "WHERE run_id = %s AND delivered_at IS NULL "
                "AND (handle = ANY(%s) OR handle NOT IN ("
                "SELECT handle FROM connected_handles WHERE run_id = %s)))",
                (run_id, list(connected), run_id),
            )
            row = _one(await cur.fetchone())
        exists: bool = row[0]
        return exists

    async def list_inbox(self, run_id: UUID) -> list[InboxItem]:
        """Oldest first, delivered or not."""
        async with (
            self._pool.connection() as conn,
            conn.cursor(row_factory=class_row(InboxItem)) as cur,
        ):
            await cur.execute(
                sql.SQL(
                    "SELECT {} FROM inbox WHERE run_id = %s ORDER BY created_at, id"
                ).format(_INBOX),
                (run_id,),
            )
            return await cur.fetchall()


def _one[T](row: T | None) -> T:
    if row is None:
        raise RuntimeError("expected the statement to return a row")
    return row
