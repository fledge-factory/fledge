"""Runs one step inside a step container and reports back to the control plane."""

import logging
import os
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

import httpx
from pydantic import JsonValue

from fledge import engine
from fledge.core import PullRequestState, WorkItem
from fledge.handles import Event
from fledge.harnesses import Usage
from fledge.wire import (
    API_URL_ENV,
    READY_PORTS_ENV,
    STEP_RUN_ID_ENV,
    STEP_TOKEN_ENV,
    WORKSPACE_PATH,
    EventIn,
    EventsIn,
    EvidenceIn,
    EvidenceOut,
    EvidencePostIn,
    EvidenceValueIn,
    ImageOut,
    InboxClaim,
    InboxClaimIn,
    MergedIn,
    PullRequestIn,
    StepResult,
    StepRunContext,
    ToolCallIn,
    ToolCallOut,
    UsageIn,
)
from fledge.workflows import load_workflows

logger = logging.getLogger(__name__)

# Long enough to ride out a control-plane restart, short enough that a control
# plane that is really gone fails the step well inside the step timeout.
RETRY_WINDOW_SECONDS = 120.0
RETRY_INTERVAL_SECONDS = 2.0

# Services start next to the step's container; a database image can take tens
# of seconds before it accepts connections.
READY_TIMEOUT_SECONDS = 60.0
READY_INTERVAL_SECONDS = 0.5


@dataclass(frozen=True)
class RetryPolicy:
    window: float = RETRY_WINDOW_SECONDS
    interval: float = RETRY_INTERVAL_SECONDS


@dataclass(frozen=True)
class ReadyPolicy:
    timeout: float = READY_TIMEOUT_SECONDS
    interval: float = READY_INTERVAL_SECONDS


class ControlPlane:
    """Client for the internal API, scoped to one step run."""

    def __init__(
        self,
        client: httpx.Client,
        step_run_id: UUID,
        retry: RetryPolicy = RetryPolicy(),
    ) -> None:
        self._client = client
        self._base = f"/internal/step-runs/{step_run_id}"
        self._retry = retry

    def context(self) -> StepRunContext:
        response = self._request("GET", "")
        return StepRunContext.model_validate(response.json())

    def post_event(self, kind: Literal["log", "agent"], message: str) -> None:
        body = EventsIn(events=[EventIn(kind=kind, message=message)])
        self._request("POST", "/events", body.model_dump(mode="json"))

    def claim_inbox(self, handles: Sequence[str]) -> list[Event]:
        body = InboxClaimIn(handles=list(handles))
        response = self._request("POST", "/inbox/claim", body.model_dump())
        return InboxClaim.model_validate(response.json()).events

    def record_usage(self, agent: str, usage: Usage) -> None:
        body = UsageIn(
            agent=agent,
            model=usage.model,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
        )
        self._request("POST", "/usage", body.model_dump(mode="json"))

    def record_merge(self, at: datetime) -> None:
        self._request("POST", "/merged", MergedIn(at=at).model_dump(mode="json"))

    def record_pull_request(
        self, url: str, state: PullRequestState, head: str | None = None
    ) -> None:
        body = PullRequestIn(url=url, state=state, head=head)
        self._request("POST", "/pull-requests", body.model_dump(mode="json"))

    def record_evidence(
        self,
        name: str,
        value: JsonValue,
        schema: dict[str, JsonValue],
        commit: str | None,
    ) -> None:
        body = EvidenceValueIn(
            name=name, value=value, value_schema=schema, commit=commit
        )
        self._request("POST", "/evidence/values", body.model_dump())

    def recorded_evidence(self, commit: str) -> dict[str, JsonValue]:
        body = EvidenceIn(commit=commit)
        response = self._request("POST", "/evidence", body.model_dump())
        return EvidenceOut.model_validate(response.json()).values

    def record_evidence_post(self, name: str, pull_request_url: str) -> None:
        body = EvidencePostIn(name=name, pull_request_url=pull_request_url)
        self._request("POST", "/evidence/posts", body.model_dump())

    def upload_image(self, path: Path) -> UUID:
        """Copy an image to the control plane, and return the copy's id."""
        response = self._client.post(f"{self._base}/images", content=path.read_bytes())
        response.raise_for_status()
        return ImageOut.model_validate(response.json()).id

    def call_tool(self, name: str, arguments: dict[str, JsonValue]) -> ToolCallOut:
        """Ask the control plane to run one of the tools this step's turn was given."""
        body = ToolCallIn(name=name, arguments=arguments)
        response = self._request("POST", "/tools/call", body.model_dump(mode="json"))
        return ToolCallOut.model_validate(response.json())

    def report(self, result: StepResult) -> None:
        self._request("POST", "/result", result.model_dump(mode="json"))

    def _request(
        self, method: str, path: str, body: object | None = None
    ) -> httpx.Response:
        # Only connection failures are retried, not read errors or timeouts: a
        # request that may have reached the server (a guidance claim, say) is
        # not safe to send twice. A 5xx means the server did not complete it.
        deadline = time.monotonic() + self._retry.window
        while True:
            try:
                response = self._client.request(method, self._base + path, json=body)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if time.monotonic() >= deadline:
                    raise
                logger.warning("control plane unreachable, retrying", exc_info=True)
            else:
                if not response.is_server_error or time.monotonic() >= deadline:
                    response.raise_for_status()
                    return response
                logger.warning(
                    "control plane returned %d, retrying", response.status_code
                )
            time.sleep(self._retry.interval)


@dataclass(frozen=True)
class ExecutorContext:
    """The StepContext a step sees inside its container."""

    run_id: UUID
    work: WorkItem
    workflow: str
    run_url: str | None
    workspace: Path
    control_plane: ControlPlane

    def log(self, message: str) -> None:
        self.control_plane.post_event("log", message)

    def agent_event(self, message: str) -> None:
        self.control_plane.post_event("agent", message)

    def claim_inbox(self, handles: Sequence[str]) -> list[Event]:
        return self.control_plane.claim_inbox(handles)

    def record_usage(self, agent: str, usage: Usage) -> None:
        self.control_plane.record_usage(agent, usage)

    def record_evidence(
        self,
        name: str,
        value: JsonValue,
        schema: dict[str, JsonValue],
        commit: str | None,
    ) -> None:
        self.control_plane.record_evidence(name, value, schema, commit)

    def recorded_evidence(self, commit: str) -> dict[str, JsonValue]:
        return self.control_plane.recorded_evidence(commit)

    def record_merge(self, at: datetime) -> None:
        self.control_plane.record_merge(at)

    def record_pull_request(
        self, url: str, state: PullRequestState, head: str | None = None
    ) -> None:
        self.control_plane.record_pull_request(url, state, head)

    def record_evidence_post(self, name: str, pull_request_url: str) -> None:
        self.control_plane.record_evidence_post(name, pull_request_url)


def wait_for_services(addresses: Sequence[str], policy: ReadyPolicy) -> None:
    """Wait until each `host:port` accepts a TCP connection, all within one timeout."""
    deadline = time.monotonic() + policy.timeout
    for address in addresses:
        host, _, port = address.rpartition(":")
        while True:
            try:
                with socket.create_connection((host, int(port)), policy.interval):
                    break
            except OSError as err:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"service {address} did not accept a connection within "
                        f"{policy.timeout:g} seconds"
                    ) from err
            time.sleep(policy.interval)


def _run_step(
    run: StepRunContext,
    control_plane: ControlPlane,
    workspace: Path,
    ready: ReadyPolicy,
) -> JsonValue:
    # Loading the snapshot is what makes its package importable, so it has to
    # happen before the step's function is resolved.
    load_workflows(run.workflow_files)
    step = engine.resolve_step(run.function)
    ctx = ExecutorContext(
        run_id=run.run_id,
        work=run.work,
        workflow=run.workflow,
        run_url=run.run_url,
        workspace=workspace,
        control_plane=control_plane,
    )
    ready_ports = os.environ.get(READY_PORTS_ENV)
    if ready_ports:
        wait_for_services(ready_ports.split(","), ready)
    return step.execute(ctx, run.args)


def execute(
    control_plane: ControlPlane,
    workspace: Path = Path(WORKSPACE_PATH),
    ready: ReadyPolicy = ReadyPolicy(),
) -> int:
    """Run the step and report its result. Returns the process exit code."""
    run = control_plane.context()
    # Anything the step raises must reach the control plane as a failed result;
    # a container that just exits leaves the run waiting until the step timeout.
    try:
        result = _run_step(run, control_plane, workspace, ready)
    except Exception as err:
        logger.exception("step failed")
        control_plane.report(
            StepResult(status="failed", error=f"{type(err).__name__}: {err}")
        )
        return 1
    control_plane.report(StepResult(status="succeeded", result=result))
    return 0


def execute_from_env() -> int:
    """Entry point for `fledge step-exec`."""
    step_run_id = UUID(os.environ[STEP_RUN_ID_ENV])
    headers = {"Authorization": f"Bearer {os.environ[STEP_TOKEN_ENV]}"}
    with httpx.Client(base_url=os.environ[API_URL_ENV], headers=headers) as client:
        return execute(ControlPlane(client, step_run_id))
