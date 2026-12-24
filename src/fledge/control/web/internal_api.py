"""The internal API for step containers. The contract is in fledge.wire."""

import asyncio
import hmac
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from pydantic import TypeAdapter

from fledge import tools
from fledge.control.store import CallRow, Store, hash_token
from fledge.harnesses import Usage
from fledge.wire import (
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

_TOOLS: TypeAdapter[list[tools.Tool]] = TypeAdapter(list[tools.Tool])


def _step_run_auth(store: Store) -> Callable[..., Awaitable[CallRow]]:
    async def authorized_step_run(
        step_run_id: UUID, authorization: Annotated[str | None, Header()] = None
    ) -> CallRow:
        unauthorized = HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
        if authorization is None:
            raise unauthorized
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise unauthorized
        step_run = await store.get_call(step_run_id)
        if step_run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "step run not found")
        # A wait has no token: nothing authenticates as one.
        if step_run.token_hash is None or not hmac.compare_digest(
            hash_token(token), step_run.token_hash
        ):
            raise unauthorized
        return step_run

    return authorized_step_run


MAX_IMAGE_BYTES = 10 * 1024 * 1024


def image_type(start: bytes) -> str | None:
    """The media type of an image that begins with `start`, if it is one the
    run page shows. What the agent calls the file says nothing about it."""
    if start.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if start.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if start[:4] == b"RIFF" and start[8:12] == b"WEBP":
        return "image/webp"
    return None


def _evidence_routes(
    store: Store,
    authorized_step_run: Callable[..., Awaitable[CallRow]],
) -> APIRouter:
    router = APIRouter()

    @router.post("/images")
    async def upload_image(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], request: Request
    ) -> ImageOut:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE, "an image can be up to 10 MB"
                )
        media_type = image_type(bytes(data[:12]))
        if media_type is None:
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                "an image must be a PNG, JPEG or WebP file",
            )
        image_id = await store.add_image(step_run.run_id, media_type, bytes(data))
        return ImageOut(id=image_id)

    @router.post("/evidence")
    async def recorded_evidence(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], body: EvidenceIn
    ) -> EvidenceOut:
        return EvidenceOut(values=await store.settle_evidence(step_run.id, body.commit))

    @router.post("/evidence/values", status_code=status.HTTP_204_NO_CONTENT)
    async def record_evidence(
        step_run: Annotated[CallRow, Depends(authorized_step_run)],
        body: EvidenceValueIn,
    ) -> None:
        evidence = tools.RecordedEvidence(body.name, body.value, body.value_schema)
        await store.record_evidence(step_run.run_id, step_run.id, evidence, body.commit)

    @router.post("/evidence/posts", status_code=status.HTTP_204_NO_CONTENT)
    async def record_evidence_post(
        step_run: Annotated[CallRow, Depends(authorized_step_run)],
        body: EvidencePostIn,
    ) -> None:
        await store.record_evidence_post(
            step_run.run_id, body.name, body.pull_request_url
        )

    return router


def internal_routes(store: Store, public_url: str | None) -> APIRouter:  # noqa: C901 - one nested handler per endpoint
    router = APIRouter(prefix="/internal/step-runs/{step_run_id}")
    authorized_step_run = _step_run_auth(store)
    router.include_router(_evidence_routes(store, authorized_step_run))

    @router.get("")
    async def context(
        step_run: Annotated[CallRow, Depends(authorized_step_run)],
    ) -> StepRunContext:
        run = await store.get_run(step_run.run_id)
        if run is None:
            raise RuntimeError(f"step run {step_run.id} has no run")
        return StepRunContext(
            run_id=run.id,
            work=run.work,
            workflow=run.workflow,
            run_url=None if public_url is None else f"{public_url}/runs/{run.id}",
            function=step_run.function,
            args=step_run.args,
            workflow_files=await store.get_snapshot_files(run.snapshot_hash),
        )

    @router.post("/events", status_code=status.HTTP_204_NO_CONTENT)
    async def append_events(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], body: EventsIn
    ) -> None:
        await store.append_events(
            step_run.run_id,
            [(event.kind, event.message) for event in body.events],
            call_id=step_run.id,
        )

    @router.post("/inbox/claim")
    async def claim_inbox(
        step_run: Annotated[CallRow, Depends(authorized_step_run)],
        body: InboxClaimIn,
    ) -> InboxClaim:
        claimed = await store.claim_inbox(step_run.run_id, body.handles)
        return InboxClaim(events=[guidance.event for guidance in claimed])

    @router.post("/usage", status_code=status.HTTP_204_NO_CONTENT)
    async def record_usage(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], body: UsageIn
    ) -> None:
        usage = Usage(
            model=body.model,
            input_tokens=body.input_tokens,
            cached_input_tokens=body.cached_input_tokens,
            output_tokens=body.output_tokens,
            cost_usd=body.cost_usd,
        )
        await store.record_usage(step_run.run_id, step_run.id, body.agent, usage)

    @router.post("/merged", status_code=status.HTTP_204_NO_CONTENT)
    async def record_merge(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], body: MergedIn
    ) -> None:
        await store.record_merge(step_run.run_id, body.at)

    @router.post("/pull-requests", status_code=status.HTTP_204_NO_CONTENT)
    async def record_pull_request(
        step_run: Annotated[CallRow, Depends(authorized_step_run)],
        body: PullRequestIn,
    ) -> None:
        await store.record_pull_request(
            step_run.run_id, body.url, body.state, body.head
        )

    @router.post("/tools/call")
    async def call_tool(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], body: ToolCallIn
    ) -> ToolCallOut:
        """Run one of the tools the step was called with, and record the call."""
        call = f"{body.name} {json.dumps(body.arguments)}"

        async def record(outcome: str) -> None:
            await store.append_event(
                step_run.run_id, "tool", f"{call} {outcome}", call_id=step_run.id
            )

        # The step's recorded arguments say which tools its turn was given;
        # nothing the container sends can add to them.
        given = _TOOLS.validate_python(step_run.args.get("tools", []))
        tool = next((tool for tool in given if tool.name == body.name), None)
        if tool is None:
            await record("refused: this step was not given a tool of that name")
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                f"this step was not given a tool named {body.name!r}",
            )
        run = await store.get_run(step_run.run_id)
        if run is None:
            raise RuntimeError(f"step run {step_run.id} has no run")
        # A tool's function may be defined in the run's workflow files.
        load_workflows(await store.get_snapshot_files(run.snapshot_hash))
        try:
            result = await asyncio.to_thread(tools.run, tool, body.arguments)
        except Exception as err:
            # A tool is integration code that can fail in any way. The agent
            # is told why, so that it can correct the call or do without.
            logger.exception("tool %s failed in step run %s", body.name, step_run.id)
            error = f"{type(err).__name__}: {err}"
            await record(f"failed: {error}")
            return ToolCallOut(text=error, is_error=True)
        if result.evidence is not None:
            await store.record_evidence(step_run.run_id, step_run.id, result.evidence)
        await record(f"succeeded: {result.text}")
        return ToolCallOut(text=result.text)

    @router.post("/result", status_code=status.HTTP_204_NO_CONTENT)
    async def report_result(
        step_run: Annotated[CallRow, Depends(authorized_step_run)], body: StepResult
    ) -> None:
        recorded = await store.finish_call(
            step_run.id, body.status, body.result, body.error
        )
        if not recorded:
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                "step run is no longer running; the result was not recorded",
            )
        if body.status == "succeeded":
            message = f"step {step_run.name} succeeded"
        else:
            message = f"step {step_run.name} failed: {body.error}"
        await store.append_event(step_run.run_id, "state", message, call_id=step_run.id)

    return router
