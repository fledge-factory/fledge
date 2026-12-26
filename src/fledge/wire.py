"""The contract between a step container and the control plane's internal API.

Routes, all under the bearer token in STEP_TOKEN_ENV:
    GET  /internal/step-runs/{id}                  returns StepRunContext
    POST /internal/step-runs/{id}/events           body EventsIn
    POST /internal/step-runs/{id}/inbox/claim   body InboxClaimIn, returns InboxClaim
    POST /internal/step-runs/{id}/result           body StepResult
    POST /internal/step-runs/{id}/usage            body UsageIn
    POST /internal/step-runs/{id}/merged           body MergedIn
    POST /internal/step-runs/{id}/pull-requests    body PullRequestIn
    POST /internal/step-runs/{id}/evidence         body EvidenceIn, returns EvidenceOut
    POST /internal/step-runs/{id}/evidence/values  body EvidenceValueIn
    POST /internal/step-runs/{id}/evidence/posts   body EvidencePostIn
    POST /internal/step-runs/{id}/images           body the image, returns ImageOut
    POST /internal/step-runs/{id}/tools/call       body ToolCallIn, returns ToolCallOut
"""

from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, JsonValue

from fledge.core import PullRequestState, WorkItem
from fledge.handles import Event

API_URL_ENV = "FLEDGE_API_URL"
STEP_RUN_ID_ENV = "FLEDGE_STEP_RUN_ID"
STEP_TOKEN_ENV = "FLEDGE_STEP_TOKEN"  # noqa: S105 - name of an env var, not a secret

# Comma-separated host:port pairs the executor must be able to connect to
# before it runs the step: the ready ports of the sandbox's services.
READY_PORTS_ENV = "FLEDGE_READY_PORTS"

WORKSPACE_PATH = "/workspace"


class StepRunContext(BaseModel):
    run_id: UUID
    work: WorkItem
    workflow: str
    run_url: str | None
    """The run's page, if the control plane knows its public address."""
    function: str
    """`module:qualname` of the step to run."""
    args: dict[str, JsonValue]
    workflow_files: dict[str, str]
    """The run's workflow snapshot: source text by relative path."""


class EventIn(BaseModel):
    kind: Literal["log", "agent"]
    message: str


class EventsIn(BaseModel):
    events: list[EventIn]


class InboxClaimIn(BaseModel):
    handles: list[str]
    """The handles the claiming session is connected to."""


class InboxClaim(BaseModel):
    events: list[Event]


class StepResult(BaseModel):
    status: Literal["succeeded", "failed"]
    result: JsonValue = None
    error: str | None = None


class UsageIn(BaseModel):
    """What one agent turn consumed; the fields of fledge.harnesses.Usage."""

    agent: str
    model: str | None
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None


class MergedIn(BaseModel):
    at: AwareDatetime


class PullRequestIn(BaseModel):
    url: str
    state: PullRequestState
    head: str | None
    """Its latest commit, if the step knows it."""


class EvidenceIn(BaseModel):
    commit: str
    """What the evidence recorded since the last request is about."""


class EvidencePostIn(BaseModel):
    name: str
    pull_request_url: str


class EvidenceValueIn(BaseModel):
    name: str
    value: JsonValue
    value_schema: dict[str, JsonValue]
    commit: str | None


class ImageOut(BaseModel):
    id: UUID


class EvidenceOut(BaseModel):
    values: dict[str, JsonValue]
    """The last version of each piece of evidence recorded since the last request."""


class ToolCallIn(BaseModel):
    name: str
    arguments: dict[str, JsonValue]


class ToolCallOut(BaseModel):
    text: str
    """What the tool returned, or why it failed."""
    is_error: bool = False
