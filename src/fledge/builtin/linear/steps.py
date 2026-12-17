"""Steps that write to the Linear issue a run is working on."""

from pydantic import BaseModel, Field

from fledge.builtin.linear.api import Answer, Linear
from fledge.core import StepContext
from fledge.engine import step

_COMMENT_CREATE = """
mutation($issue: String!, $body: String!) {
  commentCreate(input: {issueId: $issue, body: $body}) { success }
}
"""


class _Result(BaseModel):
    success: bool


class _CommentCreateData(BaseModel):
    comment_create: _Result = Field(alias="commentCreate")


@step
def say(ctx: StepContext, body: str) -> None:
    """Comment on the run's Linear issue, as the fledge app."""
    issue = ctx.work.external_id
    data = Linear().query(
        _COMMENT_CREATE, {"issue": issue, "body": body}, Answer[_CommentCreateData]
    )
    if not data.comment_create.success:
        raise RuntimeError(f"Linear did not create the comment on issue {issue}")
    ctx.log(f"commented on {ctx.work.ref or issue}")
