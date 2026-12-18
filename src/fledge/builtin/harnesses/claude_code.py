"""Harness for the Claude Code CLI in headless stream-json mode."""

import json
import logging
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, JsonValue

from fledge import toolserver
from fledge.harnesses import Turn, TurnResult, Usage, run_cli

logger = logging.getLogger(__name__)

_SUMMARY_KEYS = ("command", "file_path", "pattern", "url", "description")

# The tool Claude Code adds for --json-schema. Calling it is how the agent
# hands back its answer, not a step it chose, so it is not reported.
_STRUCTURED_OUTPUT_TOOL = "StructuredOutput"

_TOTALS_FILE = "fledge_usage.json"


class _Envelope(BaseModel):
    type: str


class _TextBlock(BaseModel):
    type: Literal["text"]
    text: str


class _ToolUseBlock(BaseModel):
    type: Literal["tool_use"]
    name: str
    input: dict[str, JsonValue]


class _OtherBlock(BaseModel):
    type: str


class _Message(BaseModel):
    content: list[
        Annotated[
            _TextBlock | _ToolUseBlock | _OtherBlock,
            Field(union_mode="left_to_right"),
        ]
    ]


class _AssistantEvent(BaseModel):
    message: _Message


class _SystemEvent(BaseModel):
    subtype: str | None = None
    # On the init event: the model the session's main loop runs on.
    model: str | None = None


class _ModelUsage(BaseModel):
    """One model's tokens. Its input tokens leave out both kinds of cache token."""

    input_tokens: int = Field(alias="inputTokens")
    output_tokens: int = Field(alias="outputTokens")
    cache_read_tokens: int = Field(alias="cacheReadInputTokens")
    cache_creation_tokens: int = Field(alias="cacheCreationInputTokens")


class _Totals(BaseModel):
    """What a session has consumed so far, as the harness keeps it between turns."""

    session_id: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: Decimal


class _ResultEvent(BaseModel):
    subtype: str
    is_error: bool
    session_id: str
    # The Agent SDK's TypeScript types promise these two on every result, but
    # its Python types make them optional.
    total_cost_usd: Decimal | None = None
    per_model: dict[str, _ModelUsage] | None = Field(default=None, alias="modelUsage")
    # Absent on some error subtypes such as error_max_turns.
    result: str | None = None
    # Absent unless --json-schema was given and the agent produced a valid
    # answer; model_fields_set tells absent apart from a JSON null answer.
    structured_output: JsonValue = None


def _describe_tool_use(block: _ToolUseBlock) -> str:
    for key in _SUMMARY_KEYS:
        value = block.input.get(key)
        if isinstance(value, str):
            return f"{block.name}: {value}"
    return block.name


def _earlier_totals(file: Path, session_id: str | None) -> _Totals | None:
    """What the session had consumed before this turn, or None if unknown."""
    if session_id is None:
        return _Totals(
            session_id="",
            input_tokens=0,
            cached_input_tokens=0,
            output_tokens=0,
            cost_usd=Decimal(0),
        )
    if not file.exists():
        logger.warning("no usage is on file for claude session %s", session_id)
        return None
    earlier = _Totals.model_validate_json(file.read_text())
    if earlier.session_id != session_id:
        logger.warning(
            "the usage on file is for claude session %s, not %s",
            earlier.session_id,
            session_id,
        )
        return None
    return earlier


def _usage(turn: Turn, model: str | None, result: _ResultEvent) -> Usage | None:
    """What this turn consumed, or None if the result event cannot tell.

    The event's `usage` is not read, since it leaves out subagents.
    `modelUsage` and `total_cost_usd` cover them, but on a turn that resumed a
    session they also count all the session consumed before (Claude Code
    2.1.277 and later). So the session's totals are kept in the state dir
    after each turn and taken off the next turn's.
    """
    if result.total_cost_usd is None or result.per_model is None:
        logger.warning("claude reported no usage for session %s", result.session_id)
        return None
    models = result.per_model.values()
    totals = _Totals(
        session_id=result.session_id,
        input_tokens=sum(
            m.input_tokens + m.cache_read_tokens + m.cache_creation_tokens
            for m in models
        ),
        cached_input_tokens=sum(m.cache_read_tokens for m in models),
        output_tokens=sum(m.output_tokens for m in models),
        cost_usd=result.total_cost_usd,
    )
    file = turn.state_dir / _TOTALS_FILE
    earlier = _earlier_totals(file, turn.session_id)
    file.write_text(totals.model_dump_json())
    if earlier is None:
        return None
    usage = Usage(
        model=model,
        input_tokens=totals.input_tokens - earlier.input_tokens,
        cached_input_tokens=totals.cached_input_tokens - earlier.cached_input_tokens,
        output_tokens=totals.output_tokens - earlier.output_tokens,
        cost_usd=totals.cost_usd - earlier.cost_usd,
    )
    counts = (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens)
    if min(counts) < 0 or totals.cost_usd < earlier.cost_usd:
        # The totals went down, so they are not the running totals this
        # relies on (an older Claude Code restarts them on every turn).
        logger.warning(
            "claude session %s reported less usage than it had before",
            result.session_id,
        )
        return None
    return usage


def _handle_line(
    line: str, on_event: Callable[[str], None]
) -> _ResultEvent | _SystemEvent | None:
    kind = _Envelope.model_validate_json(line).type
    if kind == "assistant":
        for block in _AssistantEvent.model_validate_json(line).message.content:
            if isinstance(block, _TextBlock):
                on_event(block.text)
            elif (
                isinstance(block, _ToolUseBlock)
                and block.name != _STRUCTURED_OUTPUT_TOOL
            ):
                on_event(_describe_tool_use(block))
    elif kind == "result":
        return _ResultEvent.model_validate_json(line)
    elif kind == "system":
        return _SystemEvent.model_validate_json(line)
    return None


def _turn_result(
    turn: Turn,
    model: str | None,
    result: _ResultEvent | None,
    returncode: int,
    stderr_text: str,
) -> TurnResult:
    # An error result can carry subtype "success" (seen live on an auth
    # failure), so is_error is trusted over the subtype. The SDK types do
    # not promise is_error on the error subtypes (error_max_turns,
    # error_max_structured_output_retries, ...), so those count as well.
    if result is not None and (result.is_error or result.subtype.startswith("error_")):
        raise RuntimeError(
            f"claude reported an error ({result.subtype}): {result.result}"
        )
    if returncode != 0:
        raise RuntimeError(f"claude exited with status {returncode}: {stderr_text}")
    if result is None or result.result is None:
        raise RuntimeError("claude finished without a final message")
    if not result.session_id:
        raise RuntimeError("claude finished without a session id")
    if turn.output_schema is None:
        return TurnResult(
            session_id=result.session_id,
            final_message=result.result,
            usage=_usage(turn, model, result),
        )
    if "structured_output" not in result.model_fields_set:
        raise RuntimeError("claude finished without a structured output")
    return TurnResult(
        session_id=result.session_id,
        final_message=result.result,
        structured=result.structured_output,
        usage=_usage(turn, model, result),
    )


def _tool_argv(turn: Turn) -> list[str]:
    """The options that give the turn its tools.

    `--mcp-config` adds the tool server to the MCP servers Claude Code loads.
    The hook runs after each of the server's tools and ends the turn once one
    of them is waiting for a person's answer.
    """
    server = toolserver.server_argv(turn)
    mcp = {
        "mcpServers": {
            toolserver.SERVER_NAME: {
                "type": "stdio",
                "command": server[0],
                "args": server[1:],
            }
        }
    }
    settings = {
        "hooks": {
            "PostToolUse": [
                {
                    "matcher": f"mcp__{toolserver.SERVER_NAME}__.*",
                    "hooks": [
                        {
                            "type": "command",
                            "command": shlex.join(
                                [*server, toolserver.STOP_IF_AWAITING]
                            ),
                        }
                    ],
                }
            ]
        }
    }
    return ["--mcp-config", json.dumps(mcp), "--settings", json.dumps(settings)]


@dataclass(frozen=True)
class ClaudeCode:
    model: str | None = None
    executable: str = "claude"

    def run_turn(self, turn: Turn, on_event: Callable[[str], None]) -> TurnResult:
        argv = [
            self.executable,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--dangerously-skip-permissions",
        ]
        if self.model is not None:
            argv += ["--model", self.model]
        if turn.output_schema is not None:
            argv += ["--json-schema", json.dumps(turn.output_schema)]
        if turn.session_id is not None:
            argv += ["--resume", turn.session_id]
        if turn.tools:
            argv += _tool_argv(turn)
        result: _ResultEvent | None = None
        model: str | None = None

        def on_line(line: str) -> None:
            nonlocal result, model
            event = _handle_line(line, on_event)
            if isinstance(event, _ResultEvent):
                result = event
            elif event is not None and event.subtype == "init":
                model = event.model

        # Claude Code keeps its sessions under the config dir, so pointing it
        # at state_dir lets a turn in a later container resume them.
        returncode, stderr_text = run_cli(
            argv, turn, {"CLAUDE_CONFIG_DIR": str(turn.state_dir)}, on_line
        )
        return _turn_result(turn, model, result, returncode, stderr_text)
