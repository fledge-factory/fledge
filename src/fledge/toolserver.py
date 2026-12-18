"""A stdio MCP server that gives an agent the tools of its turn.

A harness starts it inside the step container as `python -m fledge.toolserver
<state dir>`. It runs no tool itself: each `tools/call` is posted to the
control plane, which runs the tool and returns its result. It speaks JSON-RPC
2.0, one message per line, and answers `initialize`, `ping`, `tools/list` and
`tools/call`.
"""

import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TextIO
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, JsonValue, TypeAdapter, ValidationError

from fledge.executor import ControlPlane
from fledge.harnesses import Turn
from fledge.tools import Tool
from fledge.wire import API_URL_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV, ToolCallOut

logger = logging.getLogger(__name__)

SERVER_NAME = "fledge"

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
"""The MCP revisions the server answers, newest first. What it uses of the
protocol is the same in all of them."""

STOP_IF_AWAITING = "--stop-if-awaiting"

# A tool reaches an outside service from the control plane, which can take
# longer than the default read timeout.
CALL_TIMEOUT_SECONDS = 120.0

_TOOLS_FILE = "fledge_tools.json"
_CALLS_FILE = "fledge_tool_calls.jsonl"

_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602

_AWAITING_NOTE = (
    "End your turn now. The answer will be given to you in a later message."
)

_TOOLS: TypeAdapter[list[Tool]] = TypeAdapter(list[Tool])


@dataclass(frozen=True)
class Called:
    """A tool call that ran without an error."""

    name: str
    handle: str
    awaiting: bool


_CALLED: TypeAdapter[Called] = TypeAdapter(Called)


class _Request(BaseModel):
    jsonrpc: Literal["2.0"]
    # Absent on a notification, which gets no response.
    id: int | str | None = None
    method: str
    params: dict[str, JsonValue] = {}


class _Initialize(BaseModel):
    protocol_version: str = Field(alias="protocolVersion")


class _CallParams(BaseModel):
    name: str
    arguments: dict[str, JsonValue] = {}


def server_argv(turn: Turn) -> list[str]:
    """Write the turn's tools where the server reads them, and return the
    command that starts it."""
    (turn.state_dir / _TOOLS_FILE).write_bytes(_TOOLS.dump_json(list(turn.tools)))
    return [sys.executable, "-m", "fledge.toolserver", str(turn.state_dir)]


def clear_calls(state_dir: Path) -> None:
    (state_dir / _CALLS_FILE).unlink(missing_ok=True)


def calls(state_dir: Path) -> list[Called]:
    """The calls the server has run since `clear_calls`."""
    file = state_dir / _CALLS_FILE
    if not file.exists():
        return []
    return [_CALLED.validate_json(line) for line in file.read_text().splitlines()]


def record_call(state_dir: Path, called: Called) -> None:
    with (state_dir / _CALLS_FILE).open("ab") as file:
        file.write(_CALLED.dump_json(called) + b"\n")


@dataclass
class Server:
    tools: Sequence[Tool]
    call: Callable[[str, dict[str, JsonValue]], ToolCallOut]
    """Asks the control plane to run a tool."""
    record: Callable[[Called], None]
    awaiting: bool = field(default=False, init=False)

    def serve(self, stdin: TextIO, stdout: TextIO) -> None:
        """Answer each request on `stdin` until it closes."""
        for line in stdin:
            if not line.strip():
                continue
            response = self._respond(line)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()

    def _respond(self, line: str) -> dict[str, JsonValue] | None:
        try:
            request = _Request.model_validate_json(line)
        except ValidationError as err:
            malformed = any(e["type"] == "json_invalid" for e in err.errors())
            return _error(
                None, _PARSE_ERROR if malformed else _INVALID_REQUEST, str(err)
            )
        if "id" not in request.model_fields_set:
            return None
        try:
            result = self._result(request)
        except ValidationError as err:
            return _error(request.id, _INVALID_PARAMS, str(err))
        if result is None:
            return _error(
                request.id, _METHOD_NOT_FOUND, f"no method {request.method!r}"
            )
        return {"jsonrpc": "2.0", "id": request.id, "result": result}

    def _result(self, request: _Request) -> dict[str, JsonValue] | None:
        """The result of the request, or None if the server has no such method."""
        if request.method == "initialize":
            asked = _Initialize.model_validate(request.params).protocol_version
            return {
                # The MCP rule: the client's revision if the server has it,
                # otherwise the server's latest, which the client may refuse.
                "protocolVersion": asked
                if asked in PROTOCOL_VERSIONS
                else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": "1"},
            }
        if request.method == "ping":
            return {}
        if request.method == "tools/list":
            return {
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.input_schema,
                    }
                    for tool in self.tools
                ]
            }
        if request.method == "tools/call":
            params = _CallParams.model_validate(request.params)
            return self._call(params.name, params.arguments)
        return None

    def _call(self, name: str, arguments: dict[str, JsonValue]) -> dict[str, JsonValue]:
        tool = next((tool for tool in self.tools if tool.name == name), None)
        if tool is None:
            return _content(f"this turn has no tool named {name!r}", is_error=True)
        if self.awaiting:
            return _content(
                f"No tool was run: a person has been asked something. {_AWAITING_NOTE}",
                is_error=True,
            )
        try:
            out = self.call(name, arguments)
        except httpx.HTTPStatusError as err:
            return _content(
                f"the control plane refused the call: {err.response.text}",
                is_error=True,
            )
        except httpx.HTTPError as err:
            logger.exception("could not reach the control plane to call %s", name)
            return _content(
                f"the control plane could not be reached: {err}", is_error=True
            )
        if out.is_error:
            return _content(out.text, is_error=True)
        self.record(Called(name, tool.handle, out.awaiting))
        self.awaiting = out.awaiting
        text = f"{out.text}\n\n{_AWAITING_NOTE}" if out.awaiting else out.text
        return _content(text, is_error=False)


def _content(text: str, *, is_error: bool) -> dict[str, JsonValue]:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


def _error(
    request_id: int | str | None, code: int, message: str
) -> dict[str, JsonValue]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def stop_if_awaiting(state_dir: Path, stdout: TextIO) -> None:
    """What a harness's after-tool hook runs: if a call since `clear_calls` is
    waiting for a person, write the JSON that tells Claude Code to end the turn."""
    if any(called.awaiting for called in calls(state_dir)):
        stdout.write(
            json.dumps(
                {
                    "continue": False,
                    "stopReason": "A tool is waiting for a person's answer.",
                }
            )
        )


def main(argv: Sequence[str]) -> int:
    state_dir = Path(argv[0])
    if list(argv[1:]) == [STOP_IF_AWAITING]:
        stop_if_awaiting(state_dir, sys.stdout)
        return 0
    tools = _TOOLS.validate_json((state_dir / _TOOLS_FILE).read_bytes())
    step_run_id = UUID(os.environ[STEP_RUN_ID_ENV])
    headers = {"Authorization": f"Bearer {os.environ[STEP_TOKEN_ENV]}"}
    with httpx.Client(
        base_url=os.environ[API_URL_ENV],
        headers=headers,
        timeout=httpx.Timeout(5.0, read=CALL_TIMEOUT_SECONDS),
    ) as client:
        control_plane = ControlPlane(client, step_run_id)
        server = Server(
            tools,
            control_plane.call_tool,
            lambda called: record_call(state_dir, called),
        )
        server.serve(sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
