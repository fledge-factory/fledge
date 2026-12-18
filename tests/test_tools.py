import json
import subprocess
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import BaseModel, Field, JsonValue, ValidationError

from fledge import toolserver
from fledge.harnesses import Turn
from fledge.tools import Tool, ToolResult, bind, run
from fledge.toolserver import Called
from fledge.wire import API_URL_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV

STEP_RUN_ID = uuid4()
CREDENTIAL = "step-run-credential"
PULL = "github.pull_request:5"
# What Claude Code 2.1.220 sends in `initialize`.
CLAUDE_CODE_PROTOCOL = "2025-11-25"


@dataclass(frozen=True)
class Thread:
    channel: str
    number: int


def post(thread: Thread, body: str, *, loud: bool = False) -> ToolResult:
    text = body.upper() if loud else body
    return ToolResult(f"posted {text!r} to {thread.channel}#{thread.number}")


def posting_tool() -> Tool:
    return bind(
        post,
        handle=PULL,
        name="post",
        description="Post to the thread.",
        thread=Thread("dev", 5),
    )


def ask_tool() -> Tool:
    schema: dict[str, JsonValue] = {
        "type": "object",
        "properties": {"question": {"type": "string"}},
    }
    return Tool("ask", "Ask a person.", schema, "linear.issue:7", "unused:unused", {})


def test_bind_asks_the_agent_only_for_the_parameters_that_are_not_bound() -> None:
    tool = posting_tool()

    assert tool.function == "test_tools:post"
    assert tool.bound == {"thread": {"channel": "dev", "number": 5}}
    assert tool.input_schema["properties"] == {
        "body": {"title": "Body", "type": "string"},
        "loud": {"default": False, "title": "Loud", "type": "boolean"},
    }
    assert tool.input_schema["required"] == ["body"]


def test_bind_refuses_an_argument_the_function_does_not_take() -> None:
    with pytest.raises(TypeError, match="no parameter 'channel'"):
        bind(post, handle=PULL, name="post", description="Post.", channel="dev")


def test_run_calls_the_function_with_the_bound_and_the_given_arguments() -> None:
    result = run(posting_tool(), {"body": "hi", "loud": True})

    assert result == ToolResult("posted 'HI' to dev#5")


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"body": "hi", "thread": {"channel": "ops", "number": 1}}, ValueError),
        ({"body": "hi", "extra": 1}, ValueError),
        ({"body": 5}, ValidationError),
        ({}, ValidationError),
    ],
)
def test_run_refuses_arguments_that_do_not_fit(
    arguments: dict[str, JsonValue], error: type[Exception]
) -> None:
    with pytest.raises(error):
        run(posting_tool(), arguments)


@dataclass
class StubControlPlane:
    """Answers tool calls over HTTP the way the control plane's route does."""

    url: str
    answers: list[tuple[int, dict[str, JsonValue]]] = field(default_factory=list)
    requests: list[tuple[str, str | None, JsonValue]] = field(default_factory=list)


@pytest.fixture
def control_plane() -> Iterator[StubControlPlane]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            stub.requests.append((self.path, self.headers["Authorization"], body))
            status, answer = stub.answers.pop(0)
            content = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    stub = StubControlPlane(f"http://127.0.0.1:{server.server_port}")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield stub
    server.shutdown()
    thread.join()
    server.server_close()


def request(request_id: int, method: str, **params: JsonValue) -> dict[str, JsonValue]:
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def converse(
    state_dir: Path,
    control_plane: StubControlPlane,
    tools: list[Tool],
    messages: list[dict[str, JsonValue]],
) -> list[dict[str, JsonValue]]:
    """Start the server as a harness does, send it `messages` and return its replies."""
    argv = toolserver.server_argv(Turn("go", state_dir, state_dir, None, tools=tools))
    done = subprocess.run(  # noqa: S603 - the server under test, started with this interpreter
        argv,
        input="".join(json.dumps(message) + "\n" for message in messages),
        env={
            API_URL_ENV: control_plane.url,
            STEP_RUN_ID_ENV: str(STEP_RUN_ID),
            STEP_TOKEN_ENV: CREDENTIAL,
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return [json.loads(line) for line in done.stdout.splitlines()]


def test_the_server_speaks_mcp_as_claude_code_does(
    tmp_path: Path, control_plane: StubControlPlane
) -> None:
    control_plane.answers.append((200, {"text": "posted", "awaiting": False}))

    replies = converse(
        tmp_path,
        control_plane,
        [posting_tool()],
        [
            request(
                0,
                "initialize",
                protocolVersion=CLAUDE_CODE_PROTOCOL,
                capabilities={"roots": {"listChanged": True}, "elicitation": {}},
                clientInfo={"name": "claude-code", "version": "2.1.220"},
            ),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            request(1, "tools/list"),
            request(2, "tools/call", name="post", arguments={"body": "hi"}),
            request(3, "resources/list"),
        ],
    )

    assert replies == [
        {
            "jsonrpc": "2.0",
            "id": 0,
            "result": {
                "protocolVersion": CLAUDE_CODE_PROTOCOL,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fledge", "version": "1"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "tools": [
                    {
                        "name": "post",
                        "description": "Post to the thread.",
                        "inputSchema": posting_tool().input_schema,
                    }
                ]
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {
                "content": [{"type": "text", "text": "posted"}],
                "isError": False,
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "error": {"code": -32601, "message": "no method 'resources/list'"},
        },
    ]
    assert control_plane.requests == [
        (
            f"/internal/step-runs/{STEP_RUN_ID}/tools/call",
            f"Bearer {CREDENTIAL}",
            {"name": "post", "arguments": {"body": "hi"}},
        )
    ]
    assert toolserver.calls(tmp_path) == [Called("post", PULL, awaiting=False)]


def test_the_server_offers_its_latest_protocol_to_a_client_it_does_not_know(
    tmp_path: Path, control_plane: StubControlPlane
) -> None:
    [reply] = converse(
        tmp_path,
        control_plane,
        [],
        [request(0, "initialize", protocolVersion="1999-01-01")],
    )

    assert reply["result"] == {
        "protocolVersion": toolserver.PROTOCOL_VERSIONS[0],
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "fledge", "version": "1"},
    }


class Content(BaseModel):
    text: str


class CallResult(BaseModel):
    content: list[Content]
    is_error: bool = Field(alias="isError")


def call_results(replies: list[dict[str, JsonValue]]) -> list[tuple[str, bool]]:
    results = [CallResult.model_validate(reply["result"]) for reply in replies]
    return [(result.content[0].text, result.is_error) for result in results]


def test_a_failed_or_refused_call_is_an_error_to_the_agent_and_is_not_counted(
    tmp_path: Path, control_plane: StubControlPlane
) -> None:
    control_plane.answers += [
        (200, {"text": "ValueError: no such thread", "is_error": True}),
        (404, {"detail": "this step was not given a tool named 'post'"}),
    ]

    replies = converse(
        tmp_path,
        control_plane,
        [posting_tool()],
        [
            request(1, "tools/call", name="post", arguments={"body": "hi"}),
            request(2, "tools/call", name="post", arguments={"body": "hi"}),
            request(3, "tools/call", name="merge", arguments={}),
        ],
    )

    assert call_results(replies) == [
        ("ValueError: no such thread", True),
        (
            "the control plane refused the call: "
            '{"detail": "this step was not given a tool named \'post\'"}',
            True,
        ),
        ("this turn has no tool named 'merge'", True),
    ]
    assert len(control_plane.requests) == 2
    assert toolserver.calls(tmp_path) == []


def test_after_a_tool_awaits_a_person_the_server_runs_no_more_tools(
    tmp_path: Path, control_plane: StubControlPlane
) -> None:
    control_plane.answers.append((200, {"text": "asked ann", "awaiting": True}))

    replies = converse(
        tmp_path,
        control_plane,
        [ask_tool(), posting_tool()],
        [
            request(1, "tools/call", name="ask", arguments={"question": "tabs?"}),
            request(2, "tools/call", name="post", arguments={"body": "hi"}),
        ],
    )

    [(asked, asked_failed), (posted, post_failed)] = call_results(replies)
    assert asked.startswith("asked ann\n\nEnd your turn now.")
    assert not asked_failed
    assert posted.startswith("No tool was run")
    assert post_failed
    assert len(control_plane.requests) == 1
    assert toolserver.calls(tmp_path) == [
        Called("ask", "linear.issue:7", awaiting=True)
    ]


def test_the_hook_ends_the_turn_only_once_a_tool_awaits_a_person(
    tmp_path: Path,
) -> None:
    toolserver.record_call(tmp_path, Called("post", PULL, awaiting=False))
    quiet = StringIO()
    toolserver.stop_if_awaiting(tmp_path, quiet)
    toolserver.record_call(tmp_path, Called("ask", "linear.issue:7", awaiting=True))
    stopping = StringIO()
    toolserver.stop_if_awaiting(tmp_path, stopping)

    assert quiet.getvalue() == ""
    assert json.loads(stopping.getvalue())["continue"] is False
