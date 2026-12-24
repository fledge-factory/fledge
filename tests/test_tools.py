import json
import subprocess
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import JsonValue, ValidationError

from fledge import toolcall
from fledge.evidence import Evidence, Note
from fledge.tools import Tool, ToolResult, bind, run
from fledge.wire import API_URL_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV

STEP_RUN_ID = uuid4()
CREDENTIAL = "step-run-credential"
PULL = "github.pull_request:5"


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
    requests: list[tuple[str, str | None, JsonValue | bytes]] = field(
        default_factory=list
    )


@pytest.fixture
def control_plane() -> Iterator[StubControlPlane]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            sent = self.rfile.read(length)
            is_json = self.headers["Content-Type"] == "application/json"
            body = json.loads(sent) if is_json else sent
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


def call(
    state_dir: Path, name: str, arguments: str
) -> subprocess.CompletedProcess[str]:
    """Run the command as an agent's shell does, with none of the step's variables."""
    return subprocess.run(  # noqa: S603 - the command under test, started with this interpreter
        [str(toolcall.command_path()), "tool", str(state_dir), name],
        input=arguments,
        env={},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.fixture
def offered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, control_plane: StubControlPlane
) -> str:
    """What the agent is told once the posting tool is offered in tmp_path."""
    monkeypatch.setenv(API_URL_ENV, control_plane.url)
    monkeypatch.setenv(STEP_RUN_ID_ENV, str(STEP_RUN_ID))
    monkeypatch.setenv(STEP_TOKEN_ENV, CREDENTIAL)
    return toolcall.offer(tmp_path, [posting_tool()])


def test_the_agent_is_told_the_command_and_arguments_of_each_tool(
    tmp_path: Path, offered: str
) -> None:
    assert f"{toolcall.command_path()} tool {tmp_path} post" in offered
    assert "post: Post to the thread." in offered
    assert '"required": ["body"]' in offered


def test_the_command_asks_the_control_plane_and_prints_what_the_tool_did(
    tmp_path: Path, control_plane: StubControlPlane, offered: str
) -> None:
    del offered
    control_plane.answers.append((200, {"text": "posted"}))

    done = call(tmp_path, "post", '{"body": "hi"}')

    assert (done.returncode, done.stdout) == (0, "posted\n")
    assert control_plane.requests == [
        (
            f"/internal/step-runs/{STEP_RUN_ID}/tools/call",
            f"Bearer {CREDENTIAL}",
            {"name": "post", "arguments": {"body": "hi"}},
        )
    ]


def test_a_failed_or_refused_call_is_an_error_to_the_agent(
    tmp_path: Path, control_plane: StubControlPlane, offered: str
) -> None:
    del offered
    control_plane.answers += [
        (200, {"text": "ValueError: no such thread", "is_error": True}),
        (404, {"detail": "this step was not given a tool named 'post'"}),
    ]

    results = [
        call(tmp_path, "post", '{"body": "hi"}'),
        call(tmp_path, "post", '{"body": "hi"}'),
        call(tmp_path, "merge", "{}"),
    ]
    not_json = call(tmp_path, "post", "hi")
    assert not_json.returncode == 2
    assert not_json.stdout.startswith("standard input is not a JSON object")

    assert [(done.returncode, done.stdout.splitlines()[0]) for done in results] == [
        (1, "ValueError: no such thread"),
        (
            1,
            "the control plane refused the call: "
            '{"detail": "this step was not given a tool named \'post\'"}',
        ),
        (2, "this turn has no tool named 'merge'; it has ['post']"),
    ]
    assert len(control_plane.requests) == 2


def test_the_command_sends_an_image_and_records_the_id_of_its_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, control_plane: StubControlPlane
) -> None:
    monkeypatch.setenv(API_URL_ENV, control_plane.url)
    monkeypatch.setenv(STEP_RUN_ID_ENV, str(STEP_RUN_ID))
    monkeypatch.setenv(STEP_TOKEN_ENV, CREDENTIAL)
    toolcall.offer(tmp_path, [Evidence("Demo", Note).tool()])
    screenshot = tmp_path / "after.png"
    screenshot.write_bytes(b"pixels")
    copy = str(uuid4())
    control_plane.answers += [(200, {"id": copy}), (200, {"text": "recorded"})]

    done, missing = (
        call(tmp_path, "record_demo", json.dumps({"body": "hi", "images": [str(path)]}))
        for path in (screenshot, tmp_path / "absent.png")
    )

    assert (done.returncode, done.stdout) == (0, "recorded\n")
    [(upload_path, _, image), (_, _, recorded)] = control_plane.requests
    assert upload_path == f"/internal/step-runs/{STEP_RUN_ID}/images"
    assert image == b"pixels"
    assert recorded == {
        "name": "record_demo",
        "arguments": {"body": "hi", "images": [copy]},
    }
    assert missing.returncode == 1
    assert "absent.png" in missing.stdout


def test_a_withdrawn_offer_leaves_no_credential_behind(
    tmp_path: Path, offered: str
) -> None:
    del offered
    assert CREDENTIAL in (tmp_path / "fledge_toolcall.json").read_text()

    toolcall.withdraw(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_a_command_run_in_a_turn_without_tools_says_so(tmp_path: Path) -> None:
    result = call(tmp_path, "post", "{}")

    assert (result.returncode, result.stdout) == (2, "this turn has no tools\n")
