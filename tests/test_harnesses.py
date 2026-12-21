import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import JsonValue, TypeAdapter

from fledge.builtin.harnesses import ClaudeCode, Codex
from fledge.harnesses import Harness, Turn, TurnResult, Usage
from fledge.tools import Tool

FAKE_CLI = """\
#!{python}
import json, os, sys
from pathlib import Path

here = Path(__file__).parent
argv = sys.argv[1:]
schema = None
if "--output-schema" in argv:
    schema = json.loads(Path(argv[argv.index("--output-schema") + 1]).read_text())
(here / "call.json").write_text(json.dumps({{
    "argv": argv,
    "cwd": os.getcwd(),
    "stdin": sys.stdin.read(),
    "env": {{
        name: os.environ.get(name) for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME")
    }},
    "schema": schema,
}}))
if (here / "fail_resume").exists() and ("--resume" in argv or "resume" in argv):
    sys.stderr.write("No conversation found with that session ID\\n")
    sys.exit(1)
sys.stdout.write((here / "stdout.jsonl").read_text())
sys.stderr.write("fake stderr\\n")
sys.exit(int((here / "exit_code").read_text()))
"""


@dataclass
class FakeCli:
    path: Path

    def call(self) -> dict[str, JsonValue]:
        recorded: dict[str, JsonValue] = json.loads(
            (self.path.parent / "call.json").read_text()
        )
        return recorded

    def argv(self) -> list[JsonValue]:
        argv = self.call()["argv"]
        assert isinstance(argv, list)
        return argv


def fake_cli(
    tmp_path: Path,
    events: list[dict[str, JsonValue]],
    exit_code: int = 0,
    *,
    fail_resume: bool = False,
) -> FakeCli:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "agent"
    script.write_text(FAKE_CLI.format(python=sys.executable))
    script.chmod(0o755)
    (bin_dir / "stdout.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )
    (bin_dir / "exit_code").write_text(str(exit_code))
    if fail_resume:
        (bin_dir / "fail_resume").touch()
    return FakeCli(script)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    # Where make_turn points the state dir, which a real turn is given ready made.
    (tmp_path / "state").mkdir()
    return path


def make_turn(
    workspace: Path,
    prompt: str = "go",
    session_id: str | None = None,
    schema: dict[str, JsonValue] | None = None,
    tools: Sequence[Tool] = (),
) -> Turn:
    return Turn(
        prompt, workspace, workspace.parent / "state", session_id, schema, tools
    )


CLAUDE_OK: list[dict[str, JsonValue]] = [
    {"type": "system", "subtype": "init", "session_id": "sess-1", "tools": []},
    {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Looking at the code."},
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "Bash",
                    "input": {"command": "ls -la"},
                },
                {"type": "tool_use", "id": "t2", "name": "TodoWrite", "input": {}},
            ]
        },
    },
    {
        "type": "user",
        "message": {"content": [{"type": "tool_result", "tool_use_id": "t1"}]},
    },
    {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "session_id": "sess-1",
        "result": "All done.",
    },
]

CODEX_OK: list[dict[str, JsonValue]] = [
    {"type": "thread.started", "thread_id": "thread-1"},
    {"type": "turn.started"},
    {
        "type": "item.started",
        "item": {
            "id": "i0",
            "type": "command_execution",
            "command": "ls",
            "status": "in_progress",
        },
    },
    {
        "type": "item.completed",
        "item": {
            "id": "i0",
            "type": "command_execution",
            "command": "ls",
            "aggregated_output": "a\n",
            "exit_code": 0,
            "status": "completed",
        },
    },
    {
        "type": "item.completed",
        "item": {"id": "i1", "type": "reasoning", "text": "hmm"},
    },
    {
        "type": "item.completed",
        "item": {
            "id": "i2",
            "type": "file_change",
            "changes": [{"path": "a.py", "kind": "update"}],
            "status": "completed",
        },
    },
    {
        "type": "item.completed",
        "item": {"id": "i3", "type": "agent_message", "text": "All done."},
    },
    {
        "type": "turn.completed",
        "usage": {
            "input_tokens": 1,
            "cached_input_tokens": 0,
            "output_tokens": 1,
            "reasoning_output_tokens": 0,
        },
    },
]

SCHEMA: dict[str, JsonValue] = {
    "type": "object",
    "properties": {"approved": {"type": "boolean"}},
    "required": ["approved"],
}
ANSWER: JsonValue = {"approved": True}


def claude_events(**result: JsonValue) -> list[dict[str, JsonValue]]:
    return [*CLAUDE_OK[:-1], {**CLAUDE_OK[-1], **result}]


def codex_events(final_message: str) -> list[dict[str, JsonValue]]:
    return [
        *CODEX_OK[:-2],
        {
            "type": "item.completed",
            "item": {"id": "i3", "type": "agent_message", "text": final_message},
        },
        CODEX_OK[-1],
    ]


def test_harnesses_satisfy_protocol() -> None:
    assert isinstance(ClaudeCode(), Harness)
    assert isinstance(Codex(), Harness)


def test_claude_first_turn(tmp_path: Path, workspace: Path) -> None:
    cli = fake_cli(tmp_path, CLAUDE_OK)
    events: list[str] = []

    result = ClaudeCode(executable=str(cli.path)).run_turn(
        make_turn(workspace, "-fix the bug"), events.append
    )

    assert result.session_id == "sess-1"
    assert result.final_message == "All done."
    assert result.structured is None
    assert events == ["Looking at the code.", "Bash: ls -la", "TodoWrite"]
    call = cli.call()
    assert call["stdin"] == "-fix the bug"
    assert Path(str(call["cwd"])).resolve() == workspace.resolve()
    assert call["argv"] == [
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]


def test_claude_loads_the_tool_server_for_a_turn_with_tools(
    tmp_path: Path, workspace: Path
) -> None:
    cli = fake_cli(tmp_path, CLAUDE_OK)
    tool = Tool("comment", "Comment.", {"type": "object"}, "pull:5", "x:y", {})
    turn = make_turn(workspace, tools=[tool])
    server = [sys.executable, "-m", "fledge.toolserver", str(turn.state_dir)]

    ClaudeCode(executable=str(cli.path)).run_turn(turn, lambda _: None)

    argv = cli.argv()
    assert json.loads(str(argv[argv.index("--mcp-config") + 1])) == {
        "mcpServers": {
            "fledge": {"type": "stdio", "command": server[0], "args": server[1:]}
        }
    }
    # The agent is told the tool's name as Claude Code gives it, because
    # Claude Code does not list an MCP server's tools to the agent itself.
    told = str(argv[argv.index("--append-system-prompt") + 1])
    assert "- mcp__fledge__comment: Comment." in told
    # What the server started by that command would offer.
    [written] = json.loads((turn.state_dir / "fledge_tools.json").read_text())
    assert written["name"] == "comment"


def test_claude_resumed_turn(tmp_path: Path, workspace: Path) -> None:
    cli = fake_cli(tmp_path, CLAUDE_OK)

    ClaudeCode(executable=str(cli.path)).run_turn(
        make_turn(workspace, "more", "sess-1"), lambda _: None
    )

    assert cli.argv()[-2:] == ["--resume", "sess-1"]


def test_codex_first_turn(tmp_path: Path, workspace: Path) -> None:
    cli = fake_cli(tmp_path, CODEX_OK)
    events: list[str] = []

    result = Codex(executable=str(cli.path)).run_turn(
        make_turn(workspace, "-fix the bug"), events.append
    )

    assert result.session_id == "thread-1"
    assert result.final_message == "All done."
    assert result.structured is None
    assert events == ["$ ls (exit 0)", "update a.py", "All done."]
    call = cli.call()
    assert call["stdin"] == "-fix the bug"
    assert Path(str(call["cwd"])).resolve() == workspace.resolve()
    assert call["argv"] == [
        "exec",
        "--json",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "-C",
        str(workspace),
        "-",
    ]
    assert call["schema"] is None


def test_codex_resumed_turn(tmp_path: Path, workspace: Path) -> None:
    cli = fake_cli(tmp_path, CODEX_OK[1:])

    result = Codex(executable=str(cli.path)).run_turn(
        make_turn(workspace, "more", "thread-1"), lambda _: None
    )

    assert result.session_id == "thread-1"
    argv = cli.argv()
    assert argv[-3:] == ["resume", "thread-1", "-"]
    assert argv[argv.index("-C") + 1] == str(workspace)


def run_codex(
    workspace: Path,
    name: str,
    session_id: str | None,
    totals: tuple[int, int, int] | None,
    model: str | None = None,
) -> TurnResult:
    """Run a turn that ends with the thread's input, cached input and output
    tokens so far, or with no usage at all."""
    directory = workspace.parent / name
    directory.mkdir()
    completed: dict[str, JsonValue] = {"type": "turn.completed"}
    if totals is not None:
        completed["usage"] = {
            "input_tokens": totals[0],
            "cached_input_tokens": totals[1],
            "cache_write_input_tokens": 0,
            "output_tokens": totals[2],
            "reasoning_output_tokens": 7,
        }
    events = [*CODEX_OK[:-1], completed]
    cli = fake_cli(directory, events if session_id is None else events[1:])
    return Codex(model=model, executable=str(cli.path)).run_turn(
        make_turn(workspace, session_id=session_id), lambda _: None
    )


@pytest.mark.parametrize("model", ["some-model", None])
def test_codex_turn_reports_tokens_with_no_cost(
    workspace: Path, model: str | None
) -> None:
    result = run_codex(workspace, "first", None, (2410, 2000, 45), model)

    assert result.usage == Usage(
        model=model,
        input_tokens=2410,
        cached_input_tokens=2000,
        output_tokens=45,
        cost_usd=None,
    )


def test_codex_resumed_turn_reports_what_the_turn_added_to_the_thread(
    workspace: Path,
) -> None:
    run_codex(workspace, "first", None, (2410, 2000, 45))

    result = run_codex(workspace, "second", "thread-1", (4460, 4000, 75))

    assert result.usage == Usage(
        model=None,
        input_tokens=2050,
        cached_input_tokens=2000,
        output_tokens=30,
        cost_usd=None,
    )


@pytest.mark.parametrize(
    ("first", "session_id", "second"),
    [
        pytest.param(None, None, None, id="the turn reports none"),
        pytest.param(None, None, (0, 0, 0), id="the turn reports zeros"),
        pytest.param(
            None, "thread-1", (4460, 4000, 75), id="no earlier totals on file"
        ),
        pytest.param(
            (2410, 2000, 45),
            "thread-2",
            (4460, 4000, 75),
            id="earlier totals are another thread's",
        ),
        pytest.param(
            (2410, 2000, 45), "thread-1", (2000, 0, 10), id="the totals went down"
        ),
    ],
)
def test_codex_usage_is_unknown(
    workspace: Path,
    caplog: pytest.LogCaptureFixture,
    first: tuple[int, int, int] | None,
    session_id: str | None,
    second: tuple[int, int, int] | None,
) -> None:
    if first is not None:
        run_codex(workspace, "first", None, first)

    result = run_codex(workspace, "second", session_id, second)

    assert result.usage is None
    assert [record.levelname for record in caplog.records] == ["WARNING"]


@pytest.mark.parametrize(
    ("harness_type", "events", "variable"),
    [
        (ClaudeCode, CLAUDE_OK, "CLAUDE_CONFIG_DIR"),
        (Codex, CODEX_OK, "CODEX_HOME"),
    ],
)
def test_state_dir_reaches_the_cli(
    tmp_path: Path,
    workspace: Path,
    harness_type: type[ClaudeCode | Codex],
    events: list[dict[str, JsonValue]],
    variable: str,
) -> None:
    cli = fake_cli(tmp_path, events)

    harness_type(executable=str(cli.path)).run_turn(
        make_turn(workspace), lambda _: None
    )

    env = cli.call()["env"]
    assert isinstance(env, dict)
    assert env[variable] == str(tmp_path / "state")


def test_codex_gets_the_chatgpt_login(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_AUTH_JSON", '{"auth_mode": "chatgpt"}')
    cli = fake_cli(tmp_path, CODEX_OK)

    Codex(executable=str(cli.path)).run_turn(make_turn(workspace), lambda _: None)

    auth_file = tmp_path / "state" / "auth.json"
    assert auth_file.read_text() == '{"auth_mode": "chatgpt"}'
    assert auth_file.stat().st_mode & 0o777 == 0o600


def test_codex_keeps_a_login_it_refreshed(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_AUTH_JSON", '{"tokens": "original"}')
    auth_file = tmp_path / "state" / "auth.json"
    auth_file.write_text('{"tokens": "refreshed"}')
    cli = fake_cli(tmp_path, CODEX_OK[1:])

    Codex(executable=str(cli.path)).run_turn(
        make_turn(workspace, session_id="thread-1"), lambda _: None
    )

    assert auth_file.read_text() == '{"tokens": "refreshed"}'


@pytest.mark.parametrize(
    ("harness_type", "events"), [(ClaudeCode, CLAUDE_OK), (Codex, CODEX_OK)]
)
def test_model_flag(
    tmp_path: Path,
    workspace: Path,
    harness_type: type[ClaudeCode | Codex],
    events: list[dict[str, JsonValue]],
) -> None:
    cli = fake_cli(tmp_path, events)

    harness_type(model="some-model", executable=str(cli.path)).run_turn(
        make_turn(workspace), lambda _: None
    )

    argv = cli.argv()
    assert argv[argv.index("--model") + 1] == "some-model"


@pytest.mark.parametrize(
    ("harness_type", "events"), [(ClaudeCode, CLAUDE_OK), (Codex, CODEX_OK[1:])]
)
def test_unresumable_session_raises(
    tmp_path: Path,
    workspace: Path,
    harness_type: type[ClaudeCode | Codex],
    events: list[dict[str, JsonValue]],
) -> None:
    cli = fake_cli(tmp_path, events, fail_resume=True)

    with pytest.raises(RuntimeError, match="No conversation found"):
        harness_type(executable=str(cli.path)).run_turn(
            make_turn(workspace, session_id="gone"), lambda _: None
        )


def test_claude_structured_output(tmp_path: Path, workspace: Path) -> None:
    events = claude_events(structured_output=ANSWER)
    events[1] = {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "text", "text": "Answering."},
                {
                    "type": "tool_use",
                    "id": "t3",
                    "name": "StructuredOutput",
                    "input": {"approved": True},
                },
            ]
        },
    }
    cli = fake_cli(tmp_path, events)
    seen: list[str] = []

    result = ClaudeCode(executable=str(cli.path)).run_turn(
        make_turn(workspace, session_id="sess-1", schema=SCHEMA),
        seen.append,
    )

    assert result.structured == ANSWER
    assert seen == ["Answering."]
    argv = cli.argv()
    schema_arg = argv[argv.index("--json-schema") + 1]
    assert isinstance(schema_arg, str)
    assert json.loads(schema_arg) == SCHEMA
    assert argv[-2:] == ["--resume", "sess-1"]


def test_codex_structured_output(tmp_path: Path, workspace: Path) -> None:
    cli = fake_cli(tmp_path, codex_events(json.dumps(ANSWER)))

    result = Codex(executable=str(cli.path)).run_turn(
        make_turn(workspace, session_id="thread-1", schema=SCHEMA),
        lambda _: None,
    )

    assert result.structured == ANSWER
    argv = cli.argv()
    assert "--output-schema" in argv
    assert argv.index("--output-schema") < argv.index("resume")
    assert argv[-3:] == ["resume", "thread-1", "-"]
    schema_path = argv[argv.index("--output-schema") + 1]
    assert isinstance(schema_path, str)
    assert not Path(schema_path).is_relative_to(workspace)
    assert not Path(schema_path).exists()


@dataclass
class Inner:
    name: str
    count: int | None = None


@dataclass
class Outer:
    inner: Inner
    tags: list[Inner]
    note: str = ""


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            TypeAdapter(Outer).json_schema(),
            {
                "$defs": {
                    "Inner": {
                        "properties": {
                            "name": {"title": "Name", "type": "string"},
                            "count": {
                                "anyOf": [{"type": "integer"}, {"type": "null"}],
                                "default": None,
                                "title": "Count",
                            },
                        },
                        "required": ["name", "count"],
                        "additionalProperties": False,
                        "title": "Inner",
                        "type": "object",
                    }
                },
                "properties": {
                    "inner": {"$ref": "#/$defs/Inner"},
                    "tags": {
                        "items": {"$ref": "#/$defs/Inner"},
                        "title": "Tags",
                        "type": "array",
                    },
                    "note": {"default": "", "title": "Note", "type": "string"},
                },
                "required": ["inner", "tags", "note"],
                "additionalProperties": False,
                "title": "Outer",
                "type": "object",
            },
        ),
        (
            {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "object", "properties": {"a": {"type": "string"}}},
                        {"type": "null"},
                    ]
                },
            },
            {
                "type": "array",
                "items": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                            "required": ["a"],
                            "additionalProperties": False,
                        },
                        {"type": "null"},
                    ]
                },
            },
        ),
    ],
)
def test_codex_schema_is_made_strict(
    tmp_path: Path,
    workspace: Path,
    schema: dict[str, JsonValue],
    expected: dict[str, JsonValue],
) -> None:
    original = json.loads(json.dumps(schema))
    cli = fake_cli(tmp_path, codex_events("[]"))

    Codex(executable=str(cli.path)).run_turn(
        make_turn(workspace, schema=schema), lambda _: None
    )

    assert cli.call()["schema"] == expected
    assert schema == original


@pytest.mark.parametrize(
    ("harness_type", "events", "exit_code", "error"),
    [
        (ClaudeCode, CLAUDE_OK, 1, "exited with status 1: fake stderr"),
        (
            ClaudeCode,
            [
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": True,
                    "session_id": "sess-1",
                    "result": "Failed to authenticate",
                }
            ],
            1,
            "Failed to authenticate",
        ),
        (
            ClaudeCode,
            [
                {
                    "type": "result",
                    "subtype": "error_max_turns",
                    "is_error": True,
                    "session_id": "sess-1",
                }
            ],
            0,
            "error_max_turns",
        ),
        (
            ClaudeCode,
            [
                {
                    "type": "result",
                    "subtype": "error_max_structured_output_retries",
                    "is_error": False,
                    "session_id": "sess-1",
                }
            ],
            0,
            "error_max_structured_output_retries",
        ),
        (ClaudeCode, CLAUDE_OK[:-1], 0, "without a final message"),
        (ClaudeCode, CLAUDE_OK, 0, "without a structured output"),
        (Codex, CODEX_OK, 2, "exited with status 2: fake stderr"),
        (
            Codex,
            [
                CODEX_OK[0],
                {"type": "error", "message": "stream disconnected"},
                {"type": "turn.failed", "error": {"message": "model overloaded"}},
            ],
            1,
            "model overloaded",
        ),
        (
            Codex,
            [CODEX_OK[0], {"type": "error", "message": "stream disconnected"}],
            0,
            "never completed the turn: stream disconnected",
        ),
        (Codex, [CODEX_OK[0], CODEX_OK[-1]], 0, "without a final message"),
        (Codex, CODEX_OK[1:], 0, "without a thread id"),
        (Codex, CODEX_OK, 0, "final message is not JSON: 'All done.'"),
    ],
)
def test_failures_raise(
    tmp_path: Path,
    harness_type: type[ClaudeCode | Codex],
    events: list[dict[str, JsonValue]],
    exit_code: int,
    error: str,
) -> None:
    cli = fake_cli(tmp_path, events, exit_code)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    with pytest.raises(RuntimeError, match=error):
        harness_type(executable=str(cli.path)).run_turn(
            make_turn(workspace, schema=SCHEMA), lambda _: None
        )


def claude_usage_events(
    cost: float, **models: tuple[int, int, int, int]
) -> list[dict[str, JsonValue]]:
    """A turn whose result reports `cost` and, per model, its input, cache
    read, cache creation and output tokens."""
    return [
        {**CLAUDE_OK[0], "model": "claude-main"},
        *claude_events(
            total_cost_usd=cost,
            # The main loop's own usage, which leaves out subagents.
            usage={"input_tokens": 1, "output_tokens": 1},
            modelUsage={
                name: {
                    "inputTokens": fresh,
                    "cacheReadInputTokens": read,
                    "cacheCreationInputTokens": created,
                    "outputTokens": output,
                    "costUSD": 0.0,
                }
                for name, (fresh, read, created, output) in models.items()
            },
        )[1:],
    ]


def run_claude(
    tmp_path: Path, workspace: Path, name: str, session_id: str | None, cost: float
) -> TurnResult:
    """Run a turn whose result reports these totals for the session so far."""
    directory = tmp_path / name
    directory.mkdir()
    (workspace.parent / "state").mkdir(exist_ok=True)
    events = claude_usage_events(cost, main=(100, 2000, 300, 40), helper=(10, 0, 0, 5))
    if session_id is not None:
        events = claude_usage_events(
            cost, main=(150, 4000, 300, 70), helper=(10, 0, 0, 5)
        )
    cli = fake_cli(directory, events)
    return ClaudeCode(executable=str(cli.path)).run_turn(
        make_turn(workspace, session_id=session_id), lambda _: None
    )


def test_claude_reports_the_usage_of_all_its_models(
    tmp_path: Path, workspace: Path
) -> None:
    result = run_claude(tmp_path, workspace, "first", None, 0.1234)

    assert result.usage == Usage(
        model="claude-main",
        input_tokens=2410,
        cached_input_tokens=2000,
        output_tokens=45,
        cost_usd=Decimal("0.1234"),
    )


def test_claude_resumed_turn_reports_what_the_turn_added_to_the_session(
    tmp_path: Path, workspace: Path
) -> None:
    run_claude(tmp_path, workspace, "first", None, 0.1234)

    result = run_claude(tmp_path, workspace, "second", "sess-1", 0.2)

    assert result.usage == Usage(
        model="claude-main",
        input_tokens=2050,
        cached_input_tokens=2000,
        output_tokens=30,
        cost_usd=Decimal("0.0766"),
    )


def test_claude_usage_is_unknown_without_the_sessions_earlier_totals(
    tmp_path: Path, workspace: Path
) -> None:
    result = run_claude(tmp_path, workspace, "resumed", "sess-1", 0.2)

    assert result.usage is None


def test_claude_usage_is_unknown_when_the_sessions_totals_went_down(
    tmp_path: Path, workspace: Path
) -> None:
    run_claude(tmp_path, workspace, "first", None, 0.5)

    result = run_claude(tmp_path, workspace, "second", "sess-1", 0.2)

    assert result.usage is None


def test_claude_usage_is_unknown_when_the_result_reports_none(
    tmp_path: Path, workspace: Path
) -> None:
    cli = fake_cli(tmp_path, CLAUDE_OK)

    result = ClaudeCode(executable=str(cli.path)).run_turn(
        make_turn(workspace), lambda _: None
    )

    assert result.usage is None
