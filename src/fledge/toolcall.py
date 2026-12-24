"""The command an agent runs to use one of its turn's tools.

`fledge tool <state dir> <tool>` reads the tool's arguments as a JSON object
on standard input, asks the control plane to run the tool, and writes what it
did to standard output. It runs no tool itself.

A command works with any harness: the agent only needs a shell. `offer` writes
what the command needs and returns the text that tells the agent about it.
"""

import json
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO
from uuid import UUID

import httpx
from pydantic import JsonValue, TypeAdapter

from fledge.evidence import map_images
from fledge.executor import ControlPlane
from fledge.tools import Tool
from fledge.wire import API_URL_ENV, STEP_RUN_ID_ENV, STEP_TOKEN_ENV

logger = logging.getLogger(__name__)

# A tool reaches an outside service from the control plane, which can take
# longer than the default read timeout.
CALL_TIMEOUT_SECONDS = 120.0

_FILE = "fledge_toolcall.json"

_ARGUMENTS: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


@dataclass(frozen=True)
class _Offer:
    """What the command needs to call the tools of the turn in progress."""

    tools: dict[str, dict[str, JsonValue]]
    """The JSON Schema of each tool's arguments, by the tool's name."""
    api_url: str
    step_run_id: UUID
    token: str


_OFFER: TypeAdapter[_Offer] = TypeAdapter(_Offer)


def offer(state_dir: Path, tools: Sequence[Tool]) -> str:
    """Make `tools` callable from the agent's shell, and return what to tell
    the agent about them.

    Called in the step's container. The step's address and credential are
    written to a file rather than left to the environment, because a harness
    may not pass its environment on to the commands its agent runs.
    """
    file = state_dir / _FILE
    file.touch(mode=0o600)
    file.write_bytes(
        _OFFER.dump_json(
            _Offer(
                {tool.name: tool.input_schema for tool in tools},
                os.environ[API_URL_ENV],
                UUID(os.environ[STEP_RUN_ID_ENV]),
                os.environ[STEP_TOKEN_ENV],
            )
        )
    )
    command = f"{command_path()} tool {state_dir}"
    listed = "\n\n".join(
        f"{tool.name}: {tool.description}\n"
        f"  Arguments, as JSON Schema: {json.dumps(tool.input_schema)}\n"
        f"  Command: {command} {tool.name}"
        for tool in tools
    )
    return (
        "You have the commands below for this turn. Use them instead of doing "
        "the same thing another way. Each reads its arguments as one JSON "
        "object on standard input and prints what it did, for example:\n\n"
        f"{command} {tools[0].name} <<'JSON'\n"
        '{"name": "value"}\n'
        "JSON\n\n"
        f"{listed}"
    )


def command_path() -> Path:
    """The `fledge` command of this installation, which is not always on the
    PATH of an agent's shell."""
    return Path(sys.executable).with_name("fledge")


def withdraw(state_dir: Path) -> None:
    """Remove what `offer` wrote, so the step's credential does not outlive it."""
    (state_dir / _FILE).unlink(missing_ok=True)


def main(state_dir: Path, name: str, stdin: TextIO, stdout: TextIO) -> int:
    """Returns 0 if the tool ran, 1 if it failed or was refused, and 2 if the
    command was not given a tool of this turn and a JSON object."""
    try:
        offered = _OFFER.validate_json((state_dir / _FILE).read_bytes())
    except FileNotFoundError:
        stdout.write("this turn has no tools\n")
        return 2
    if name not in offered.tools:
        stdout.write(
            f"this turn has no tool named {name!r}; it has {list(offered.tools)}\n"
        )
        return 2
    try:
        arguments = _ARGUMENTS.validate_json(stdin.read() or "{}")
    except ValueError as err:
        stdout.write(f"standard input is not a JSON object: {err}\n")
        return 2
    return _call(offered, name, arguments, stdout)


def _call(
    offered: _Offer, name: str, arguments: dict[str, JsonValue], stdout: TextIO
) -> int:
    with httpx.Client(
        base_url=offered.api_url,
        headers={"Authorization": f"Bearer {offered.token}"},
        timeout=httpx.Timeout(5.0, read=CALL_TIMEOUT_SECONDS),
    ) as client:
        try:
            control_plane = ControlPlane(client, offered.step_run_id)
            given = _ARGUMENTS.validate_python(
                map_images(
                    arguments,
                    offered.tools[name],
                    lambda path: str(control_plane.upload_image(Path(path))),
                )
            )
            out = control_plane.call_tool(name, given)
        except OSError as err:
            stdout.write(f"an image could not be read: {err}\n")
            return 1
        except httpx.HTTPStatusError as err:
            stdout.write(f"the control plane refused the call: {err.response.text}\n")
            return 1
        except httpx.HTTPError as err:
            logger.exception("could not reach the control plane to call %s", name)
            stdout.write(f"the control plane could not be reached: {err}\n")
            return 1
    stdout.write(out.text + "\n")
    return 1 if out.is_error else 0
