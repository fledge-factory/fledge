"""Tools: what a connected handle lets a session's agent do, run by the control plane.

A tool's function runs in the control plane, not in the agent's container, so
the credentials it uses never reach the agent. The container asks for a call
through the internal API; see `fledge.toolcall`.
"""

import dataclasses
import inspect
from collections.abc import Callable, Collection
from dataclasses import dataclass

from pydantic import JsonValue, TypeAdapter

from fledge import engine


@dataclass(frozen=True)
class RecordedEvidence:
    """Evidence a tool call recorded, for the control plane to store."""

    name: str
    value: JsonValue
    schema: dict[str, JsonValue]
    """JSON Schema of the type the value was collected as."""


@dataclass(frozen=True)
class ToolResult:
    text: str
    """What the agent is told the call did."""
    evidence: RecordedEvidence | None = None


@dataclass(frozen=True)
class Tool:
    """A function an agent can ask the control plane to call.

    Make one with `bind`.
    """

    name: str
    description: str
    input_schema: dict[str, JsonValue]
    """JSON Schema of the arguments the agent gives."""
    handle: str
    """The key of the handle the tool belongs to."""
    function: str
    """`module:qualname` of the function, which returns a ToolResult."""
    bound: dict[str, JsonValue]
    """The function's other arguments, fixed when the tool was made."""
    takes: str | None = None
    """The parameter that is given all of the agent's arguments as one object,
    unchecked, if the function does not name them itself."""


def _arguments_type(fn: Callable[..., object], bound: Collection[str]) -> type:
    """A dataclass of the parameters of `fn` that the agent gives."""
    signature = inspect.signature(fn, eval_str=True)
    return dataclasses.make_dataclass(
        engine.named(fn).__name__,
        [
            (parameter.name, parameter.annotation)
            if parameter.default is parameter.empty
            else (
                parameter.name,
                parameter.annotation,
                dataclasses.field(default=parameter.default),
            )
            for parameter in signature.parameters.values()
            if parameter.name not in bound
        ],
        kw_only=True,
    )


def bind(
    fn: Callable[..., ToolResult],
    *,
    handle: str,
    name: str,
    description: str,
    **bound: object,
) -> Tool:
    """Make a tool of the module-level function `fn`.

    `bound` are the arguments that say what the tool acts on, such as which
    pull request. The agent gives the function's remaining parameters, and
    cannot give or change the bound ones.
    """
    qualname = engine.named(fn).__qualname__
    signature = inspect.signature(fn, eval_str=True)
    for parameter in signature.parameters.values():
        if parameter.kind in {parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD}:
            raise TypeError(f"{qualname} cannot take *args or **kwargs")
        if parameter.annotation is parameter.empty:
            raise TypeError(
                f"{qualname} parameter {parameter.name!r} needs a type annotation"
            )
    unknown = bound.keys() - signature.parameters.keys()
    if unknown:
        raise TypeError(f"{qualname} has no parameter {min(unknown)!r}")
    return Tool(
        name=name,
        description=description,
        input_schema=TypeAdapter(_arguments_type(fn, bound.keys())).json_schema(),
        handle=handle,
        function=engine.ref(fn),
        bound={
            key: TypeAdapter(signature.parameters[key].annotation).dump_python(
                value, mode="json"
            )
            for key, value in bound.items()
        },
    )


def run(tool: Tool, arguments: dict[str, JsonValue]) -> ToolResult:
    """Call the tool's function with its bound arguments and the agent's.

    Raises if `arguments` do not fit the function's remaining parameters.
    """
    fn = engine.resolve(tool.function)
    if not callable(fn):
        raise TypeError(f"{tool.function} is not a function")
    signature = inspect.signature(fn, eval_str=True)
    bound = {
        key: TypeAdapter(signature.parameters[key].annotation).validate_python(value)
        for key, value in tool.bound.items()
    }
    if tool.takes is not None:
        return _result(tool, fn(**bound, **{tool.takes: arguments}))
    arguments_type = _arguments_type(fn, tool.bound.keys())
    names = [name for name in signature.parameters if name not in tool.bound]
    unknown = arguments.keys() - names
    if unknown:
        raise ValueError(f"{tool.name} takes no argument {min(unknown)!r}")
    given = TypeAdapter(arguments_type).validate_python(arguments)
    return _result(tool, fn(**bound, **{name: getattr(given, name) for name in names}))


def _result(tool: Tool, result: object) -> ToolResult:
    if not isinstance(result, ToolResult):
        raise TypeError(f"{tool.function} did not return a ToolResult")
    return result
