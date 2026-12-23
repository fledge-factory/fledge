"""Evidence: what a session's agent records to show its work.

`Session.collect` asks for it. The agent records it with a tool, Fledge shows
it on the run page, and the workflow reads it with `latest`.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import JsonValue, TypeAdapter

from fledge import engine
from fledge.tools import RecordedEvidence, Tool, ToolResult


@dataclass(frozen=True)
class Note:
    """Evidence collected without a type of its own."""

    body: str
    """Markdown."""


@dataclass(frozen=True)
class Recorded:
    """The last version of some evidence that a turn recorded."""

    value: JsonValue
    commit: str
    """What was checked out when the turn ended."""


@dataclass(frozen=True)
class Collected:
    """Evidence a turn is asked for."""

    name: str
    tool: str
    """The tool that records it."""
    required: bool


class Destination(Protocol):
    """Somewhere evidence can be posted, such as a pull request."""

    def post_evidence(self, name: str, body: str, commit: str) -> None:
        """Show the Markdown `body` as the current version of `name`, about
        `commit`, in place of the version posted before it."""
        ...


@dataclass
class Evidence[T]:
    """What `Session.collect` returns."""

    name: str
    shape: type[T]
    recorded: Recorded | None = None
    destinations: list[Destination] = field(default_factory=list)

    def latest(self) -> T | None:
        """What the agent recorded last in the session's turns so far, or None."""
        if self.recorded is None:
            return None
        return TypeAdapter(self.shape).validate_python(self.recorded.value)

    def markdown(self) -> str:
        """The latest version as Markdown, to put in another agent's prompt.

        Raises LookupError if nothing has been recorded.
        """
        return markdown(outline(self._recorded().value, self._schema()))

    def post_to(self, destination: Destination) -> None:
        """Post the latest version to `destination`, and each later one after
        the turn that records it. The run page marks a version as outdated
        when the pull request has moved on from its commit."""
        self.destinations.append(destination)
        if self.recorded is not None:
            self._post(destination)

    def post(self) -> None:
        for destination in self.destinations:
            self._post(destination)

    def _post(self, destination: Destination) -> None:
        destination.post_evidence(self.name, self.markdown(), self._recorded().commit)

    def _recorded(self) -> Recorded:
        if self.recorded is None:
            raise LookupError(f"no turn has recorded {self.name!r} yet")
        return self.recorded

    def _schema(self) -> dict[str, JsonValue]:
        return TypeAdapter(self.shape).json_schema()

    def collected(self) -> Collected:
        return Collected(self.name, self.tool().name, required=False)

    def tool(self) -> Tool:
        """What the agent records this evidence with."""
        return Tool(
            name=f"record_{slug(self.name)}",
            description=(
                f"Record {self.name!r}, evidence of what you did or found, for "
                "the people following this work. Recording it again adds a "
                "newer version. Commit your changes first: the evidence is "
                "shown with the commit it is about. Text can be Markdown."
            ),
            input_schema=self._schema(),
            handle=f"evidence:{self.name}",
            function=engine.ref(record_tool),
            bound={"name": self.name, "shape": engine.ref(self.shape)},
            takes="value",
        )


@dataclass
class RequiredEvidence[T](Evidence[T]):
    """What `Session.collect` returns for evidence every turn has to record."""

    def latest(self) -> T:
        """What the agent recorded last. Raises LookupError before the first turn."""
        return TypeAdapter(self.shape).validate_python(self._recorded().value)

    def collected(self) -> Collected:
        return Collected(self.name, self.tool().name, required=True)


def slug(name: str) -> str:
    """`name` in the lowercase letters, digits and underscores of a tool's name."""
    slugged = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slugged:
        raise ValueError(f"evidence needs a name with a letter or digit, got {name!r}")
    return slugged


def check_shape(shape: type) -> None:
    """Raise TypeError unless `shape` can be a tool's arguments."""
    engine.ref(shape)
    schema = TypeAdapter(shape).json_schema()
    # A type that contains itself has its object behind a reference.
    if schema.get("type") != "object" and "$ref" not in schema:
        raise TypeError(
            f"evidence must be a dataclass or Pydantic model, got {shape.__qualname__}"
        )


def record_tool(name: str, shape: str, value: dict[str, JsonValue]) -> ToolResult:
    """The tool of an Evidence. It runs in the control plane, which stores
    what it returns."""
    adapter: TypeAdapter[object] = TypeAdapter(engine.resolve_type(shape))
    recorded = adapter.dump_python(
        adapter.validate_python(value, extra="forbid"), mode="json", by_alias=True
    )
    return ToolResult(
        f"recorded {name!r}",
        RecordedEvidence(name, recorded, adapter.json_schema()),
    )


@dataclass(frozen=True)
class Tag:
    """One of a fixed set of values, such as a Literal or a bool."""

    text: str


@dataclass(frozen=True)
class Text:
    text: str


@dataclass(frozen=True)
class Items:
    items: "Sequence[Outline]"


@dataclass(frozen=True)
class Fields:
    fields: "Sequence[tuple[str, Outline]]"

    def only_text(self) -> Text | None:
        """The text of an object that is nothing else, which needs no label."""
        match self.fields:
            case [(_, Text() as text)]:
                return text
            case _:
                return None

    def tagged_text(self) -> tuple[Tag, Text] | None:
        """The parts of an object that is one tag and one text, such as a
        result and its reason, which reads well without labels."""
        match [part for _, part in self.fields]:
            case [Tag() as tag, Text() as text] | [Text() as text, Tag() as tag]:
                return tag, text
            case _:
                return None


type Outline = Tag | Text | Items | Fields
"""How a recorded value is laid out, whatever it is shown in."""


def outline(value: JsonValue, schema: dict[str, JsonValue]) -> Outline:
    """Lay out `value` as its JSON Schema describes it."""
    definitions = schema.get("$defs")
    return _outline(value, schema, definitions if isinstance(definitions, dict) else {})


def _outline(
    value: JsonValue, schema: JsonValue, definitions: Mapping[str, JsonValue]
) -> Outline:
    described = _describing(value, schema, definitions)
    if value is None:
        return Text("none")
    if isinstance(value, bool):
        return Tag("yes" if value else "no")
    if "enum" in described or "const" in described:
        return Tag(str(value))
    if isinstance(value, list):
        return Items([_outline(v, described.get("items"), definitions) for v in value])
    if isinstance(value, dict):
        properties = described.get("properties")
        if not isinstance(properties, dict):
            properties = dict.fromkeys(value, described.get("additionalProperties"))
        return Fields(
            [
                (name, _outline(value[name], of, definitions))
                for name, of in properties.items()
                if name in value
            ]
        )
    return Text(str(value))


def _describing(
    value: JsonValue, schema: JsonValue, definitions: Mapping[str, JsonValue]
) -> Mapping[str, JsonValue]:
    """The part of `schema` that says what `value` is, with references followed.

    Empty where a union does not say, and the value is then laid out by what
    it is alone.
    """
    if not isinstance(schema, dict):
        return {}
    reference = schema.get("$ref")
    if isinstance(reference, str):
        named = definitions.get(reference.removeprefix("#/$defs/"))
        return _describing(value, named, definitions)
    options = schema.get("anyOf")
    if isinstance(options, list):
        others = [option for option in options if option != {"type": "null"}]
        return _describing(value, others[0], definitions) if len(others) == 1 else {}
    return schema


def markdown(node: Outline) -> str:
    match node:
        case Tag(text):
            return f"`{text}`"
        case Text(text):
            return text
        case Items(items):
            return "\n".join(_bullet(markdown(item)) for item in items) or "none"
        case Fields(fields):
            only = node.only_text()
            if only is not None:
                return only.text
            return "\n\n".join(_labelled(name, value) for name, value in fields)


def _labelled(name: str, value: Outline) -> str:
    tagged = value.tagged_text() if isinstance(value, Fields) else None
    if tagged is not None:
        tag, text = tagged
        return f"**{name}:** {markdown(tag)} {text.text}"
    if isinstance(value, Fields):
        nested = [_bullet(_labelled(name, part)) for name, part in value.fields]
        return "\n".join([f"**{name}:**", "", *nested])
    body = markdown(value)
    # A list, a code block or a table has to start on a line of its own.
    separator = "\n\n" if isinstance(value, Items) or "\n" in body else " "
    return f"**{name}:**{separator}{body}"


def _bullet(body: str) -> str:
    return "- " + body.replace("\n", "\n  ")
