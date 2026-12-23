"""Evidence: what a session's agent records to show its work.

`Session.collect` asks for it. The agent records it with a tool, Fledge shows
it on the run page, and the workflow reads it with `latest`.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, Self
from uuid import UUID

from pydantic import GetCoreSchemaHandler, JsonValue, TypeAdapter
from pydantic_core import core_schema

from fledge import engine
from fledge.core import Repo, StepContext
from fledge.engine import step
from fledge.git import git
from fledge.tools import RecordedEvidence, Tool, ToolResult

IMAGE_FORMAT = "fledge-image"
"""Marks an Image in the JSON Schema of the type that has it."""


@dataclass(frozen=True)
class Image:
    """A field of evidence that is a picture, such as a screenshot.

    The agent gives the path of a PNG, JPEG or WebP file. Fledge keeps a copy
    and shows it on the run page.
    """

    id: UUID
    """Names the copy."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: type[Self], handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        del source, handler
        return core_schema.no_info_after_validator_function(
            lambda text: cls(UUID(text)),
            core_schema.str_schema(
                metadata={
                    "pydantic_js_updates": {
                        "format": IMAGE_FORMAT,
                        "description": "Path of a PNG, JPEG or WebP file.",
                    }
                }
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda image: str(image.id), return_schema=core_schema.str_schema()
            ),
        )


@dataclass(frozen=True)
class Note:
    """Evidence collected without a type of its own."""

    body: str
    """Markdown."""
    images: list[Image] = field(default_factory=list)


@dataclass(frozen=True)
class Recorded:
    """The last version of some evidence that a turn recorded."""

    value: JsonValue
    commit: str | None
    """What was checked out when it was recorded, if it is about a repository."""


@dataclass(frozen=True)
class Collected:
    """Evidence a turn is asked for."""

    name: str
    tool: str
    """The tool that records it."""
    required: bool


class Destination(Protocol):
    """Somewhere evidence can be posted, such as a pull request."""

    def post_evidence(self, name: str, body: str, commit: str | None) -> None:
        """Show the Markdown `body` as the current version of `name`, about
        `commit` if there is one, in place of the version posted before it."""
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


@dataclass
class WorkflowEvidence(Evidence[object]):
    """What `evidence` returns."""

    def record(self, value: object, repo: Repo | None = None) -> None:
        """Record `value`, a dataclass or Pydantic model defined at module
        level. With `repo`, it is about the commit checked out there."""
        shape = type(value)
        check_shape(shape)
        self.shape = shape
        adapter: TypeAdapter[object] = TypeAdapter(shape)
        dumped = adapter.dump_python(value, mode="json", by_alias=True)
        self.recorded = record_evidence(self.name, dumped, self._schema(), repo)
        self.post()


def evidence(name: str) -> WorkflowEvidence:
    """Evidence called `name` that the workflow records itself, without an agent."""
    return WorkflowEvidence(name, object)


@step
def record_evidence(
    ctx: StepContext,
    name: str,
    value: JsonValue,
    schema: dict[str, JsonValue],
    repo: Repo | None,
) -> Recorded:
    commit = None if repo is None else git(repo.path, "rev-parse", "HEAD")
    ctx.record_evidence(name, value, schema, commit)
    return Recorded(value, commit)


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
class Pictures:
    """An Image, or a list of them."""

    ids: Sequence[str]


@dataclass(frozen=True)
class Items:
    items: "Sequence[Outline]"


@dataclass(frozen=True)
class Fields:
    fields: "Sequence[tuple[str, Outline]]"

    def captioned(self) -> tuple[Text, list[Pictures]] | None:
        """The parts of an object that is one text and any pictures, such as a
        Note, which need no labels."""
        parts = [part for _, part in self.fields]
        texts = [part for part in parts if isinstance(part, Text)]
        pictures = [part for part in parts if isinstance(part, Pictures)]
        if len(texts) == 1 and len(texts) + len(pictures) == len(parts):
            return texts[0], pictures
        return None

    def tagged_text(self) -> tuple[Tag, Text] | None:
        """The parts of an object that is one tag and one text, such as a
        result and its reason, which reads well without labels."""
        match [part for _, part in self.fields]:
            case [Tag() as tag, Text() as text] | [Text() as text, Tag() as tag]:
                return tag, text
            case _:
                return None


type Outline = Tag | Text | Pictures | Items | Fields
"""How a recorded value is laid out, whatever it is shown in."""


def outline(value: JsonValue, schema: dict[str, JsonValue]) -> Outline:
    """Lay out `value` as its JSON Schema describes it."""
    definitions = schema.get("$defs")
    return _outline(value, schema, definitions if isinstance(definitions, dict) else {})


def _outline(
    value: JsonValue, schema: JsonValue, definitions: Mapping[str, JsonValue]
) -> Outline:
    described = _describing(value, schema, definitions)
    if isinstance(value, list):
        of = described.get("items")
        if _describing("", of, definitions).get("format") == IMAGE_FORMAT:
            return Pictures([str(item) for item in value])
        return Items([_outline(item, of, definitions) for item in value])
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
    return _outline_scalar(value, described)


def _outline_scalar(
    value: JsonValue, described: Mapping[str, JsonValue]
) -> Tag | Text | Pictures:
    if value is None:
        return Text("none")
    if isinstance(value, bool):
        return Tag("yes" if value else "no")
    if described.get("format") == IMAGE_FORMAT:
        return Pictures([str(value)])
    if "enum" in described or "const" in described:
        return Tag(str(value))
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


def map_images(
    value: JsonValue, schema: dict[str, JsonValue], replace: Callable[[str], str]
) -> JsonValue:
    """`value` with `replace` applied to each string that `schema` says is an Image."""
    definitions = schema.get("$defs")
    named = definitions if isinstance(definitions, dict) else {}

    def walk(value: JsonValue, schema: JsonValue) -> JsonValue:
        described = _describing(value, schema, named)
        if isinstance(value, str) and described.get("format") == IMAGE_FORMAT:
            return replace(value)
        if isinstance(value, list):
            return [walk(item, described.get("items")) for item in value]
        if isinstance(value, dict):
            properties = described.get("properties")
            of = properties if isinstance(properties, dict) else {}
            other = described.get("additionalProperties")
            return {key: walk(item, of.get(key, other)) for key, item in value.items()}
        return value

    return walk(value, schema)


def markdown(node: Outline) -> str:
    match node:
        case Tag(text):
            return f"`{text}`"
        case Text(text):
            return text
        case Pictures(ids):
            return "\n\n".join("*(an image, shown in Fledge)*" for _ in ids) or "none"
        case Items(items):
            return "\n".join(_bullet(markdown(item)) for item in items) or "none"
        case Fields(fields):
            captioned = node.captioned()
            if captioned is not None:
                text, pictures = captioned
                shown = [markdown(one) for one in pictures if one.ids]
                return "\n\n".join([text.text, *shown])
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
