from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal
from uuid import UUID

import pytest
from pydantic import JsonValue, TypeAdapter
from test_sessions import (
    PASSED,
    REPO,
    TRIGGER,
    approved,
    drive,
    feedback,
    fixer,
    summary,
    turn,
)

from fledge import tools
from fledge.core import Run, StepContext
from fledge.engine import Failed, PendingCall, Succeeded, step, workflow
from fledge.evidence import (
    Evidence,
    Fields,
    Image,
    Items,
    Note,
    Outline,
    Pictures,
    Recorded,
    RequiredEvidence,
    Tag,
    Text,
    evidence,
    map_images,
    markdown,
    outline,
)
from fledge.tools import Tool


@dataclass(frozen=True)
class Finding:
    result: Literal["pass", "concern", "fail"]
    reason: str


@dataclass(frozen=True)
class PolicyReview:
    security: Finding
    architecture: Finding


@dataclass(frozen=True)
class Tree:
    label: str
    branches: "list[Tree]" = field(default_factory=list)


FINE: JsonValue = {"result": "pass", "reason": "nothing new"}
REVIEW: JsonValue = {"security": FINE, "architecture": FINE}


def recorded(value: JsonValue, name: str = "Review") -> JsonValue:
    """A turn that recorded `value`, as the journal has it."""
    return {
        "message": "done",
        "structured": None,
        "evidence": {name: {"value": value, "commit": "c" * 40}},
    }


def test_latest_is_what_the_last_turn_that_recorded_it_recorded() -> None:
    seen: list[PolicyReview | None] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        seen.clear()
        session = fixer.session(REPO)
        review = session.collect("Review", PolicyReview)
        seen.append(review.latest())
        for prompt in ("review it", "answer a question"):
            session.prompt(prompt)
            seen.append(review.latest())

    outcome, calls = drive(flow, [recorded(REVIEW), turn("answered")])

    fine = Finding("pass", "nothing new")
    assert outcome == Succeeded()
    assert seen == [None, PolicyReview(fine, fine), PolicyReview(fine, fine)]
    # Reading it takes no step of its own.
    assert summary(calls) == [("fixer",), ("fixer",)]


def test_evidence_without_a_type_is_a_note() -> None:
    seen: list[Note | None] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        demo = session.collect("Demo")
        session.prompt("fix the bug")
        seen.append(demo.latest())

    drive(flow, [recorded({"body": "It works."}, "Demo")])

    assert seen == [Note("It works.")]


def test_required_evidence_is_asked_of_every_prompt_and_round() -> None:
    seen: list[str] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        seen.clear()
        session = fixer.session(REPO)
        demo = session.collect("Demo", required=True)
        session.prompt("fix the bug")
        seen.append(demo.latest().body)
        session.run(until=approved(), max_rounds=1)
        seen.append(demo.latest().body)

    _, calls = drive(
        flow,
        [
            recorded({"body": "one"}, "Demo"),
            feedback("rename it"),
            recorded({"body": "two"}, "Demo"),
            PASSED,
        ],
    )

    assert seen == ["one", "two"]
    asked = [call.args["evidence"] for call in calls if call.name == "fixer"]
    expected = {"name": "Demo", "tool": "record_demo", "required": True}
    assert asked == [[expected], [expected]]


def test_required_evidence_cannot_be_read_before_the_first_turn() -> None:
    with pytest.raises(LookupError, match="no turn has recorded 'Demo' yet"):
        RequiredEvidence("Demo", Note).latest()


def test_a_turn_is_given_a_tool_for_what_was_collected_before_it() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.prompt("fix the bug")
        session.collect("Policy review", PolicyReview)
        session.prompt("review it")

    _, [before, after] = drive(flow, [turn("ok"), turn("ok")])

    assert (before.args["tools"], before.args["evidence"]) == ([], [])
    assert after.args["evidence"] == [
        {
            "name": "Policy review",
            "tool": "record_policy_review",
            "required": False,
        }
    ]
    [tool] = TypeAdapter(list[Tool]).validate_python(after.args["tools"])
    assert tool.name == "record_policy_review"
    assert tool.input_schema["required"] == ["security", "architecture"]


def test_two_names_an_agent_could_not_tell_apart_are_refused() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.collect("Demo")
        session.collect("demo")
        session.prompt("fix the bug")

    outcome, _ = drive(flow, [])

    assert isinstance(outcome, Failed)
    assert "two tools the same name" in outcome.error


def test_a_type_that_is_not_an_object_is_refused() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        fixer.session(REPO).collect("Count", int)

    outcome, _ = drive(flow, [])

    assert isinstance(outcome, Failed)
    assert "dataclass or Pydantic model" in outcome.error


def test_the_tool_checks_the_agents_arguments_against_the_type() -> None:
    tool = Evidence("Review", PolicyReview).tool()

    with pytest.raises(ValueError, match="architecture"):
        tools.run(tool, {"security": FINE})
    with pytest.raises(ValueError, match="typo"):
        tools.run(tool, {"security": FINE, "architecture": FINE, "typo": "x"})
    result = tools.run(tool, {"architecture": FINE, "security": FINE})

    # Stored in the order the type declares, whatever order the agent used.
    assert result.evidence is not None
    assert result.evidence.name == "Review"
    assert isinstance(result.evidence.value, dict)
    assert list(result.evidence.value) == ["security", "architecture"]


@dataclass(frozen=True)
class Everything:
    result: Literal["reproduced", "not reproduced"]
    ready: bool
    count: int
    steps: list[str]
    findings: dict[str, Finding]
    link: str | None = None
    either: int | str = 0


@dataclass(frozen=True)
class FakeDestination:
    """Posts in a step, as a pull request does."""

    def post_evidence(self, name: str, body: str, commit: str | None) -> None:
        posted(name, body, commit)


@step
def posted(ctx: StepContext, name: str, body: str, commit: str | None) -> None:
    raise NotImplementedError


def posts(calls: Sequence[PendingCall]) -> list[JsonValue]:
    return [
        "turn" if call.name == "fixer" else str(call.args["body"]) for call in calls
    ]


def test_evidence_is_posted_at_once_and_after_each_turn_that_records_it() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        demo = session.collect("Demo")
        session.prompt("fix the bug")
        demo.post_to(FakeDestination())
        session.prompt("answer a question")
        session.prompt("add a test")

    outcome, calls = drive(
        flow,
        [
            recorded({"body": "one"}, "Demo"),
            None,
            turn("answered"),
            recorded({"body": "two"}, "Demo"),
            None,
        ],
    )

    assert outcome == Succeeded()
    assert posts(calls) == ["turn", "one", "turn", "turn", "two"]
    assert calls[1].args["commit"] == "c" * 40


def test_evidence_not_recorded_yet_is_posted_by_the_turn_that_records_it() -> None:
    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        session = fixer.session(REPO)
        session.collect("Demo").post_to(FakeDestination())
        session.prompt("fix the bug")

    _, calls = drive(flow, [recorded({"body": "one"}, "Demo"), None])

    assert posts(calls) == ["turn", "one"]


def test_a_workflow_records_evidence_of_its_own() -> None:
    fine = Finding("pass", "nothing new")
    seen: list[object] = []

    @workflow(trigger=TRIGGER)
    def flow(run: Run) -> None:
        del run
        seen.clear()
        risk = evidence("Risk")
        risk.post_to(FakeDestination())
        risk.record(fine, REPO)
        seen.append(risk.latest())

    outcome, calls = drive(flow, [{"value": FINE, "commit": "c" * 40}, None])

    assert outcome == Succeeded()
    assert seen == [fine]
    assert summary(calls) == [("record_evidence",), ("posted",)]
    assert (calls[0].args["name"], calls[0].args["value"]) == ("Risk", FINE)
    assert calls[1].args["body"] == "**result:** `pass`\n\n**reason:** nothing new"


def test_evidence_with_nothing_recorded_has_no_markdown() -> None:
    with pytest.raises(LookupError, match="no turn has recorded 'Demo' yet"):
        Evidence("Demo", Note).markdown()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Note("**Works.**"), "**Works.**"),
        (Note("Works.", []), "Works."),
        (Tree("leaf"), "**label:** leaf\n\n**branches:**\n\nnone"),
        (
            PolicyReview(Finding("pass", "fine"), Finding("fail", "a\nb")),
            "**security:** `pass` fine\n\n**architecture:** `fail` a\nb",
        ),
    ],
)
def test_markdown_labels_each_field(value: object, expected: str) -> None:
    assert markdown(laid_out(value)) == expected


def test_markdown_puts_lists_and_long_text_under_their_label() -> None:
    value = Everything(
        "reproduced", True, 3, ["open", "click\ntwice"], {"a": Finding("fail", "bad")}
    )

    assert markdown(laid_out(value)) == (
        "**result:** `reproduced`\n\n"
        "**ready:** `yes`\n\n"
        "**count:** 3\n\n"
        "**steps:**\n\n- open\n- click\n  twice\n\n"
        "**findings:**\n\n- **a:** `fail` bad\n\n"
        "**link:** none\n\n"
        "**either:** 0"
    )


def laid_out(value: object) -> Outline:
    adapter: TypeAdapter[object] = TypeAdapter(type(value))
    return outline(adapter.dump_python(value, mode="json"), adapter.json_schema())


def test_outline_lays_a_value_out_by_its_type() -> None:
    value = Everything(
        "reproduced", True, 3, ["open", "click"], {"a": Finding("fail", "bad")}
    )

    assert laid_out(value) == Fields(
        [
            ("result", Tag("reproduced")),
            ("ready", Tag("yes")),
            ("count", Text("3")),
            ("steps", Items([Text("open"), Text("click")])),
            (
                "findings",
                Fields(
                    [("a", Fields([("result", Tag("fail")), ("reason", Text("bad"))]))]
                ),
            ),
            ("link", Text("none")),
            ("either", Text("0")),
        ]
    )


@dataclass(frozen=True)
class Screens:
    before: Image
    after: Image | None
    others: dict[str, list[Image]]


BEFORE, AFTER, OTHER = (UUID(int=n) for n in range(1, 4))


def test_images_are_told_from_text_by_their_type() -> None:
    schema = TypeAdapter(Screens).json_schema()
    paths: JsonValue = {
        "before": "a.png",
        "after": None,
        "others": {"b.png": ["c.png"]},
    }

    replaced = map_images(paths, schema, lambda path: f"uploaded {path}")

    assert replaced == {
        "before": "uploaded a.png",
        "after": None,
        "others": {"b.png": ["uploaded c.png"]},
    }


def test_outline_and_markdown_show_images() -> None:
    value = Screens(Image(BEFORE), Image(AFTER), {"other": [Image(OTHER)]})

    node = laid_out(value)

    assert node == Fields(
        [
            ("before", Pictures([str(BEFORE)])),
            ("after", Pictures([str(AFTER)])),
            ("others", Fields([("other", Pictures([str(OTHER)]))])),
        ]
    )
    assert markdown(node).startswith("**before:** *(an image, shown in Fledge)*")
    assert markdown(laid_out(Note("Done.", [Image(BEFORE)]))) == (
        "Done.\n\n*(an image, shown in Fledge)*"
    )


def test_an_image_reaches_the_workflow_as_the_id_of_its_copy() -> None:
    demo = Evidence("Demo", Note)
    demo.recorded = Recorded({"body": "Done.", "images": [str(BEFORE)]}, "c" * 40)

    assert demo.latest() == Note("Done.", [Image(BEFORE)])


def test_outline_follows_a_type_that_contains_itself() -> None:
    leaf = Fields([("label", Text("leaf")), ("branches", Items([]))])

    assert laid_out(Tree("root", [Tree("leaf")])) == Fields(
        [("label", Text("root")), ("branches", Items([leaf]))]
    )
