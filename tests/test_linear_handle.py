import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from fledge import tools
from fledge.agents import Agent
from fledge.builtin import linear
from fledge.builtin.harnesses import ClaudeCode
from fledge.builtin.linear import LinearIssue, issues
from fledge.builtin.linear.api import TOKEN_URL, Linear
from fledge.builtin.triggers import LinearIssues
from fledge.core import Repo, WorkItem
from fledge.handles import work_item_key
from fledge.sessions import Session
from fledge.tools import Tool

SINCE = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
ISSUE = LinearIssue("uuid-7", "ENG-7", "https://linear.app/acme/issue/ENG-7")


@pytest.fixture(autouse=True)
def linear_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LINEAR_CLIENT_ID", "client-id")
    monkeypatch.setenv("LINEAR_CLIENT_SECRET", "client-secret")


@dataclass
class FakeLinear:
    """Answers every query with the entry of `answer` it names and records
    what was sent."""

    answer: dict[str, object]
    sent: list[tuple[str, dict[str, object]]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return httpx.Response(200, json={"access_token": "token"})
        assert request.headers["Authorization"] == "Bearer token"
        body = json.loads(request.content)
        self.sent.append((body["query"], body["variables"]))
        data = {
            name: value
            for name, value in self.answer.items()
            if f"{name}(" in body["query"]
        }
        return httpx.Response(200, json={"data": data})


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLinear:
    states = [
        {"id": "s1", "name": "Todo"},
        {"id": "s2", "name": "In Progress"},
        {"id": "s3", "name": "In Review"},
    ]
    fake = FakeLinear(
        {
            "commentCreate": {"success": True},
            "issue": {"team": {"states": {"nodes": states}}},
            "issueUpdate": {"success": True},
        }
    )
    monkeypatch.setattr(
        issues, "Linear", lambda: Linear(httpx.MockTransport(fake.handle))
    )
    return fake


def named(name: str) -> Tool:
    [tool] = [tool for tool in ISSUE.tools(session()) if tool.name == name]
    return tool


def session() -> Session:
    repo = Repo(
        "https://github.com/acme/widgets", Path("/w/repos/widgets"), "b", "main"
    )
    return Session(Agent("fixer", ClaudeCode()), repo, "fixer", SINCE)


def test_issue_is_the_handle_of_the_triggers_work_item() -> None:
    work = WorkItem(
        external_id="uuid-7",
        title="Crash on empty input",
        body="It crashes.",
        url="https://linear.app/acme/issue/ENG-7",
        repo_url="https://github.com/acme/widgets.git",
        ref="ENG-7",
    )
    source = LinearIssues(team="ENG", label="fledge", repo="acme/widgets").source

    found = linear.issue(work)

    assert found == ISSUE
    # The poller files the trigger's comments under this key, which is how
    # they reach a session connected to the issue.
    assert found.key == work_item_key(source.kind, work.external_id)


def test_the_agents_comment_tool_posts_on_the_issue(fake: FakeLinear) -> None:
    tool = named("comment_on_issue")

    result = tools.run(tool, {"body": "Which timezone should the report use?"})

    assert tool.name == "comment_on_issue"
    assert tool.handle == ISSUE.key
    [(mutation, variables)] = fake.sent
    assert "commentCreate" in mutation
    assert variables == {
        "issue": "uuid-7",
        "body": "Which timezone should the report use?",
    }
    assert result.text == "commented on ENG-7"


def test_the_agent_cannot_choose_which_issue_it_comments_on(fake: FakeLinear) -> None:
    with pytest.raises(ValueError, match="takes no argument 'issue'"):
        tools.run(named("comment_on_issue"), {"body": "hi", "issue": {"id": "x"}})
    with pytest.raises(ValueError, match="takes no argument 'issue'"):
        tools.run(named("set_issue_status"), {"status": "Todo", "issue": {"id": "x"}})
    assert fake.sent == []


def test_the_comment_tool_fails_when_linear_does_not_create_the_comment(
    fake: FakeLinear,
) -> None:
    fake.answer["commentCreate"] = {"success": False}

    with pytest.raises(RuntimeError, match="did not create the comment on ENG-7"):
        tools.run(named("comment_on_issue"), {"body": "hi"})


def test_the_status_tool_moves_the_issue_to_the_teams_status_of_that_name(
    fake: FakeLinear,
) -> None:
    tool = named("set_issue_status")

    result = tools.run(tool, {"status": "in review"})

    assert tool.handle == ISSUE.key
    assert [variables for _, variables in fake.sent] == [
        {"issue": "uuid-7"},
        {"issue": "uuid-7", "state": "s3"},
    ]
    assert result.text == "moved ENG-7 to In Review"


def test_the_status_tool_lists_the_teams_statuses_when_none_has_that_name(
    fake: FakeLinear,
) -> None:
    with pytest.raises(
        ValueError, match="'Shipped'; it has: In Progress, In Review, Todo"
    ):
        tools.run(named("set_issue_status"), {"status": "Shipped"})
    assert len(fake.sent) == 1


def test_the_handle_leaves_hearing_the_issue_to_the_trigger() -> None:
    assert ISSUE.events(session(), SINCE) == []
