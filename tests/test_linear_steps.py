import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from fledge.builtin.linear import say, steps
from fledge.builtin.linear.api import TOKEN_URL, Linear
from fledge.core import PullRequestState, WorkItem
from fledge.harnesses import Usage


@pytest.fixture(autouse=True)
def linear_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LINEAR_CLIENT_ID", "client-id")
    monkeypatch.setenv("LINEAR_CLIENT_SECRET", "client-secret")


@dataclass
class FakeContext:
    workspace: Path
    work: WorkItem = field(
        default_factory=lambda: WorkItem(
            external_id="uuid-7",
            title="Crash on empty input",
            body="It crashes.",
            url="https://linear.app/acme/issue/ENG-7",
            repo_url="https://github.com/acme/widgets.git",
            ref="ENG-7",
        )
    )
    run_id: UUID = field(default_factory=uuid4)
    logs: list[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        self.logs.append(message)

    def agent_event(self, message: str) -> None:
        self.logs.append(message)

    def claim_guidance(self) -> list[str]:
        return []

    def record_usage(self, agent: str, usage: Usage) -> None:
        del agent, usage

    def record_merge(self, at: datetime) -> None:
        del at

    def record_pull_request(self, url: str, state: PullRequestState) -> None:
        del url, state


@dataclass
class FakeLinear:
    """Answers every mutation with `answer` and records what was sent."""

    answer: dict[str, object]
    sent: list[tuple[str, dict[str, object]]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if str(request.url) == TOKEN_URL:
            return httpx.Response(200, json={"access_token": "token"})
        assert request.headers["Authorization"] == "Bearer token"
        body = json.loads(request.content)
        self.sent.append((body["query"], body["variables"]))
        return httpx.Response(200, json={"data": self.answer})


@pytest.fixture
def linear(monkeypatch: pytest.MonkeyPatch) -> FakeLinear:
    fake = FakeLinear({"commentCreate": {"success": True}})
    monkeypatch.setattr(
        steps, "Linear", lambda: Linear(httpx.MockTransport(fake.handle))
    )
    return fake


def test_say_comments_on_the_runs_issue(linear: FakeLinear, tmp_path: Path) -> None:
    ctx = FakeContext(tmp_path)

    say.execute(ctx, {"body": "Reproduced it in a failing test."})

    [(mutation, variables)] = linear.sent
    assert "commentCreate" in mutation
    assert variables == {"issue": "uuid-7", "body": "Reproduced it in a failing test."}
    assert ctx.logs == ["commented on ENG-7"]


def test_say_fails_when_linear_does_not_create_the_comment(
    linear: FakeLinear, tmp_path: Path
) -> None:
    linear.answer = {"commentCreate": {"success": False}}

    with pytest.raises(RuntimeError, match="did not create the comment"):
        say.execute(FakeContext(tmp_path), {"body": "hi"})
