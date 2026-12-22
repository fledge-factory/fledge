import json
from collections.abc import Callable
from datetime import UTC, datetime
from urllib.parse import parse_qs

import httpx
import pytest

from fledge.builtin.linear.api import TOKEN_URL, MissingCredentialsError
from fledge.builtin.triggers import LinearIssues
from fledge.builtin.triggers.linear import LinearIssuesTrigger
from fledge.core import WorkItem
from fledge.triggers import Comment, Trigger, TriggerCheckError

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture(autouse=True)
def linear_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LINEAR_CLIENT_ID", "client-id")
    monkeypatch.setenv("LINEAR_CLIENT_SECRET", "client-secret")


def minting(handler: Handler, mints: list[httpx.Request] | None = None) -> Handler:
    """Answer token requests with token-1, token-2, ... and pass the rest on."""
    seen: list[httpx.Request] = [] if mints is None else mints

    def route(request: httpx.Request) -> httpx.Response:
        if str(request.url) != TOKEN_URL:
            return handler(request)
        seen.append(request)
        return httpx.Response(200, json={"access_token": f"token-{len(seen)}"})

    return route


def make_trigger(handler: Handler, status: str | None = None) -> LinearIssuesTrigger:
    return LinearIssuesTrigger(
        team="ENG",
        label="fledge",
        repo="acme/widgets",
        status=status,
        transport=httpx.MockTransport(minting(handler)),
    )


def variables(request: httpx.Request) -> dict[str, object]:
    body = json.loads(request.content)
    assert isinstance(body, dict)
    found = body["variables"]
    assert isinstance(found, dict)
    return found


def page(nodes: list[dict[str, object]], end_cursor: str | None = None) -> object:
    return {
        "pageInfo": {"hasNextPage": end_cursor is not None, "endCursor": end_cursor},
        "nodes": nodes,
    }


def issue(number: int, description: str | None = "text") -> dict[str, object]:
    return {
        "id": f"uuid-{number}",
        "identifier": f"ENG-{number}",
        "title": f"Issue {number}",
        "description": description,
        "url": f"https://linear.app/acme/issue/ENG-{number}",
    }


def test_spec_starts_a_trigger() -> None:
    trigger = LinearIssues(team="ENG", label="fledge", repo="acme/widgets").start()
    assert isinstance(trigger, Trigger)


@pytest.mark.parametrize(
    ("team", "label", "repo"),
    [("", "fledge", "acme/widgets"), ("ENG", "", "acme/widgets"), ("ENG", "x", "acme")],
)
def test_spec_rejects_bad_arguments(team: str, label: str, repo: str) -> None:
    with pytest.raises(ValueError, match="must be"):
        LinearIssues(team=team, label=label, repo=repo)


def test_spec_rejects_an_empty_status() -> None:
    with pytest.raises(ValueError, match="status must be"):
        LinearIssues(team="ENG", label="fledge", repo="acme/widgets", status="")


@pytest.mark.parametrize("missing", ["LINEAR_CLIENT_ID", "LINEAR_CLIENT_SECRET"])
def test_missing_credentials_raise(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.delenv(missing)
    with pytest.raises(MissingCredentialsError, match=missing):
        LinearIssuesTrigger(team="ENG", label="fledge", repo="acme/widgets")


def test_queries_carry_a_token_minted_once_from_the_apps_credentials() -> None:
    mints: list[httpx.Request] = []
    queries: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        queries.append(request)
        return httpx.Response(200, json={"data": {"issues": page([])}})

    trigger = LinearIssuesTrigger(
        team="ENG",
        label="fledge",
        repo="acme/widgets",
        transport=httpx.MockTransport(minting(handler, mints)),
    )
    trigger.poll()
    trigger.poll()

    assert [parse_qs(mint.content.decode()) for mint in mints] == [
        {
            "grant_type": ["client_credentials"],
            "scope": ["read,write"],
            "client_id": ["client-id"],
            "client_secret": ["client-secret"],
        }
    ]
    assert [query.headers["Authorization"] for query in queries] == [
        "Bearer token-1",
        "Bearer token-1",
    ]


def test_a_refused_token_is_replaced_and_the_query_retried_once() -> None:
    tokens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        tokens.append(request.headers["Authorization"])
        if len(tokens) == 1:
            return httpx.Response(401)
        return httpx.Response(200, json={"data": {"issues": page([])}})

    assert make_trigger(handler).poll() == []
    assert tokens == ["Bearer token-1", "Bearer token-2"]


def test_a_token_refused_twice_is_an_error() -> None:
    with pytest.raises(httpx.HTTPStatusError):
        make_trigger(lambda request: httpx.Response(401)).poll()


def test_poll_asks_for_the_team_and_label_and_follows_pages() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if variables(request)["after"] == "cursor-1":
            issues = page([issue(2, description=None)])
        else:
            issues = page([issue(1)], end_cursor="cursor-1")
        return httpx.Response(200, json={"data": {"issues": issues}})

    items = make_trigger(handler).poll()

    assert items == [
        WorkItem(
            external_id="uuid-1",
            title="Issue 1",
            body="text",
            url="https://linear.app/acme/issue/ENG-1",
            repo_url="https://github.com/acme/widgets.git",
            ref="ENG-1",
        ),
        WorkItem(
            external_id="uuid-2",
            title="Issue 2",
            body="",
            url="https://linear.app/acme/issue/ENG-2",
            repo_url="https://github.com/acme/widgets.git",
            ref="ENG-2",
        ),
    ]
    first = requests[0]
    assert str(first.url) == "https://api.linear.app/graphql"
    assert variables(first) == {
        "team": "ENG",
        "label": "fledge",
        "state": {"type": {"nin": ["completed", "canceled"]}},
        "after": None,
    }


def test_poll_with_a_status_asks_for_issues_in_it() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": {"issues": page([])}})

    make_trigger(handler, status="Ready").poll()

    assert variables(requests[0])["state"] == {"name": {"eq": "Ready"}}


def test_poll_guidance_asks_since_and_returns_only_peoples_comments() -> None:
    since = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "comments" not in json.loads(request.content)["query"]:
            return httpx.Response(200, json={"data": {"viewer": {"id": "app"}}})
        seen.append(request)
        comments = page(
            [
                {"id": "c1", "body": "do this", "user": {"id": "u1", "name": "Alice"}},
                {"id": "c2", "body": "synced", "user": None},
                {"id": "c3", "body": "On it", "user": {"id": "app", "name": "fledge"}},
            ]
        )
        return httpx.Response(200, json={"data": {"issue": {"comments": comments}}})

    comments = make_trigger(handler).poll_guidance("uuid-5", since)

    assert comments == [Comment(external_id="c1", author="Alice", body="do this")]
    assert variables(seen[0]) == {
        "id": "uuid-5",
        "since": "2026-01-01T12:00:00+00:00",
        "after": None,
    }


def test_http_error_propagates() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502)

    with pytest.raises(httpx.HTTPStatusError):
        make_trigger(handler).poll()


def test_rejected_query_reports_linears_reason() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"errors": [{"message": "bad filter"}]})

    with pytest.raises(RuntimeError, match="bad filter"):
        make_trigger(handler).poll()


def team(*statuses: str) -> dict[str, object]:
    return {"id": "team-1", "states": {"nodes": [{"name": name} for name in statuses]}}


def teams(nodes: list[dict[str, object]]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        assert variables(request) == {"team": "ENG"}
        return httpx.Response(
            200, json={"data": {"viewer": {"id": "app"}, "teams": {"nodes": nodes}}}
        )

    return handler


def test_check_passes_when_the_app_can_see_the_team() -> None:
    make_trigger(teams([team("Backlog")])).check()


def test_check_fails_when_the_team_has_no_such_status() -> None:
    handler = teams([team("Todo", "Backlog")])

    make_trigger(handler, status="Todo").check()
    with pytest.raises(TriggerCheckError, match="'Ready'; it has: Backlog, Todo"):
        make_trigger(handler, status="Ready").check()


def test_check_asks_for_one_team() -> None:
    # Linear multiplies the page sizes of nested lists and refuses the query
    # as too complex when the statuses are asked for on a full page of teams.
    queries: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        queries.append(json.loads(request.content)["query"])
        return teams([team("Ready")])(request)

    make_trigger(handler).check()

    assert "teams(filter: {key: {eq: $team}}, first: 1)" in queries[0]


def test_check_fails_when_the_app_cannot_see_the_team() -> None:
    with pytest.raises(TriggerCheckError, match="cannot see a team with key 'ENG'"):
        make_trigger(teams([])).check()


@pytest.mark.parametrize("status", [400, 401])
def test_check_fails_when_linear_rejects_the_credentials(status: int) -> None:
    trigger = LinearIssuesTrigger(
        team="ENG",
        label="fledge",
        repo="acme/widgets",
        transport=httpx.MockTransport(lambda request: httpx.Response(status)),
    )
    with pytest.raises(TriggerCheckError, match="rejected LINEAR_CLIENT_ID"):
        trigger.check()
