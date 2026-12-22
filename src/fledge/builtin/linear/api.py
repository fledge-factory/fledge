"""What the Linear trigger and the Linear steps share to reach the API."""

import os
from collections.abc import Mapping

import httpx
from pydantic import BaseModel, Field, JsonValue

from fledge.triggers import TriggerCheckError

API_URL = "https://api.linear.app/graphql"
TOKEN_URL = "https://api.linear.app/oauth/token"  # noqa: S105 - an endpoint, not a credential
CLIENT_ID_ENV = "LINEAR_CLIENT_ID"
CLIENT_SECRET_ENV = "LINEAR_CLIENT_SECRET"  # noqa: S105 - the variable's name, not its value

_REJECTED = frozenset(
    {httpx.codes.BAD_REQUEST, httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN}
)


class MissingCredentialsError(RuntimeError):
    pass


class CredentialsRejectedError(TriggerCheckError):
    pass


class _GraphQLError(BaseModel):
    message: str


class Answer[DataT: BaseModel](BaseModel):
    data: DataT | None = None
    errors: list[_GraphQLError] = Field(default_factory=list)


class _Token(BaseModel):
    access_token: str


class Linear:
    """Queries Linear as the OAuth app named by LINEAR_CLIENT_ID.

    The app's credentials are read when this is constructed. `transport`
    exists so tests can replace the network.
    """

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        client_id = os.environ.get(CLIENT_ID_ENV)
        client_secret = os.environ.get(CLIENT_SECRET_ENV)
        if not client_id or not client_secret:
            raise MissingCredentialsError(
                f"{CLIENT_ID_ENV} and {CLIENT_SECRET_ENV} must both be set"
            )
        self._client_id = client_id
        self._client_secret = client_secret
        self._transport = transport
        self._token: str | None = None

    def _mint(self, client: httpx.Client) -> str:
        response = client.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "scope": "read,write",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
        )
        if response.status_code in _REJECTED:
            raise CredentialsRejectedError(
                f"Linear rejected {CLIENT_ID_ENV} and {CLIENT_SECRET_ENV} "
                f"(HTTP {response.status_code}). Check both, and that client "
                "credentials tokens are turned on for the OAuth app."
            )
        response.raise_for_status()
        return _Token.model_validate_json(response.content).access_token

    def _post(
        self, client: httpx.Client, document: str, variables: Mapping[str, JsonValue]
    ) -> httpx.Response:
        if self._token is None:
            self._token = self._mint(client)
        return client.post(
            API_URL,
            json={"query": document, "variables": dict(variables)},
            headers={"Authorization": f"Bearer {self._token}"},
        )

    def query[DataT: BaseModel](
        self,
        document: str,
        variables: Mapping[str, JsonValue],
        answer: type[Answer[DataT]],
    ) -> DataT:
        """Run one GraphQL document and return its data."""
        with httpx.Client(transport=self._transport) as client:
            response = self._post(client, document, variables)
            if response.status_code == httpx.codes.UNAUTHORIZED:
                # Tokens last 30 days and die early if the app's secret is
                # rotated or its scopes change, so one fresh token is tried.
                self._token = None
                response = self._post(client, document, variables)
        # Linear reports a rejected query as HTTP 400 with the reason in the body.
        if response.status_code != httpx.codes.BAD_REQUEST:
            response.raise_for_status()
        parsed = answer.model_validate_json(response.content)
        if parsed.errors or parsed.data is None:
            raise RuntimeError(
                "Linear rejected a query: "
                + "; ".join(error.message for error in parsed.errors)
            )
        return parsed.data
