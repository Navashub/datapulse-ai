"""
deps.py — Shared request dependencies.

CLIENT ID (anonymous history scope):
  Until accounts exist, the browser creates a random id once, keeps it in
  localStorage, and sends it as `X-Client-Id` with every request. Queries
  are logged with it, and GET /queries returns only that client's rows.

  It's a scope, not a secret-proof identity: it keeps one visitor's
  questions out of another's history list. Real per-user ownership comes
  with authentication, where a signed-in user's id replaces this.
"""

from typing import Annotated

from fastapi import Header

# Random ids only: UUIDs and similar. Rejects anything that could be abused
# as free text in logs.
CLIENT_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

ClientIdHeader = Header(
    alias="X-Client-Id",
    pattern=CLIENT_ID_PATTERN,
    description="Anonymous browser id (8-64 letters, digits, - or _), e.g. a UUID",
)


def optional_client_id(x_client_id: Annotated[str | None, ClientIdHeader] = None) -> str | None:
    """Client id when sent; questions without one are logged but appear in no history."""
    return x_client_id


def required_client_id(x_client_id: Annotated[str, ClientIdHeader]) -> str:
    """History endpoints need to know whose history to return."""
    return x_client_id
