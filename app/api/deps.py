"""
deps.py — Shared request dependencies.

CLIENT ID (anonymous library and history):
  Until accounts exist, the browser creates a random id once, keeps it in
  localStorage, and sends it as `X-Client-Id` with every request. Uploads
  and queries are stored with it, and only that client can read them back.

  The id works like a password: whoever has it can open that library, so
  never log it or return it in a response. It can't be recovered either; a
  visitor who clears their browser data loses access. Real accounts would
  replace it with a signed-in user's id.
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
    """Client id when sent. Without one, only the sample documents are visible."""
    return x_client_id


def required_client_id(x_client_id: Annotated[str, ClientIdHeader]) -> str:
    """For uploads, deletes and history, which always belong to someone."""
    return x_client_id
