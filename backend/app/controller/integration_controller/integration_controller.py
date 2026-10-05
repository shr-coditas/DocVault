"""Thin mapping between the integration routes and ``GoogleOAuthService``."""

import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.controller.integration_controller.dto.integration_dto import (
    GoogleAuthorizationOut,
    GoogleConnectionOut,
)
from app.models.user import User
from app.services.google_oauth_service import GoogleOAuthService


async def authorize(actor: User, service: GoogleOAuthService) -> GoogleAuthorizationOut:
    return GoogleAuthorizationOut(authorization_url=await service.authorization_url(actor))


async def callback(
    *,
    code: str | None,
    state: str | None,
    error: str | None,
    service: GoogleOAuthService,
    success_redirect: str,
) -> str:
    """Runs the exchange and returns the URL to send the browser back to.

    Returns a string rather than a response so the router owns the HTTP shape,
    the way every other controller here returns a DTO rather than a response.
    """
    result = await service.complete_callback(code=code, state=state, error=error)
    flag = {"google": "connected"} if result.connected else {"google": "error"}
    if result.reason:
        flag["reason"] = result.reason
    return _with_query(success_redirect, flag)


async def connection_status(user_id: uuid.UUID, service: GoogleOAuthService) -> GoogleConnectionOut:
    status = await service.status(user_id)
    return GoogleConnectionOut(
        connected=status.connected,
        status=status.status,
        granted_scopes=list(status.granted_scopes),
        google_account_email=status.google_account_email,
        needs_reconnect=status.needs_reconnect,
        connected_at=status.connected_at,
    )


async def disconnect(actor: User, service: GoogleOAuthService) -> None:
    await service.disconnect(actor)


def _with_query(url: str, params: dict[str, str]) -> str:
    """Append params, preserving any the configured redirect already carries.

    Naive concatenation would produce a second ``?`` on a redirect target that
    already has a query string, and silently break the return trip.
    """
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query))
    query.update(params)
    return urlunsplit(parts._replace(query=urlencode(query)))
