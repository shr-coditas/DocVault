"""Connecting a DocVault user's own Google account.

Not under ``/workspaces/{id}``: a Google connection belongs to a person, not to
a workspace, so there is no RBAC permission to guard here - only authentication.

The callback is the one route in this application with **no** authentication,
and that is forced rather than chosen. Streamlit authenticates with a bearer
header; a browser following Google's redirect cannot send one. The caller's
identity therefore travels in the signed, expiring, single-use ``state``, which
is the only thing the callback trusts.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import RedirectResponse

from app.config import get_settings
from app.controller.integration_controller import integration_controller
from app.controller.integration_controller.dto.integration_dto import (
    GoogleAuthorizationOut,
    GoogleConnectionOut,
)
from app.dependencies import CurrentUser, DbSession
from app.services.google_oauth_service import GoogleOAuthService, build_google_oauth_service

router = APIRouter(prefix="/integrations/google", tags=["integrations"])


def get_google_oauth_service(db: DbSession) -> GoogleOAuthService:
    return build_google_oauth_service(db, get_settings())


ServiceDep = Annotated[GoogleOAuthService, Depends(get_google_oauth_service)]


@router.get("/authorize")
async def authorize(user: CurrentUser, service: ServiceDep) -> GoogleAuthorizationOut:
    """The consent URL to open, not a redirect - see the controller for why."""
    return await integration_controller.authorize(user, service)


@router.get("/oauth/callback", response_class=RedirectResponse)
async def oauth_callback(
    service: ServiceDep,
    code: Annotated[str | None, Query()] = None,
    state: Annotated[str | None, Query()] = None,
    error: Annotated[str | None, Query()] = None,
) -> RedirectResponse:
    """Unauthenticated by necessity; trusts only the signed ``state``.

    Always redirects, never renders. Success and every kind of failure both
    return the user to the app with a flag saying which - nothing that came back
    from Google is echoed into the URL.
    """
    target = await integration_controller.callback(
        code=code,
        state=state,
        error=error,
        service=service,
        success_redirect=get_settings().google_oauth_success_redirect,
    )
    return RedirectResponse(target, status_code=status.HTTP_302_FOUND)


@router.get("/status")
async def connection_status(user: CurrentUser, service: ServiceDep) -> GoogleConnectionOut:
    return await integration_controller.connection_status(user.id, service)


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def disconnect(user: CurrentUser, service: ServiceDep) -> None:
    """Revokes the grant at Google before dropping the row."""
    await integration_controller.disconnect(user, service)
