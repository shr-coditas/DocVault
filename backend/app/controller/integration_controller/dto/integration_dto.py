"""Response models for the Google integration routes.

No field here holds a token, an authorization code, or a state value, and none
should ever be added. The connection is described by *what it can do* - which
scopes were granted, whose account it is, whether it still works - which is
everything a UI needs and nothing an attacker can use.
"""

from datetime import datetime

from pydantic import BaseModel


class GoogleAuthorizationOut(BaseModel):
    """The consent URL for the caller's browser to visit.

    The embedded ``state`` is a short-lived single-use token bound to the
    authenticated caller, so handing this URL to anyone else buys them nothing
    but a consent screen that connects the account to *this* user.
    """

    authorization_url: str


class GoogleConnectionOut(BaseModel):
    connected: bool
    status: str | None = None
    granted_scopes: list[str] = []
    google_account_email: str | None = None
    # Surfaced separately from `status` so the UI can branch on a boolean: a
    # connected-but-stale credential still needs a "Reconnect" button, not the
    # "Connect" one an absent credential gets.
    needs_reconnect: bool = False
    connected_at: datetime | None = None
