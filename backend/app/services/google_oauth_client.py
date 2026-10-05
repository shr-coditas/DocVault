"""The Google OAuth 2.0 protocol, and nothing else.

Deliberately plain ``httpx`` rather than ``google-auth-oauthlib``. Item 1 needs
exactly three HTTP calls - exchange, refresh, revoke - and ``§3`` requires every
new client to be non-blocking. ``google_auth_oauthlib.flow.Flow`` is synchronous
(it sits on ``requests``), so using it would mean wrapping all three in
``asyncio.to_thread`` to reach an API surface this module covers in ~50 lines.
The heavier Google libraries are still the right answer for Item 3's Calendar
and Tasks resources, where hand-rolling would mean reimplementing real API
clients; they are not the right answer for three form posts.

This module holds no database session and no application state. It is the seam
the test suite replaces, so the suite never makes a network call.
"""

import base64
import hashlib
import secrets
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from pydantic import SecretStr

AUTHORIZATION_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
REVOCATION_ENDPOINT = "https://oauth2.googleapis.com/revoke"

# The two scopes Sub-slice 8A needs and no more. `calendar.events` can read and
# write events but cannot touch calendar settings or ACLs; the broader
# `.../auth/calendar` was rejected in Item 0 for exactly that reason.
CALENDAR_EVENTS_SCOPE = "https://www.googleapis.com/auth/calendar.events"
TASKS_SCOPE = "https://www.googleapis.com/auth/tasks"
REQUIRED_SCOPES = (CALENDAR_EVENTS_SCOPE, TASKS_SCOPE)

# Asking for these too so the UI can show *which* Google account is connected.
# They are consent-screen freebies rather than a widening of access.
IDENTITY_SCOPES = ("openid", "email")

REQUESTED_SCOPES = (*REQUIRED_SCOPES, *IDENTITY_SCOPES)

_TIMEOUT_SECONDS = 15.0


class GoogleOAuthError(Exception):
    """A token or revocation call failed.

    ``code`` is Google's own ``error`` field where there was one, otherwise a
    short local label. It is safe to log: Google's error codes carry no secret.
    """

    def __init__(self, code: str, detail: str | None = None) -> None:
        self.code = code
        super().__init__(detail or code)


class GoogleInvalidGrantError(GoogleOAuthError):
    """The refresh token is no longer usable.

    Its own type because it is the one failure with a defined product response:
    mark the credential ``needs_reconnect``. A Testing-mode consent screen
    expires refresh tokens after seven days, so this is an expected event on
    this project, not an exceptional one.
    """

    def __init__(self, detail: str | None = None) -> None:
        super().__init__("invalid_grant", detail)


@dataclass(frozen=True)
class PkcePair:
    verifier: SecretStr
    challenge: str


def generate_pkce_pair() -> PkcePair:
    """RFC 7636 S256. 43 characters, the minimum legal verifier length."""
    verifier = secrets.token_urlsafe(32)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return PkcePair(verifier=SecretStr(verifier), challenge=challenge)


@dataclass(frozen=True)
class GoogleTokens:
    """One token-endpoint response.

    ``refresh_token`` is ``None`` on a refresh-grant response (Google only ever
    issues one on the initial code exchange) and, notably, can also be ``None``
    on a code exchange when the user has consented before and
    ``prompt=consent`` was not sent - which is why the authorization URL always
    sends it.
    """

    access_token: SecretStr
    refresh_token: SecretStr | None
    granted_scopes: tuple[str, ...]
    account_email: str | None
    account_sub: str | None


class GoogleOAuthClient:
    def __init__(
        self,
        *,
        client_id: str,
        client_secret: SecretStr,
        redirect_uri: str,
    ) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._redirect_uri = redirect_uri

    def authorization_url(self, *, state: str, code_challenge: str) -> str:
        params = {
            "client_id": self._client_id,
            "redirect_uri": self._redirect_uri,
            "response_type": "code",
            "scope": " ".join(REQUESTED_SCOPES),
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
            # Without both of these Google returns no refresh token on a repeat
            # consent, and a connection that works until the access token
            # expires an hour later is worse than one that fails immediately.
            "access_type": "offline",
            "prompt": "consent",
            "include_granted_scopes": "true",
        }
        return f"{AUTHORIZATION_ENDPOINT}?{urlencode(params)}"

    async def exchange_code(self, code: str, code_verifier: SecretStr) -> GoogleTokens:
        return await self._token_request(
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": self._redirect_uri,
                "code_verifier": code_verifier.get_secret_value(),
            }
        )

    async def refresh_access_token(self, refresh_token: SecretStr) -> GoogleTokens:
        return await self._token_request(
            {
                "grant_type": "refresh_token",
                "refresh_token": refresh_token.get_secret_value(),
            }
        )

    async def revoke(self, token: SecretStr) -> None:
        """Best-effort revocation at Google.

        Google answers 400 ``invalid_token`` for a token that is already dead,
        which is the outcome we wanted anyway - so that case is success, not an
        error. Anything else raises and the caller decides whether to keep the
        row.
        """
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as http:
            try:
                response = await http.post(
                    REVOCATION_ENDPOINT,
                    data={"token": token.get_secret_value()},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            except httpx.HTTPError as exc:
                raise GoogleOAuthError("network_error", str(exc)) from exc

        if response.is_success:
            return
        if _error_code(response) == "invalid_token":
            return
        raise GoogleOAuthError(_error_code(response), "revocation failed")

    async def _token_request(self, form: dict[str, str]) -> GoogleTokens:
        payload = {
            **form,
            "client_id": self._client_id,
            "client_secret": self._client_secret.get_secret_value(),
        }
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as http:
            try:
                response = await http.post(
                    TOKEN_ENDPOINT,
                    data=payload,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            except httpx.HTTPError as exc:
                raise GoogleOAuthError("network_error", str(exc)) from exc

        if not response.is_success:
            code = _error_code(response)
            if code == "invalid_grant":
                raise GoogleInvalidGrantError("refresh token rejected by Google")
            raise GoogleOAuthError(code, "token endpoint returned an error")

        try:
            body: dict[str, Any] = response.json()
        except ValueError as exc:
            raise GoogleOAuthError("malformed_response", "token endpoint sent non-JSON") from exc

        access_token = body.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise GoogleOAuthError("malformed_response", "token endpoint sent no access_token")

        refresh_token = body.get("refresh_token")
        email, subject = _identity_from_id_token(body.get("id_token"))
        scope = body.get("scope")
        return GoogleTokens(
            access_token=SecretStr(access_token),
            refresh_token=SecretStr(refresh_token) if isinstance(refresh_token, str) else None,
            granted_scopes=tuple(scope.split()) if isinstance(scope, str) else (),
            account_email=email,
            account_sub=subject,
        )


def _error_code(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return f"http_{response.status_code}"
    code = body.get("error") if isinstance(body, dict) else None
    return code if isinstance(code, str) and code else f"http_{response.status_code}"


def _identity_from_id_token(id_token: object) -> tuple[str | None, str | None]:
    """Read ``email``/``sub`` out of the id_token without verifying its signature.

    Safe here, and only here: this token came back over TLS on our own direct
    POST to Google's token endpoint, with no third party in between - which is
    precisely the case Google's own documentation says needs no verification.
    An id_token arriving any other way must be verified. Failure is non-fatal;
    the account label is a nicety, not an authorization input.
    """
    if not isinstance(id_token, str):
        return None, None
    try:
        claims = jwt.decode(id_token, options={"verify_signature": False})
    except jwt.PyJWTError:
        return None, None
    email = claims.get("email")
    subject = claims.get("sub")
    return (
        email if isinstance(email, str) else None,
        subject if isinstance(subject, str) else None,
    )
