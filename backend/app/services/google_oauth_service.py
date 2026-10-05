"""Per-user Google account connection: consent, callback, status, disconnect.

Owns the transaction. Holds the only code that decides what a failed Google
call means for a stored credential.

Three properties this module is responsible for, none of them obvious from the
call sites:

* **Only a refresh token is persisted.** Access tokens are minted per use and
  never written down, so a database compromise yields something that still
  requires our client secret to become useful.
* **Nothing secret leaves this layer.** Tokens are ``SecretStr`` the whole way
  through, no response model carries one, and the log lines below record
  Google's error *codes* and never its payloads.
* **The callback cannot raise.** It is reached by a browser redirect, so an
  exception there would show the user a JSON problem document on an API host
  instead of returning them to the app. Every failure becomes a
  :class:`CallbackResult` with a reason, and the controller turns that into a
  redirect.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import jwt
import structlog
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.exceptions import ConflictError, NotFoundError, ServiceUnavailableError
from app.models.google_oauth import GoogleOAuthCredential, GoogleOAuthState, GoogleOAuthStatus
from app.models.user import User
from app.repository.google_oauth_repository import (
    GoogleOAuthCredentialRepository,
    GoogleOAuthStateRepository,
)
from app.services.audit_service import AuditService
from app.services.google_oauth_client import (
    REQUIRED_SCOPES,
    GoogleInvalidGrantError,
    GoogleOAuthClient,
    GoogleOAuthError,
    generate_pkce_pair,
)
from app.utils.security import create_oauth_state_token, decode_oauth_state_token
from app.utils.token_crypto import (
    TokenCipher,
    TokenDecryptionError,
    TokenEncryptionUnavailableError,
    get_token_cipher,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class CallbackResult:
    """What the browser should be told, without telling it anything sensitive."""

    connected: bool
    reason: str | None = None


@dataclass(frozen=True)
class ConnectionStatus:
    connected: bool
    status: str | None = None
    granted_scopes: tuple[str, ...] = ()
    google_account_email: str | None = None
    connected_at: datetime | None = None

    @property
    def needs_reconnect(self) -> bool:
        return self.status == GoogleOAuthStatus.NEEDS_RECONNECT


class GoogleOAuthService:
    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        client: GoogleOAuthClient | None,
        cipher: TokenCipher | None,
    ) -> None:
        self.session = session
        self.settings = settings
        # Both are None when the deployment has no Google credentials
        # configured. Carried as Optional rather than raising in the dependency
        # factory so `status` still answers "not connected" instead of 503 -
        # the UI needs to render *something* on an unconfigured install.
        self._client = client
        self._cipher = cipher
        self.credentials = GoogleOAuthCredentialRepository(session)
        self.states = GoogleOAuthStateRepository(session)
        self.audit = AuditService(session)

    # -- connect ---------------------------------------------------------

    async def authorization_url(self, actor: User) -> str:
        """Mint a single-use state, then return the consent URL to the caller.

        Returns the URL rather than a 302 on purpose: this endpoint is called
        with a bearer token by Streamlit, which needs the string to put behind a
        link button. A redirect here would be followed by the API client, not
        the user's browser, and consent would never be seen.
        """
        client, cipher = self._require_configured()
        now = datetime.now(UTC)
        await self.states.delete_expired(now)

        pkce = generate_pkce_pair()
        state_id = uuid.uuid4()
        token, expires_at = create_oauth_state_token(
            state_id,
            actor.id,
            self.settings.jwt_secret,
            self.settings.google_oauth_state_ttl_seconds,
        )
        self.states.add(
            GoogleOAuthState(
                id=state_id,
                user_id=actor.id,
                encrypted_code_verifier=cipher.encrypt(pkce.verifier),
                expires_at=expires_at,
            )
        )
        await self.session.commit()
        return client.authorization_url(state=token, code_challenge=pkce.challenge)

    async def complete_callback(
        self,
        *,
        code: str | None,
        state: str | None,
        error: str | None,
    ) -> CallbackResult:
        if error:
            # The user pressed Cancel, most often. Nothing was minted, nothing
            # to clean up - the state simply expires unused.
            return CallbackResult(False, reason=error)
        if not state:
            return CallbackResult(False, reason="invalid_state")
        if not code:
            return CallbackResult(False, reason="missing_code")

        if self._client is None or self._cipher is None:
            return CallbackResult(False, reason="not_configured")
        client, cipher = self._client, self._cipher

        try:
            state_id, user_id = decode_oauth_state_token(state, self.settings.jwt_secret)
        except jwt.PyJWTError:
            # Forged, tampered, expired, or an access token in the wrong slot.
            # All one answer: we will not say which, and no row was touched.
            logger.warning("google_oauth.state_rejected")
            return CallbackResult(False, reason="invalid_state")

        now = datetime.now(UTC)
        claimed = await self.states.consume(state_id, now)
        if claimed is None or claimed.user_id != user_id:
            # Already used, expired server-side, or signed for a row that says
            # someone else. A correctly-signed state whose row disagrees is the
            # more alarming case, but it gets the same reply.
            logger.warning("google_oauth.state_unusable")
            return CallbackResult(False, reason="invalid_state")
        # Committed before any network call so that a failed exchange cannot
        # un-consume the state: rolling the claim back would make it replayable,
        # which is the whole property this row exists to provide.
        await self.session.commit()

        try:
            verifier = cipher.decrypt(claimed.encrypted_code_verifier)
        except TokenDecryptionError:
            # The key changed between authorize and callback. Nothing to mark
            # needs_reconnect - there is no credential yet.
            logger.warning("google_oauth.verifier_undecryptable")
            return CallbackResult(False, reason="encryption_unavailable")

        try:
            tokens = await client.exchange_code(code, verifier)
        except GoogleOAuthError as exc:
            logger.warning("google_oauth.exchange_failed", code=exc.code)
            return CallbackResult(False, reason="exchange_failed")

        missing = [scope for scope in REQUIRED_SCOPES if scope not in tokens.granted_scopes]
        if missing:
            # Granular consent: the user un-ticked one of the two boxes. Storing
            # a half-granted credential would defer the failure to the moment a
            # tool runs, so nothing is stored and they are sent back to retry.
            logger.info("google_oauth.scopes_declined", missing=len(missing))
            return CallbackResult(False, reason="missing_scopes")

        if tokens.refresh_token is None:
            # Should not happen - the authorization URL sends prompt=consent and
            # access_type=offline precisely to force one - but a connection with
            # no refresh token silently dies in an hour, so refuse it loudly.
            logger.warning("google_oauth.no_refresh_token")
            return CallbackResult(False, reason="no_refresh_token")

        await self.credentials.upsert(
            user_id=user_id,
            encrypted_refresh_token=cipher.encrypt(tokens.refresh_token),
            granted_scopes=" ".join(tokens.granted_scopes),
            google_account_email=tokens.account_email,
            google_account_sub=tokens.account_sub,
            status=GoogleOAuthStatus.ACTIVE,
        )
        self.audit.record(
            action="google_oauth.connected",
            resource_type="google_oauth_credential",
            actor_id=user_id,
            google_account_email=tokens.account_email,
            granted_scopes=sorted(tokens.granted_scopes),
        )
        await self.session.commit()
        return CallbackResult(True)

    # -- inspect and disconnect ------------------------------------------

    async def status(self, user_id: uuid.UUID) -> ConnectionStatus:
        credential = await self.credentials.get_for_user(user_id)
        if credential is None:
            return ConnectionStatus(connected=False)
        return ConnectionStatus(
            connected=True,
            status=credential.status,
            granted_scopes=tuple(credential.granted_scopes.split()),
            google_account_email=credential.google_account_email,
            connected_at=credential.created_at,
        )

    async def disconnect(self, actor: User) -> None:
        """Revoke at Google first, then delete the row.

        Order matters: deleting first would destroy the only copy of the token
        needed to revoke, leaving a live grant on the user's Google account that
        DocVault can no longer withdraw and the user would have to find by hand
        in their account settings.

        A revocation that fails for a reason other than "already invalid" leaves
        the row in place and surfaces as a 503, so the user can retry rather
        than be told they are disconnected while the grant still stands.
        """
        credential = await self._require_credential(actor.id)
        cipher = self._require_cipher()

        try:
            refresh_token = cipher.decrypt(credential.encrypted_refresh_token)
        except TokenDecryptionError:
            # Unrecoverable ciphertext: we cannot revoke what we cannot read.
            # Deleting is still the right outcome - the row is inert, and the
            # user is told to revoke in Google's own settings if they care.
            logger.warning("google_oauth.disconnect_undecryptable")
            refresh_token = None

        if refresh_token is not None:
            client = self._require_client()
            try:
                await client.revoke(refresh_token)
            except GoogleOAuthError as exc:
                logger.warning("google_oauth.revoke_failed", code=exc.code)
                raise ServiceUnavailableError(
                    "could not revoke the Google grant; nothing was changed"
                ) from exc

        await self.credentials.delete_for_user(actor.id)
        self.audit.record(
            action="google_oauth.disconnected",
            resource_type="google_oauth_credential",
            actor_id=actor.id,
            revoked_at_google=refresh_token is not None,
        )
        await self.session.commit()

    # -- token minting, for the Item 3 tools ------------------------------

    async def access_token(self, user_id: uuid.UUID) -> SecretStr:
        """A fresh access token, minted from the stored refresh token.

        Never cached and never persisted. Any failure that means "this
        credential is finished" flips the row to ``needs_reconnect`` so the UI
        can say so, rather than failing the same way on every future turn.
        """
        credential = await self._require_credential(user_id)
        cipher = self._require_cipher()
        client = self._require_client()

        try:
            refresh_token = cipher.decrypt(credential.encrypted_refresh_token)
        except TokenDecryptionError:
            # The encryption key was rotated or lost. Not a crash: the stored
            # token is simply gone, and reconnecting is the whole remedy.
            logger.warning("google_oauth.refresh_token_undecryptable")
            await self._mark_needs_reconnect(user_id)
            raise ConflictError("your Google connection needs to be set up again") from None

        try:
            tokens = await client.refresh_access_token(refresh_token)
        except GoogleInvalidGrantError:
            # Revoked in Google's settings, or - on a Testing-mode consent
            # screen - simply seven days old.
            logger.info("google_oauth.refresh_token_rejected")
            await self._mark_needs_reconnect(user_id)
            raise ConflictError("your Google connection needs to be set up again") from None
        except GoogleOAuthError as exc:
            # A network blip or a Google outage says nothing about the
            # credential, so the row is left alone and the caller can retry.
            logger.warning("google_oauth.refresh_failed", code=exc.code)
            raise ServiceUnavailableError("Google could not be reached") from exc

        return tokens.access_token

    async def _mark_needs_reconnect(self, user_id: uuid.UUID) -> None:
        await self.credentials.set_status(user_id, GoogleOAuthStatus.NEEDS_RECONNECT)
        await self.session.commit()

    # -- guards ----------------------------------------------------------

    async def _require_credential(self, user_id: uuid.UUID) -> GoogleOAuthCredential:
        credential = await self.credentials.get_for_user(user_id)
        if credential is None:
            raise NotFoundError("no Google account is connected")
        return credential

    def _require_client(self) -> GoogleOAuthClient:
        if self._client is None:
            raise ServiceUnavailableError("Google integration is not configured")
        return self._client

    def _require_cipher(self) -> TokenCipher:
        if self._cipher is None:
            raise ServiceUnavailableError("Google integration is not configured")
        return self._cipher

    def _require_configured(self) -> tuple[GoogleOAuthClient, TokenCipher]:
        return self._require_client(), self._require_cipher()


def _build_client(settings: Settings) -> GoogleOAuthClient | None:
    if not (settings.google_client_id and settings.google_client_secret):
        return None
    if not settings.google_redirect_uri:
        return None
    return GoogleOAuthClient(
        client_id=settings.google_client_id,
        client_secret=settings.google_client_secret,
        redirect_uri=settings.google_redirect_uri,
    )


def _build_cipher(settings: Settings) -> TokenCipher | None:
    try:
        return get_token_cipher(settings)
    except TokenEncryptionUnavailableError:
        # Unset or malformed key. Returning None keeps callers answerable on an
        # unconfigured install; every method that actually needs the cipher
        # turns this into a 503 of its own.
        return None


def build_google_oauth_service(session: AsyncSession, settings: Settings) -> "GoogleOAuthService":
    """Construct a service from settings alone.

    The one place client/cipher wiring happens, shared by both
    ``integration_router``'s dependency and the query-agent's (Sub-slice 8A
    Item 3, ``app.dependencies.get_google_oauth_service``) so the two never
    drift.
    """
    return GoogleOAuthService(session, settings, _build_client(settings), _build_cipher(settings))
