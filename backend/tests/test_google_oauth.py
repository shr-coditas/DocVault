"""Per-user Google OAuth plumbing, with Google itself replaced by a fake.

Nothing here touches the network. ``FakeGoogleClient`` subclasses the real
``GoogleOAuthClient`` and overrides only the three methods that make HTTP calls,
so the authorization-URL construction under test is the production one - the
part a fake would otherwise be free to get wrong.

The assertions worth naming, because they encode decisions rather than
behaviour:

* ``test_no_response_ever_carries_the_refresh_token`` sweeps every route's raw
  body for the secret. A response model can grow a field; this notices.
* The three ``invalid_state`` tests are one property each - tampering, expiry,
  and reuse - because a state that satisfies two of the three is still broken.
* ``needs_reconnect`` is asserted on the *row*, not the status code. The point
  of that status is that the next request can explain itself, which a 4xx alone
  would not achieve.
"""

import base64
import hashlib
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from cryptography.fernet import Fernet
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.base import Base
from app.db.session import get_db
from app.exceptions import ConflictError, ServiceUnavailableError
from app.main import create_app
from app.models.google_oauth import GoogleOAuthCredential, GoogleOAuthState, GoogleOAuthStatus
from app.routers.integration_router import get_google_oauth_service
from app.services.google_oauth_client import (
    CALENDAR_EVENTS_SCOPE,
    REQUIRED_SCOPES,
    TASKS_SCOPE,
    GoogleInvalidGrantError,
    GoogleOAuthClient,
    GoogleOAuthError,
    GoogleTokens,
    generate_pkce_pair,
)
from app.services.google_oauth_service import GoogleOAuthService
from app.utils.security import create_oauth_state_token
from app.utils.token_crypto import (
    TokenCipher,
    TokenDecryptionError,
    TokenEncryptionUnavailableError,
    get_token_cipher,
)
from tests.helpers import create_schema, signup, sync_rbac_catalog

AUTHORIZE = "/api/v1/integrations/google/authorize"
CALLBACK = "/api/v1/integrations/google/oauth/callback"
STATUS = "/api/v1/integrations/google/status"
DISCONNECT = "/api/v1/integrations/google"

REDIRECT_URI = "http://localhost:8080/api/v1/integrations/google/oauth/callback"
SUCCESS_REDIRECT = "http://localhost:8501"

REFRESH_TOKEN = "1//fake-refresh-token-value"
ACCESS_TOKEN = "ya29.fake-access-token-value"

TEST_KEY = Fernet.generate_key().decode()

SETTINGS = get_settings().model_copy(
    update={
        "google_client_id": "test-client-id",
        "google_client_secret": SecretStr("test-client-secret"),
        "google_redirect_uri": REDIRECT_URI,
        "google_oauth_success_redirect": SUCCESS_REDIRECT,
        "google_token_encryption_key": SecretStr(TEST_KEY),
        "google_oauth_state_ttl_seconds": 600,
    }
)

pytestmark = pytest.mark.integration


def _tokens(
    *,
    refresh_token: str | None = REFRESH_TOKEN,
    scopes: tuple[str, ...] = REQUIRED_SCOPES,
) -> GoogleTokens:
    return GoogleTokens(
        access_token=SecretStr(ACCESS_TOKEN),
        refresh_token=SecretStr(refresh_token) if refresh_token is not None else None,
        granted_scopes=scopes,
        account_email="tester@example.com",
        account_sub="google-subject-1",
    )


class FakeGoogleClient(GoogleOAuthClient):
    """The real client with only its three network methods replaced."""

    def __init__(self) -> None:
        super().__init__(
            client_id="test-client-id",
            client_secret=SecretStr("test-client-secret"),
            redirect_uri=REDIRECT_URI,
        )
        self.tokens = _tokens()
        self.exchange_error: Exception | None = None
        self.refresh_error: Exception | None = None
        self.revoke_error: Exception | None = None
        self.exchanged: list[str] = []
        self.refreshed: list[str] = []
        self.revoked: list[str] = []

    async def exchange_code(self, code: str, code_verifier: SecretStr) -> GoogleTokens:
        self.exchanged.append(code)
        if self.exchange_error:
            raise self.exchange_error
        return self.tokens

    async def refresh_access_token(self, refresh_token: SecretStr) -> GoogleTokens:
        self.refreshed.append(refresh_token.get_secret_value())
        if self.refresh_error:
            raise self.refresh_error
        return self.tokens

    async def revoke(self, token: SecretStr) -> None:
        self.revoked.append(token.get_secret_value())
        if self.revoke_error:
            raise self.revoke_error


@dataclass
class Env:
    client: AsyncClient
    session_factory: async_sessionmaker[AsyncSession]
    google: FakeGoogleClient
    cipher: TokenCipher
    app: FastAPI
    headers: dict[str, str]
    user_id: uuid.UUID


@pytest.fixture
async def env(postgres_url: str) -> AsyncIterator[Env]:
    engine = create_async_engine(postgres_url)
    await create_schema(engine)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        await sync_rbac_catalog(session)

    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    google = FakeGoogleClient()
    cipher = get_token_cipher(SETTINGS)

    def override_service(
        db: AsyncSession = Depends(get_db),  # noqa: B008  # FastAPI's own idiom
    ) -> GoogleOAuthService:
        return GoogleOAuthService(db, SETTINGS, google, cipher)

    app = create_app()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_google_oauth_service] = override_service

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", follow_redirects=False
    ) as ac:
        headers = await signup(ac, "oauth-user@example.com")
        async with factory() as session:
            user_id = (
                await session.execute(
                    sa.text("SELECT id FROM users WHERE email = 'oauth-user@example.com'")
                )
            ).scalar_one()
        yield Env(ac, factory, google, cipher, app, headers, user_id)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


async def _state_for(env: Env) -> str:
    """Drive the real authorize route, then read the state back out of the URL.

    Going through the route rather than hand-building a row is what makes the
    callback tests meaningful: they exercise the exact state the application
    mints, including the PKCE verifier stored alongside it.
    """
    resp = await env.client.get(AUTHORIZE, headers=env.headers)
    assert resp.status_code == 200, resp.text
    url = resp.json()["authorization_url"]
    return url.split("state=")[1].split("&")[0]


async def _connect(env: Env) -> None:
    resp = await env.client.get(
        CALLBACK, params={"code": "auth-code", "state": await _state_for(env)}
    )
    assert "google=connected" in resp.headers["location"], resp.headers["location"]


async def _credential(env: Env) -> GoogleOAuthCredential | None:
    async with env.session_factory() as session:
        return (await session.execute(sa.select(GoogleOAuthCredential))).scalar_one_or_none()


# -- the cipher ---------------------------------------------------------


def test_cipher_round_trip() -> None:
    cipher = TokenCipher(TEST_KEY)
    ciphertext = cipher.encrypt(SecretStr(REFRESH_TOKEN))

    assert REFRESH_TOKEN.encode() not in ciphertext
    assert cipher.decrypt(ciphertext).get_secret_value() == REFRESH_TOKEN


def test_cipher_rejects_ciphertext_from_another_key() -> None:
    """A rotated or lost key is a decryption error, never a crash."""
    written = TokenCipher(TEST_KEY).encrypt(SecretStr(REFRESH_TOKEN))
    other = TokenCipher(Fernet.generate_key().decode())

    with pytest.raises(TokenDecryptionError):
        other.decrypt(written)


def test_cipher_rejects_corrupted_ciphertext() -> None:
    cipher = TokenCipher(TEST_KEY)

    with pytest.raises(TokenDecryptionError):
        cipher.decrypt(b"not-fernet-at-all")


def test_get_token_cipher_reports_an_unconfigured_key() -> None:
    unconfigured = SETTINGS.model_copy(update={"google_token_encryption_key": None})

    with pytest.raises(TokenEncryptionUnavailableError):
        get_token_cipher(unconfigured)


def test_malformed_key_is_rejected_without_quoting_it() -> None:
    with pytest.raises(TokenEncryptionUnavailableError) as caught:
        TokenCipher("obviously-not-a-fernet-key")

    assert "obviously-not-a-fernet-key" not in str(caught.value)


# -- PKCE and the authorization URL -------------------------------------


def test_pkce_challenge_is_unpadded_s256_of_the_verifier() -> None:
    pair = generate_pkce_pair()

    digest = hashlib.sha256(pair.verifier.get_secret_value().encode("ascii")).digest()
    assert pair.challenge == base64.urlsafe_b64encode(digest).decode().rstrip("=")
    assert "=" not in pair.challenge
    assert len(pair.verifier.get_secret_value()) >= 43


def test_authorization_url_forces_a_refresh_token_and_asks_for_both_scopes() -> None:
    url = FakeGoogleClient().authorization_url(state="st", code_challenge="ch")

    # Without both of these Google issues no refresh token on a repeat consent.
    assert "access_type=offline" in url
    assert "prompt=consent" in url
    assert "code_challenge_method=S256" in url
    for scope in REQUIRED_SCOPES:
        assert scope.replace(":", "%3A").replace("/", "%2F") in url


def test_authorization_url_never_carries_the_client_secret() -> None:
    url = FakeGoogleClient().authorization_url(state="st", code_challenge="ch")

    assert "test-client-secret" not in url


# -- authorize ----------------------------------------------------------


async def test_authorize_requires_authentication(env: Env) -> None:
    assert (await env.client.get(AUTHORIZE)).status_code == 401


async def test_authorize_returns_a_consent_url_and_stores_one_state(env: Env) -> None:
    resp = await env.client.get(AUTHORIZE, headers=env.headers)

    assert resp.status_code == 200
    url = resp.json()["authorization_url"]
    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")

    async with env.session_factory() as session:
        rows = list((await session.execute(sa.select(GoogleOAuthState))).scalars())
    assert len(rows) == 1
    assert rows[0].user_id == env.user_id
    assert rows[0].consumed_at is None
    # The verifier is at rest encrypted, and readable back under our key.
    assert env.cipher.decrypt(rows[0].encrypted_code_verifier).get_secret_value()


async def test_authorize_is_503_when_the_integration_is_unconfigured(env: Env) -> None:
    """An install with no Google client still boots and serves everything else."""

    def unconfigured(db: AsyncSession = Depends(get_db)) -> GoogleOAuthService:  # noqa: B008
        return GoogleOAuthService(db, SETTINGS, None, None)

    env.app.dependency_overrides[get_google_oauth_service] = unconfigured

    assert (await env.client.get(AUTHORIZE, headers=env.headers)).status_code == 503


# -- callback: the happy path -------------------------------------------


async def test_callback_stores_the_credential_and_redirects_connected(env: Env) -> None:
    state = await _state_for(env)

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert resp.status_code == 302
    assert resp.headers["location"] == f"{SUCCESS_REDIRECT}?google=connected"
    assert env.google.exchanged == ["auth-code"]

    credential = await _credential(env)
    assert credential is not None
    assert credential.user_id == env.user_id
    assert credential.status == GoogleOAuthStatus.ACTIVE
    assert credential.google_account_email == "tester@example.com"
    assert set(credential.granted_scopes.split()) == set(REQUIRED_SCOPES)
    # Stored encrypted, and only the refresh token is stored at all.
    assert REFRESH_TOKEN.encode() not in credential.encrypted_refresh_token
    assert env.cipher.decrypt(credential.encrypted_refresh_token).get_secret_value() == (
        REFRESH_TOKEN
    )


async def test_callback_is_unauthenticated_by_design(env: Env) -> None:
    """No bearer header anywhere in this flow - the state is the whole identity."""
    state = await _state_for(env)

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert resp.status_code == 302
    assert "google=connected" in resp.headers["location"]


async def test_reconnecting_replaces_the_stored_credential(env: Env) -> None:
    first = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "code-1", "state": first})

    env.google.tokens = _tokens(refresh_token="1//second-refresh-token")
    second = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "code-2", "state": second})

    async with env.session_factory() as session:
        rows = list((await session.execute(sa.select(GoogleOAuthCredential))).scalars())
    assert len(rows) == 1
    assert env.cipher.decrypt(rows[0].encrypted_refresh_token).get_secret_value() == (
        "1//second-refresh-token"
    )


# -- callback: the state must be tamper-proof, fresh, and single-use -----


async def test_callback_rejects_a_tampered_state(env: Env) -> None:
    state = await _state_for(env)
    tampered = state[:-4] + ("aaaa" if not state.endswith("aaaa") else "bbbb")

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": tampered})

    assert resp.status_code == 302
    assert resp.headers["location"] == f"{SUCCESS_REDIRECT}?google=error&reason=invalid_state"
    assert env.google.exchanged == []
    assert await _credential(env) is None


async def test_callback_rejects_an_access_token_used_as_a_state(env: Env) -> None:
    """Distinct ``typ`` claims: a bearer token must not complete a consent flow."""
    access_token = env.headers["Authorization"].removeprefix("Bearer ")

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": access_token})

    assert "reason=invalid_state" in resp.headers["location"]
    assert env.google.exchanged == []


async def test_callback_rejects_an_expired_state_token(env: Env) -> None:
    expired, _ = create_oauth_state_token(
        uuid.uuid4(), env.user_id, SETTINGS.jwt_secret, ttl_seconds=-60
    )

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": expired})

    assert "reason=invalid_state" in resp.headers["location"]
    assert env.google.exchanged == []


async def test_callback_rejects_a_state_whose_row_has_expired(env: Env) -> None:
    """Signature expiry and server-side expiry are separate gates."""
    state = await _state_for(env)
    async with env.session_factory() as session:
        await session.execute(
            sa.update(GoogleOAuthState).values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
        )
        await session.commit()

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert "reason=invalid_state" in resp.headers["location"]
    assert env.google.exchanged == []


async def test_callback_rejects_a_replayed_state(env: Env) -> None:
    state = await _state_for(env)
    first = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})
    assert "google=connected" in first.headers["location"]

    replay = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert "reason=invalid_state" in replay.headers["location"]
    assert env.google.exchanged == ["auth-code"]  # the replay never reached Google


async def test_callback_rejects_a_state_signed_for_a_different_row(env: Env) -> None:
    """Correct signature, unknown row - still refused, and nothing is stored."""
    orphan, _ = create_oauth_state_token(
        uuid.uuid4(), env.user_id, SETTINGS.jwt_secret, ttl_seconds=600
    )

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": orphan})

    assert "reason=invalid_state" in resp.headers["location"]
    assert await _credential(env) is None


async def test_callback_without_a_state_stores_nothing(env: Env) -> None:
    resp = await env.client.get(CALLBACK, params={"code": "auth-code"})

    assert "reason=invalid_state" in resp.headers["location"]
    assert await _credential(env) is None


# -- callback: partial consent and other refusals ------------------------


async def test_callback_refuses_a_partial_scope_grant(env: Env) -> None:
    """Granular consent lets a user untick one box; half a grant is no grant."""
    env.google.tokens = _tokens(scopes=(CALENDAR_EVENTS_SCOPE,))
    state = await _state_for(env)

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert resp.headers["location"] == f"{SUCCESS_REDIRECT}?google=error&reason=missing_scopes"
    assert await _credential(env) is None


async def test_callback_refuses_when_only_tasks_was_granted(env: Env) -> None:
    env.google.tokens = _tokens(scopes=(TASKS_SCOPE,))
    state = await _state_for(env)

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert "reason=missing_scopes" in resp.headers["location"]
    assert await _credential(env) is None


async def test_callback_refuses_a_grant_with_no_refresh_token(env: Env) -> None:
    """A connection that dies in an hour should fail now, not later."""
    env.google.tokens = _tokens(refresh_token=None)
    state = await _state_for(env)

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert "reason=no_refresh_token" in resp.headers["location"]
    assert await _credential(env) is None


async def test_callback_reports_a_user_who_declined_consent(env: Env) -> None:
    resp = await env.client.get(CALLBACK, params={"error": "access_denied", "state": "ignored"})

    assert resp.headers["location"] == f"{SUCCESS_REDIRECT}?google=error&reason=access_denied"
    assert env.google.exchanged == []


async def test_callback_survives_a_failing_token_exchange(env: Env) -> None:
    """A browser redirect must never land on a problem+json document."""
    env.google.exchange_error = GoogleOAuthError("invalid_request", "bad code")
    state = await _state_for(env)

    resp = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    assert resp.status_code == 302
    assert "reason=exchange_failed" in resp.headers["location"]
    assert await _credential(env) is None


# -- status -------------------------------------------------------------


async def test_status_reports_no_connection_before_connecting(env: Env) -> None:
    resp = await env.client.get(STATUS, headers=env.headers)

    assert resp.status_code == 200
    assert resp.json() == {
        "connected": False,
        "status": None,
        "granted_scopes": [],
        "google_account_email": None,
        "needs_reconnect": False,
        "connected_at": None,
    }


async def test_status_reports_scopes_and_account_once_connected(env: Env) -> None:
    state = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    body = (await env.client.get(STATUS, headers=env.headers)).json()

    assert body["connected"] is True
    assert body["status"] == "active"
    assert body["needs_reconnect"] is False
    assert body["google_account_email"] == "tester@example.com"
    assert set(body["granted_scopes"]) == set(REQUIRED_SCOPES)


async def test_status_surfaces_needs_reconnect(env: Env) -> None:
    state = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})
    async with env.session_factory() as session:
        await session.execute(
            sa.update(GoogleOAuthCredential).values(status=GoogleOAuthStatus.NEEDS_RECONNECT)
        )
        await session.commit()

    body = (await env.client.get(STATUS, headers=env.headers)).json()

    assert body["connected"] is True
    assert body["needs_reconnect"] is True


async def test_status_requires_authentication(env: Env) -> None:
    assert (await env.client.get(STATUS)).status_code == 401


# -- disconnect ---------------------------------------------------------


async def test_disconnect_revokes_at_google_before_deleting(env: Env) -> None:
    state = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})

    resp = await env.client.delete(DISCONNECT, headers=env.headers)

    assert resp.status_code == 204
    assert env.google.revoked == [REFRESH_TOKEN]
    assert await _credential(env) is None


async def test_disconnect_keeps_the_row_when_revocation_fails(env: Env) -> None:
    """Better a retryable error than telling the user a live grant is gone."""
    state = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})
    env.google.revoke_error = GoogleOAuthError("network_error")

    resp = await env.client.delete(DISCONNECT, headers=env.headers)

    assert resp.status_code == 503
    assert await _credential(env) is not None


async def test_disconnect_without_a_connection_is_404(env: Env) -> None:
    assert (await env.client.delete(DISCONNECT, headers=env.headers)).status_code == 404


async def test_disconnect_requires_authentication(env: Env) -> None:
    assert (await env.client.delete(DISCONNECT)).status_code == 401


async def test_connect_and_disconnect_are_audited(env: Env) -> None:
    state = await _state_for(env)
    await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})
    await env.client.delete(DISCONNECT, headers=env.headers)

    async with env.session_factory() as session:
        actions = list(
            (
                await session.execute(
                    sa.text("SELECT action FROM audit_logs ORDER BY created_at, id")
                )
            ).scalars()
        )

    assert "google_oauth.connected" in actions
    assert "google_oauth.disconnected" in actions


# -- minting access tokens (the seam Item 3 consumes) --------------------


async def test_access_token_is_minted_from_the_stored_refresh_token(env: Env) -> None:
    await _connect(env)

    async with env.session_factory() as session:
        service = GoogleOAuthService(session, SETTINGS, env.google, env.cipher)
        token = await service.access_token(env.user_id)

    assert token.get_secret_value() == ACCESS_TOKEN
    assert env.google.refreshed == [REFRESH_TOKEN]


async def test_invalid_grant_marks_needs_reconnect_rather_than_failing_forever(env: Env) -> None:
    """Testing-mode refresh tokens expire after seven days; this is routine."""
    await _connect(env)
    env.google.refresh_error = GoogleInvalidGrantError("expired")

    async with env.session_factory() as session:
        service = GoogleOAuthService(session, SETTINGS, env.google, env.cipher)
        with pytest.raises(ConflictError):
            await service.access_token(env.user_id)

    credential = await _credential(env)
    assert credential is not None
    assert credential.status == GoogleOAuthStatus.NEEDS_RECONNECT


async def test_a_lost_encryption_key_marks_needs_reconnect_not_a_500(env: Env) -> None:
    """The decision this whole module is built around: rotate the key and the
    user reconnects - the application does not crash."""
    await _connect(env)
    stranger = TokenCipher(Fernet.generate_key().decode())

    async with env.session_factory() as session:
        service = GoogleOAuthService(session, SETTINGS, env.google, stranger)
        with pytest.raises(ConflictError):
            await service.access_token(env.user_id)

    credential = await _credential(env)
    assert credential is not None
    assert credential.status == GoogleOAuthStatus.NEEDS_RECONNECT
    assert env.google.refreshed == []  # never even asked Google


async def test_a_google_outage_leaves_the_credential_alone(env: Env) -> None:
    """A network blip says nothing about whether the token is still good."""
    await _connect(env)
    env.google.refresh_error = GoogleOAuthError("network_error")

    async with env.session_factory() as session:
        service = GoogleOAuthService(session, SETTINGS, env.google, env.cipher)
        with pytest.raises(ServiceUnavailableError):
            await service.access_token(env.user_id)

    credential = await _credential(env)
    assert credential is not None
    assert credential.status == GoogleOAuthStatus.ACTIVE


# -- the sweep ----------------------------------------------------------


async def test_no_response_ever_carries_the_refresh_token(env: Env) -> None:
    """Every route, raw bytes, both secrets. A new response field trips this."""
    bodies: list[bytes] = []

    state_resp = await env.client.get(AUTHORIZE, headers=env.headers)
    bodies.append(state_resp.content)
    state = state_resp.json()["authorization_url"].split("state=")[1].split("&")[0]

    callback = await env.client.get(CALLBACK, params={"code": "auth-code", "state": state})
    bodies.append(callback.content)
    bodies.append(callback.headers["location"].encode())

    bodies.append((await env.client.get(STATUS, headers=env.headers)).content)
    bodies.append((await env.client.delete(DISCONNECT, headers=env.headers)).content)

    blob = b"".join(bodies)
    assert REFRESH_TOKEN.encode() not in blob
    assert ACCESS_TOKEN.encode() not in blob
    assert b"test-client-secret" not in blob
    assert TEST_KEY.encode() not in blob
