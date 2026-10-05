"""Per-user Google OAuth credentials and the one-shot state of a consent round trip.

Only the **refresh** token is stored. Access tokens are minted on demand and
thrown away, so a database read never yields something that is immediately
usable against Google, and there is no expiry column to keep honest.

Both secret columns are ``bytea`` holding Fernet ciphertext (see
``app/utils/token_crypto.py``), never plaintext.
"""

import uuid
from datetime import datetime
from enum import StrEnum

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class GoogleOAuthStatus(StrEnum):
    ACTIVE = "active"
    # The stored refresh token no longer works - Google answered `invalid_grant`
    # (revoked by the user, or expired, which a Testing-mode consent screen does
    # after seven days), or the ciphertext will not open under the current key.
    # The row is kept rather than deleted so the UI can say "reconnect" instead
    # of silently forgetting the integration was ever set up.
    NEEDS_RECONNECT = "needs_reconnect"


_STATUSES = ", ".join(f"'{member.value}'" for member in GoogleOAuthStatus)


class GoogleOAuthCredential(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "google_oauth_credentials"
    __table_args__ = (sa.CheckConstraint(f"status in ({_STATUSES})", name="status"),)

    # Unique: one Google account per DocVault user. Reconnecting overwrites in
    # place rather than accumulating rows, so there is never a question of which
    # credential is current.
    user_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("users.id", ondelete="CASCADE"), unique=True
    )
    encrypted_refresh_token: Mapped[bytes] = mapped_column(sa.LargeBinary)
    # Space-delimited exactly as Google returns them. Stored because granular
    # consent lets a user grant one scope and refuse the other, and a tool that
    # calls an API it was never granted deserves a clearer failure than a 403
    # from Google.
    granted_scopes: Mapped[str] = mapped_column(sa.Text)
    # Whose Google account this is, for the UI to display. Nullable because it
    # comes from the id_token, which is only present when `openid` was granted.
    google_account_email: Mapped[str | None] = mapped_column(sa.String(320))
    google_account_sub: Mapped[str | None] = mapped_column(sa.String(255))
    status: Mapped[str] = mapped_column(sa.String(20))


class GoogleOAuthState(UUIDPrimaryKeyMixin, Base):
    """One pending consent round trip: CSRF binding plus the PKCE verifier.

    The ``state`` query parameter Google echoes back is a signed JWT carrying
    this row's id, so a forged or tampered value is rejected on signature before
    the database is touched at all. This row supplies the two things a signature
    cannot: **single use** (``consumed_at``) and a home for the PKCE
    ``code_verifier`` that keeps it off the wire - putting the verifier in the
    state parameter itself would hand it to every log between here and Google,
    which is most of what PKCE exists to prevent.
    """

    __tablename__ = "google_oauth_states"
    __table_args__ = (sa.Index("ix_google_oauth_states_expires_at", "expires_at"),)

    user_id: Mapped[uuid.UUID] = mapped_column(sa.ForeignKey("users.id", ondelete="CASCADE"))
    encrypted_code_verifier: Mapped[bytes] = mapped_column(sa.LargeBinary)
    expires_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True))
    consumed_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now()
    )
