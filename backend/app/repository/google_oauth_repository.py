"""All SQL for per-user Google OAuth credentials and consent states.

Neither repository commits - the service owns the transaction, as everywhere
else in this codebase.
"""

import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.google_oauth import GoogleOAuthCredential, GoogleOAuthState


class GoogleOAuthCredentialRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_for_user(self, user_id: uuid.UUID) -> GoogleOAuthCredential | None:
        statement = sa.select(GoogleOAuthCredential).where(GoogleOAuthCredential.user_id == user_id)
        return (await self.session.execute(statement)).scalar_one_or_none()

    async def upsert(
        self,
        *,
        user_id: uuid.UUID,
        encrypted_refresh_token: bytes,
        granted_scopes: str,
        google_account_email: str | None,
        google_account_sub: str | None,
        status: str,
    ) -> None:
        """Reconnecting replaces the stored credential rather than adding one.

        ``user_id`` is unique, so a second connect would otherwise raise instead
        of doing the obvious thing.
        """
        statement = insert(GoogleOAuthCredential).values(
            id=uuid.uuid4(),
            user_id=user_id,
            encrypted_refresh_token=encrypted_refresh_token,
            granted_scopes=granted_scopes,
            google_account_email=google_account_email,
            google_account_sub=google_account_sub,
            status=status,
        )
        await self.session.execute(
            statement.on_conflict_do_update(
                index_elements=[GoogleOAuthCredential.user_id],
                set_={
                    "encrypted_refresh_token": statement.excluded.encrypted_refresh_token,
                    "granted_scopes": statement.excluded.granted_scopes,
                    "google_account_email": statement.excluded.google_account_email,
                    "google_account_sub": statement.excluded.google_account_sub,
                    "status": statement.excluded.status,
                    "updated_at": sa.func.now(),
                },
            )
        )

    async def set_status(self, user_id: uuid.UUID, status: str) -> None:
        await self.session.execute(
            sa.update(GoogleOAuthCredential)
            .where(GoogleOAuthCredential.user_id == user_id)
            .values(status=status, updated_at=sa.func.now())
        )

    async def delete_for_user(self, user_id: uuid.UUID) -> None:
        # No row count returned: the service has already loaded the credential
        # to revoke it, so "was there one" is settled before this is called.
        await self.session.execute(
            sa.delete(GoogleOAuthCredential).where(GoogleOAuthCredential.user_id == user_id)
        )


class GoogleOAuthStateRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    def add(self, state: GoogleOAuthState) -> None:
        self.session.add(state)

    async def consume(self, state_id: uuid.UUID, now: datetime) -> GoogleOAuthState | None:
        """Claim an unconsumed, unexpired state, atomically.

        A conditional ``UPDATE ... RETURNING`` rather than select-then-update:
        two callbacks arriving with the same state - a double-clicked consent
        screen, or a replay - must not both succeed, and only the database can
        settle that race. The loser gets ``None`` and is treated exactly like a
        forged state.
        """
        result = await self.session.execute(
            sa.update(GoogleOAuthState)
            .where(
                GoogleOAuthState.id == state_id,
                GoogleOAuthState.consumed_at.is_(None),
                GoogleOAuthState.expires_at > now,
            )
            .values(consumed_at=now)
            .returning(GoogleOAuthState)
        )
        return result.scalar_one_or_none()

    async def delete_expired(self, now: datetime) -> None:
        """Opportunistic sweep, called when a new state is minted.

        Cheap, indexed, and keeps the table from growing without a scheduled
        job; a consumed or expired row has no further use.
        """
        await self.session.execute(
            sa.delete(GoogleOAuthState).where(GoogleOAuthState.expires_at <= now)
        )
