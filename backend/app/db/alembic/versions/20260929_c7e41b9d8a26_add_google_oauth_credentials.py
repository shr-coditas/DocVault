"""add per-user google oauth credentials and consent states

Revision ID: c7e41b9d8a26
Revises: f2c8a913e647
Create Date: 2026-09-29 10:00:00.000000

Purely additive: two new tables, no change to anything that already exists.

``google_oauth_credentials`` holds **one row per user** (``user_id`` is unique)
carrying a Fernet-encrypted *refresh* token and nothing else secret. No access
token and no expiry column, by design - access tokens are minted per use and
discarded, so a row read straight out of the database is not usable against
Google without the application's client secret as well.

``google_oauth_states`` is the short-lived other half: one row per consent round
trip, holding the PKCE ``code_verifier`` (also encrypted) and the
``consumed_at`` stamp that makes the flow single-use. Rows are swept whenever a
new one is minted, so the table stays small without a scheduled job.

Both secret columns are ``bytea``. That is deliberate rather than incidental -
a ``text`` column invites something downstream to read, log, or serialise a
credential as an ordinary string.

Constraint naming follows the metadata convention (``app/db/base.py``): the
``ck`` template contains ``%(constraint_name)s`` and therefore wraps the bare
suffix given below into ``ck_google_oauth_credentials_status``, while the
``fk``/``pk``/``uq`` templates do not and so take their fully rendered names
verbatim. Getting that backwards is the drift §3 warns about, and it only shows
up on a real round trip.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c7e41b9d8a26"
down_revision: str | None = "f2c8a913e647"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen copy, as every migration here keeps: a later edit to GoogleOAuthStatus
# must not silently change what this revision did.
_STATUSES = ("active", "needs_reconnect")


def upgrade() -> None:
    statuses = ", ".join(f"'{status}'" for status in _STATUSES)
    op.create_table(
        "google_oauth_credentials",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("encrypted_refresh_token", sa.LargeBinary(), nullable=False),
        sa.Column("granted_scopes", sa.Text(), nullable=False),
        sa.Column("google_account_email", sa.String(length=320), nullable=True),
        sa.Column("google_account_sub", sa.String(length=255), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(f"status in ({statuses})", name="status"),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_google_oauth_credentials_user_id_users",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_google_oauth_credentials"),
        sa.UniqueConstraint("user_id", name="uq_google_oauth_credentials_user_id"),
    )

    op.create_table(
        "google_oauth_states",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("encrypted_code_verifier", sa.LargeBinary(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_google_oauth_states_user_id_users",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_google_oauth_states"),
    )
    # Serves both the expiry check on consume and the opportunistic sweep.
    op.create_index(
        "ix_google_oauth_states_expires_at",
        "google_oauth_states",
        ["expires_at"],
    )


def downgrade() -> None:
    # Dropping these discards every stored refresh token. That is the honest
    # outcome and not a data-loss bug: the tokens are useless without the
    # table, the grants themselves still stand on Google's side, and each
    # affected user reconnects with one click. Nothing else in the schema
    # references either table.
    op.drop_index("ix_google_oauth_states_expires_at", table_name="google_oauth_states")
    op.drop_table("google_oauth_states")
    op.drop_table("google_oauth_credentials")
