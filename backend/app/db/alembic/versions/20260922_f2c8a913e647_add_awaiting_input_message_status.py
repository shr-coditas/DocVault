"""add awaiting_input message status and interrupt_payload column

Revision ID: f2c8a913e647
Revises: a70ae7ab34f7
Create Date: 2026-09-22 10:00:00.000000

Purely additive: the ``status`` check constraint gains one permitted value and
loses none, so every existing row still satisfies it. The ``lifecycle`` check
gains a third branch rather than loosening the existing two, so a paused
assistant row is still only valid with no ``kind``/``content`` - it must go
through the same finalize path as every other row to become an answer.

``awaiting_input`` marks an assistant row whose graph run paused on a
human-in-the-loop scope-confirmation gate (see docs/decisions.md,
2026-09-22) rather than finishing with a kind and content. The new
``interrupt_payload`` column holds the pending question for the UI to render;
it is populated only while a row is ``awaiting_input`` and is otherwise null.

Only the HITL scope-confirmation path (Slice 6H, not yet implemented) writes
either value - so this migration changes what the schema *allows*, not what
any current deployment puts in it.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "f2c8a913e647"
down_revision: str | None = "a70ae7ab34f7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen copies, as every migration keeps: this file imports nothing from
# `app`, so a later edit to `MessageStatus` cannot silently rewrite what this
# revision did.
_STATUSES_BEFORE = ("pending", "complete", "failed")
_STATUSES_AFTER = (*_STATUSES_BEFORE, "awaiting_input")

_LIFECYCLE_BEFORE = (
    "(role = 'user' and status = 'complete' and kind is null "
    "and content is not null) or "
    "(role = 'assistant' and status in ('complete', 'failed') "
    "and kind is not null and content is not null)"
)
_LIFECYCLE_AFTER = (
    "(role = 'user' and status = 'complete' and kind is null "
    "and content is not null) or "
    "(role = 'assistant' and status in ('complete', 'failed') "
    "and kind is not null and content is not null) or "
    "(role = 'assistant' and status = 'awaiting_input' "
    "and kind is null and content is null)"
)


def _status_constraint(statuses: Sequence[str]) -> str:
    values = ", ".join(f"'{status}'" for status in statuses)
    return f"status in ({values})"


def upgrade() -> None:
    op.add_column(
        "messages",
        sa.Column("interrupt_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    # Bare suffixes, no op.f(): the metadata naming convention renders these as
    # ck_messages_status / ck_messages_lifecycle, and wrapping them would opt
    # out of the convention the model still follows - leaving two names for
    # one constraint.
    op.drop_constraint("status", "messages", type_="check")
    op.create_check_constraint("status", "messages", _status_constraint(_STATUSES_AFTER))
    op.drop_constraint("lifecycle", "messages", type_="check")
    op.create_check_constraint("lifecycle", "messages", _LIFECYCLE_AFTER)


def downgrade() -> None:
    # A row paused on the HITL gate would violate the narrower constraints, so
    # it is relabelled to a terminal failure rather than deleted: the turn
    # genuinely started and its provenance ledger stays intact.
    op.execute(
        "UPDATE messages SET status = 'failed', kind = 'error', "
        "content = 'This request was interrupted by a schema rollback.' "
        "WHERE status = 'awaiting_input'"
    )
    op.drop_constraint("lifecycle", "messages", type_="check")
    op.create_check_constraint("lifecycle", "messages", _LIFECYCLE_BEFORE)
    op.drop_constraint("status", "messages", type_="check")
    op.create_check_constraint("status", "messages", _status_constraint(_STATUSES_BEFORE))
    op.drop_column("messages", "interrupt_payload")
