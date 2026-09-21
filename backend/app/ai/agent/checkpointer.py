"""Postgres-backed checkpointer for the query graph's short-term memory.

The rest of the app talks to Postgres through SQLAlchemy + asyncpg
(``app/db/session.py``). LangGraph's ``AsyncPostgresSaver`` speaks psycopg3
instead - a different driver, so this owns its own connection, entirely
separate from the SQLAlchemy engine. The checkpointer's tables are created by
its own ``setup()`` call (idempotent - safe to run on every startup), not by
an Alembic migration: they are not part of ``Base.metadata``.

Lifecycle is owned by ``app.main``'s lifespan: opened once at startup, closed
once at shutdown. Outside that lifespan (scripts, most tests) ``get_checkpointer()``
returns ``None`` and the graph compiles without persistence, exactly as it did
before this module existed.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

_checkpointer: AsyncPostgresSaver | None = None


def to_psycopg_dsn(database_url: str) -> str:
    """SQLAlchemy's asyncpg URL, minus the dialect psycopg doesn't know.

    ``postgresql+asyncpg://user:pass@host/db`` -> ``postgresql://user:pass@host/db``.
    """
    prefix = "postgresql+asyncpg://"
    if database_url.startswith(prefix):
        return "postgresql://" + database_url[len(prefix) :]
    return database_url


def get_checkpointer() -> AsyncPostgresSaver | None:
    return _checkpointer


@asynccontextmanager
async def checkpointer_lifespan(database_url: str) -> AsyncIterator[AsyncPostgresSaver]:
    """Open the checkpointer's pool, provision its tables, and tear down on exit."""
    global _checkpointer
    dsn = to_psycopg_dsn(database_url)
    async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
        await saver.setup()
        _checkpointer = saver
        try:
            yield saver
        finally:
            _checkpointer = None
