"""Persisting and resuming a turn paused at the HITL scope-confirmation gate.

Service-level, not HTTP: bypasses the FastAPI app - and its MinIO storage
dependency, currently broken in this environment by a stale testcontainers
image tag (see AGENTS.md pitfalls) - entirely, the same way test_scope_gate.py
bypasses QueryService to test the graph directly. This instead exercises
ConversationService's awaiting_input persistence, resume-in-place update, and
new-message cancellation against a real (throwaway) Postgres schema and a
real LangGraph checkpointer. The document is inserted directly (no upload/
indexing), so it deliberately has no chunks - retrieval on "yes" finds
nothing, which is a fine, deterministic outcome for testing persistence
rather than answer quality.
"""

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, cast

import pytest
from langchain_core.runnables import Runnable
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from uuid6 import uuid7

from app.ai import prompts
from app.ai.agent.checkpointer import checkpointer_lifespan
from app.ai.agent.llm_response_dto import ScopeVerdict
from app.controller.conversation_controller.dto.conversation_dto import (
    ConversationCreate,
    ConversationMessageCreate,
    ConversationMessageResume,
)
from app.db.base import Base
from app.exceptions import ConflictError
from app.models.conversation import (
    ConversationMessage,
    ConversationScope,
    MessageKind,
    MessageStatus,
)
from app.models.document import Document, DocumentVisibility
from app.models.document_summary import DocumentSummary
from app.models.user import User
from app.models.workspace import Workspace
from app.services.answer_service import CitedAnswerGenerator
from app.services.conversation_service import SUPERSEDED_MESSAGE, ConversationService
from app.services.query_service import QueryService
from app.services.search_service import SearchService
from tests.fakes import FakeChatModel, FakeEmbedder, FakeReranker, OfflineSupervisor
from tests.helpers import create_schema
from tests.test_query_agent import settings

pytestmark = pytest.mark.integration


@dataclass(slots=True)
class Env:
    session: AsyncSession
    service: ConversationService
    user: User
    workspace: Workspace
    document: Document


@pytest.fixture
async def env(postgres_url: str) -> AsyncIterator[Env]:
    engine = create_async_engine(postgres_url)
    await create_schema(engine)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    session = factory()

    user = User(
        id=uuid7(),
        email=f"resume-{uuid.uuid4()}@example.com",
        hashed_password="not-used",
        full_name="Resume Tester",
    )
    workspace = Workspace(id=uuid7(), name="Resume workspace", created_by=user.id)
    document = Document(
        id=uuid7(),
        workspace_id=workspace.id,
        owner_id=user.id,
        title="Leave policy",
        file_name="leave.pdf",
        mime_type="application/pdf",
        size_bytes=100,
        storage_key=f"resume-tests/{uuid.uuid4()}",
        visibility=DocumentVisibility.WORKSPACE,
        indexed=True,
    )
    session.add(user)
    await session.flush()
    session.add(workspace)
    await session.flush()
    session.add(document)
    session.add(DocumentSummary(document_id=document.id, summary="- Leave and carry-over rules"))
    await session.commit()
    # ConversationService.submit_message rolls back its read transaction
    # after generation, which expires every object the session has loaded.
    # Detaching here (while their attributes are still fresh) means later
    # attribute access - env.workspace.id used as a plain argument, not
    # itself an awaited call - returns the cached value instead of trying a
    # lazy-load outside any greenlet context, which raises MissingGreenlet.
    session.expunge(user)
    session.expunge(workspace)
    session.expunge(document)

    search = SearchService(session, FakeEmbedder(), reranker=FakeReranker())
    supervisor = OfflineSupervisor(verdict=ScopeVerdict.BORDERLINE)
    query = QueryService(
        search,
        answers=CitedAnswerGenerator(FakeChatModel()),
        supervisor=cast(Runnable[Any, Any], supervisor),
        settings=settings(),
    )
    service = ConversationService(session, query=query)

    async with checkpointer_lifespan(postgres_url):
        try:
            yield Env(session, service, user, workspace, document)
        finally:
            await session.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


async def _selected_conversation(env: Env) -> uuid.UUID:
    record = await env.service.create(
        env.user,
        env.workspace.id,
        ConversationCreate(scope_mode=ConversationScope.SELECTED, document_ids=[env.document.id]),
    )
    return record.conversation.id


async def _pending_row(session: AsyncSession, conversation_id: uuid.UUID) -> ConversationMessage:
    stmt = select(ConversationMessage).where(
        ConversationMessage.conversation_id == conversation_id,
        ConversationMessage.status == MessageStatus.AWAITING_INPUT,
    )
    return (await session.execute(stmt)).scalar_one()


async def _all_messages(
    session: AsyncSession, conversation_id: uuid.UUID
) -> list[ConversationMessage]:
    stmt = (
        select(ConversationMessage)
        .where(ConversationMessage.conversation_id == conversation_id)
        .order_by(ConversationMessage.sequence)
    )
    return list((await session.execute(stmt)).scalars())


async def test_borderline_verdict_persists_awaiting_input(env: Env) -> None:
    conversation_id = await _selected_conversation(env)

    submission = await env.service.submit_message(
        env.user,
        env.workspace.id,
        conversation_id,
        ConversationMessageCreate(content="What is the carry-over limit?"),
    )

    assert [message.message.status for message in submission.messages] == [
        MessageStatus.COMPLETE,
        MessageStatus.AWAITING_INPUT,
    ]
    assistant = submission.messages[1].message
    assert assistant.kind is None
    assert assistant.content is None
    assert assistant.interrupt_payload is not None
    assert assistant.interrupt_payload["type"] == "scope_confirmation"

    pending = await _pending_row(env.session, conversation_id)
    assert pending.id == assistant.id


async def test_resume_yes_completes_with_retrieval(env: Env) -> None:
    conversation_id = await _selected_conversation(env)
    await env.service.submit_message(
        env.user,
        env.workspace.id,
        conversation_id,
        ConversationMessageCreate(content="What is the carry-over limit?"),
    )

    submission = await env.service.resume_message(
        env.user, env.workspace.id, conversation_id, ConversationMessageResume(answer="yes")
    )

    assert len(submission.messages) == 1
    assistant = submission.messages[0].message
    assert assistant.status == MessageStatus.COMPLETE
    # No chunks were ever indexed for the fixture document, so retrieval
    # legitimately finds nothing - this is exercising persistence, not answer
    # quality (see module docstring).
    assert assistant.kind == MessageKind.NO_SOURCES
    assert assistant.content == prompts.NO_SOURCES_MESSAGE
    assert assistant.interrupt_payload is None

    rows = await _all_messages(env.session, conversation_id)
    assert [row.status for row in rows] == [MessageStatus.COMPLETE, MessageStatus.COMPLETE]


async def test_resume_no_declines(env: Env) -> None:
    conversation_id = await _selected_conversation(env)
    await env.service.submit_message(
        env.user,
        env.workspace.id,
        conversation_id,
        ConversationMessageCreate(content="What is the carry-over limit?"),
    )

    submission = await env.service.resume_message(
        env.user, env.workspace.id, conversation_id, ConversationMessageResume(answer="no")
    )

    assistant = submission.messages[0].message
    assert assistant.status == MessageStatus.COMPLETE
    assert assistant.kind == MessageKind.DECLINE
    assert assistant.content == prompts.DECLINE_MESSAGE


async def test_a_new_message_supersedes_the_pending_confirmation(env: Env) -> None:
    conversation_id = await _selected_conversation(env)
    await env.service.submit_message(
        env.user,
        env.workspace.id,
        conversation_id,
        ConversationMessageCreate(content="What is the carry-over limit?"),
    )
    pending_id = (await _pending_row(env.session, conversation_id)).id

    await env.service.submit_message(
        env.user,
        env.workspace.id,
        conversation_id,
        ConversationMessageCreate(content="What is the carry-over limit?"),
    )

    rows = await _all_messages(env.session, conversation_id)
    assert len(rows) == 4
    superseded = next(row for row in rows if row.id == pending_id)
    assert superseded.status == MessageStatus.FAILED
    assert superseded.kind == MessageKind.ERROR
    assert superseded.content == SUPERSEDED_MESSAGE
    assert superseded.interrupt_payload is None
    # The second turn paused again (same scripted supervisor) rather than
    # silently completing - proves the new turn actually ran, not just that
    # the stale row was overwritten.
    assert rows[3].status == MessageStatus.AWAITING_INPUT


async def test_resume_without_a_pending_confirmation_conflicts(env: Env) -> None:
    conversation_id = await _selected_conversation(env)

    with pytest.raises(ConflictError):
        await env.service.resume_message(
            env.user, env.workspace.id, conversation_id, ConversationMessageResume(answer="yes")
        )
