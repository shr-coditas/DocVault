"""Short-term memory: the query graph recovers its own state across turns.

Distinct from DocVault's own conversation history (Postgres `ConversationMessage`
rows, manually re-fed as `history` on every call) - this proves LangGraph's
checkpointer is doing the remembering, by reading state back through the
compiled graph itself rather than through the app's own persistence layer.
"""

import uuid
from typing import Any, cast

import pytest
from langchain_core.runnables import Runnable

from app.ai.agent.checkpointer import checkpointer_lifespan
from app.ai.agent.graph_manager import get_graph
from app.services.answer_service import CitedAnswerGenerator
from app.services.query_service import QueryService
from app.services.search_service import SearchService
from tests.fakes import FakeChatModel, OfflineSupervisor
from tests.test_query_agent import WORKSPACE_ID, RecordingSearch, actor, settings

pytestmark = pytest.mark.integration


async def _ask(service: QueryService, question: str, *, conversation_id: uuid.UUID) -> None:
    await service.handle(
        actor(),
        WORKSPACE_ID,
        question,
        conversation_id=conversation_id,
    )


async def test_checkpoint_persists_across_turns_in_the_same_thread(postgres_url: str) -> None:
    conversation_id = uuid.uuid4()

    async with checkpointer_lifespan(postgres_url):
        service = QueryService(
            cast(SearchService, RecordingSearch()),
            answers=CitedAnswerGenerator(FakeChatModel()),
            supervisor=cast(Runnable[Any, Any], OfflineSupervisor()),
            settings=settings(),
        )

        # "hello" is a deterministic chitchat gate hit: no search/model calls,
        # so this exercises checkpointing without needing real retrieval.
        await _ask(service, "hello", conversation_id=conversation_id)
        await _ask(service, "hello again", conversation_id=conversation_id)

        config = {"configurable": {"thread_id": str(conversation_id)}}
        state = await get_graph().aget_state(config)
        # the graph's own recovered state, not history DocVault re-fed it
        assert state.values["question"] == "hello again"

        history = [snapshot async for snapshot in get_graph().aget_state_history(config)]
        # multiple checkpoints (one per completed super-step) across both turns
        assert len(history) > 1
        # the newest checkpoint chains back to an older one - proof this is a
        # recovered lineage, not one isolated snapshot
        assert history[0].parent_config is not None


async def test_separate_threads_do_not_share_state(postgres_url: str) -> None:
    first_conversation = uuid.uuid4()
    second_conversation = uuid.uuid4()

    async with checkpointer_lifespan(postgres_url):
        service = QueryService(
            cast(SearchService, RecordingSearch()),
            answers=CitedAnswerGenerator(FakeChatModel()),
            supervisor=cast(Runnable[Any, Any], OfflineSupervisor()),
            settings=settings(),
        )

        await _ask(service, "hello", conversation_id=first_conversation)
        await _ask(service, "a different question", conversation_id=second_conversation)

        first_state = await get_graph().aget_state(
            {"configurable": {"thread_id": str(first_conversation)}}
        )
        second_state = await get_graph().aget_state(
            {"configurable": {"thread_id": str(second_conversation)}}
        )
        assert first_state.values["question"] == "hello"
        assert second_state.values["question"] == "a different question"
