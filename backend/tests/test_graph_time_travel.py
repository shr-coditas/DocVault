"""Time travel: read a conversation's checkpoint history and fork from it.

Exercises the same mechanism `app/scripts/inspect_graph_history.py` wraps in a
CLI - listing every checkpoint for a thread, then re-running the graph from
an older one with one value changed, rather than the latest one.
"""

import uuid
from typing import Any, cast

import pytest
from langchain_core.runnables import Runnable

from app.ai.agent.agent_manager import Context
from app.ai.agent.checkpointer import checkpointer_lifespan
from app.ai.agent.graph_manager import build_graph
from app.services.answer_service import CitedAnswerGenerator
from tests.fakes import FakeChatModel, OfflineSupervisor
from tests.test_query_agent import WORKSPACE_ID, RecordingSearch, actor, settings

pytestmark = pytest.mark.integration


def _context() -> Context:
    return Context(
        actor=actor(),
        workspace_id=WORKSPACE_ID,
        search=cast(Any, RecordingSearch()),
        answers=CitedAnswerGenerator(FakeChatModel()),
        supervisor=cast(Runnable[Any, Any], OfflineSupervisor()),
        settings=settings(),
    )


async def test_history_lists_one_checkpoint_per_completed_node(postgres_url: str) -> None:
    async with checkpointer_lifespan(postgres_url) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        await graph.ainvoke(
            {
                "question": "hello",
                "history": (),
                "document_summaries": (),
                "summaries_complete": False,
            },
            context=_context(),
            config=config,
        )

        history = [snapshot async for snapshot in graph.aget_state_history(config)]
        # chitchat is a short path (guard -> classify -> respond), so at
        # least that many super-steps should have each left a checkpoint
        assert len(history) >= 3
        # newest first; the oldest checkpoint in the run has no parent
        assert history[-1].parent_config is None
        assert history[0].parent_config is not None


async def test_forking_from_an_earlier_checkpoint_diverges_after_it(postgres_url: str) -> None:
    async with checkpointer_lifespan(postgres_url) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        await graph.ainvoke(
            {
                "question": "hello",
                "history": (),
                "document_summaries": (),
                "summaries_complete": False,
            },
            context=_context(),
            config=config,
        )

        history = [snapshot async for snapshot in graph.aget_state_history(config)]
        # the checkpoint written right before `respond` runs: forking here
        # and changing `question` means `respond` reads the new value when
        # it builds the outcome, without re-running guard/classify
        pre_respond_checkpoint = next(
            snapshot for snapshot in history if snapshot.next == ("respond",)
        )
        fork_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": pre_respond_checkpoint.config["configurable"]["checkpoint_id"],
            }
        }

        # aupdate_state does not mutate fork_config's checkpoint in place - it
        # writes a new one as the next step in that lineage and returns a
        # config pointing at it, which is what the resume must use
        updated_config = await graph.aupdate_state(
            fork_config, {"question": "a completely different question"}
        )
        result = await graph.ainvoke(None, context=_context(), config=updated_config)

        assert result["outcome"].query == "a completely different question"
        # forking doesn't delete or mutate anything - it adds a new leaf onto
        # the same thread's checkpoint tree, so "latest" (aget_state(config)
        # with no checkpoint_id) now follows the fork. The original run's
        # terminal checkpoint is still independently readable by its own id.
        original_terminal = history[0]
        original_terminal_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": original_terminal.config["configurable"]["checkpoint_id"],
            }
        }
        original_state = await graph.aget_state(original_terminal_config)
        assert original_state.values["question"] == "hello"
