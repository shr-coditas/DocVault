"""Fault tolerance: a transient failure resumes from the last checkpoint.

Proves `run_workflow`'s retry does not just "try again" - it reads the
checkpoint the first attempt already wrote and continues past whatever
already succeeded, rather than re-running the turn from the top.
"""

import uuid
from typing import Any, cast

import pytest
from langchain_core.runnables import Runnable

from app.ai.agent import agent_manager, graph_manager, workflow_manager
from app.ai.agent.agent_manager import Context
from app.ai.agent.checkpointer import checkpointer_lifespan
from app.services.ai_types import QueryExecutionContext
from app.services.answer_service import CitedAnswerGenerator
from tests.fakes import FakeChatModel, OfflineSupervisor
from tests.test_query_agent import WORKSPACE_ID, RecordingSearch, actor, settings

pytestmark = pytest.mark.integration


async def test_resume_after_transient_failure_skips_completed_nodes(
    postgres_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    guard_calls = 0
    real_guard = agent_manager.guard

    async def counting_guard(state: Any, runtime: Any) -> Any:
        nonlocal guard_calls
        guard_calls += 1
        return await real_guard(state, runtime)

    classify_attempts = 0
    real_classify = agent_manager.classify

    async def flaky_classify(state: Any, runtime: Any) -> Any:
        nonlocal classify_attempts
        classify_attempts += 1
        if classify_attempts == 1:
            raise ConnectionError("simulated transient DB/network hiccup")
        return await real_classify(state, runtime)

    # graph_manager bound these names at import time; patch its copies so a
    # freshly built graph picks up the flaky versions.
    monkeypatch.setattr(graph_manager, "guard", counting_guard)
    monkeypatch.setattr(graph_manager, "classify", flaky_classify)
    graph_manager._cached_graph.cache_clear()

    async with checkpointer_lifespan(postgres_url):
        context = Context(
            actor=actor(),
            workspace_id=WORKSPACE_ID,
            search=cast(Any, RecordingSearch()),
            answers=CitedAnswerGenerator(FakeChatModel()),
            supervisor=cast(Runnable[Any, Any], OfflineSupervisor()),
            settings=settings(),
        )
        thread_id = str(uuid.uuid4())

        outcome = await workflow_manager.run_workflow(
            "hello",
            QueryExecutionContext(document_ids=None),
            context,
            thread_id=thread_id,
        )

    # the turn still completed - the retry recovered, it did not surface
    assert outcome is not None
    # classify failed once then succeeded on resume
    assert classify_attempts == 2
    # guard, which completed (and checkpointed) before classify raised, did
    # not run a second time - proof the resume continued past it rather than
    # restarting the turn from the top
    assert guard_calls == 1
