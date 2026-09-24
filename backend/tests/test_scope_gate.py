"""The HITL scope-confirmation gate: pause on a borderline verdict, resume on yes/no.

Distinct from ``test_query_agent.py``'s routing tests, which never reach a real
checkpointer: ``interrupt()`` requires one to actually suspend, so these tests
build the compiled graph directly against a real (throwaway) Postgres
checkpointer, the same way ``app/scripts/demo_human_in_the_loop.py`` (removed;
see docs/decisions.md, 2026-09-22) proved the mechanism before this node
existed. ``QueryService``/``run_workflow`` do not yet expose resume - that is
Slice 6H's next item - so these tests drive the graph directly.
"""

import uuid
from typing import Any, cast

import pytest
from langchain_core.runnables import Runnable
from langgraph.types import Command

from app.ai import prompts
from app.ai.agent.checkpointer import checkpointer_lifespan
from app.ai.agent.graph_manager import get_graph
from app.ai.agent.llm_response_dto import ScopeDecision, ScopeVerdict
from app.services.ai_types import QueryDecision
from app.services.answer_service import CitedAnswerGenerator
from app.services.search_service import SearchService
from tests.fakes import FakeChatModel, FakeSupervisor
from tests.test_query_agent import WORKSPACE_ID, RecordingSearch, actor, brief, hit, settings

pytestmark = pytest.mark.integration


def _context(*, supervisor: FakeSupervisor, search: RecordingSearch) -> Any:
    from app.ai.agent.agent_manager import Context

    return Context(
        actor=actor(),
        workspace_id=WORKSPACE_ID,
        search=cast(SearchService, search),
        answers=CitedAnswerGenerator(FakeChatModel()),
        supervisor=cast(Runnable[Any, Any], supervisor),
        settings=settings(),
    )


def _inputs(question: str) -> dict[str, Any]:
    return {
        "question": question,
        "history": (),
        "document_summaries": (brief(),),
        "summaries_complete": True,
    }


async def test_borderline_verdict_pauses_then_retrieves_on_yes(postgres_url: str) -> None:
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    supervisor = FakeSupervisor(
        ScopeDecision(verdict=ScopeVerdict.BORDERLINE, reason="probably_unrelated")
    )
    search = RecordingSearch((hit(),))
    context = _context(supervisor=supervisor, search=search)

    async with checkpointer_lifespan(postgres_url):
        graph = get_graph()

        paused = await graph.ainvoke(
            _inputs("What is the carry-over limit?"), context=context, config=config
        )
        interrupts = paused.get("__interrupt__")
        assert interrupts
        payload = interrupts[0].value
        assert payload == {
            "type": "scope_confirmation",
            "question": (
                "This looks like it might be outside the workspace's document "
                'scope. Search for "What is the carry-over limit?" anyway?'
            ),
            "reason": "probably_unrelated",
        }
        # Nothing retrieved yet - the pause happens before any search.
        assert search.calls == []

        resumed = await graph.ainvoke(Command(resume="yes"), context=context, config=config)
        outcome = resumed["outcome"]
        assert outcome.decision is QueryDecision.RETRIEVE
        assert len(outcome.hits) == 1
        assert outcome.answer is not None


async def test_borderline_verdict_declines_on_no(postgres_url: str) -> None:
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    supervisor = FakeSupervisor(
        ScopeDecision(verdict=ScopeVerdict.BORDERLINE, reason="probably_unrelated")
    )
    search = RecordingSearch((hit(),))
    context = _context(supervisor=supervisor, search=search)

    async with checkpointer_lifespan(postgres_url):
        graph = get_graph()

        paused = await graph.ainvoke(
            _inputs("What is the carry-over limit?"), context=context, config=config
        )
        assert paused.get("__interrupt__")

        resumed = await graph.ainvoke(Command(resume="no"), context=context, config=config)
        outcome = resumed["outcome"]
        assert outcome.decision is QueryDecision.DECLINE
        assert outcome.reason == "scope_confirmation_declined"
        assert outcome.message == prompts.DECLINE_MESSAGE
        # Declining after the gate must never have searched.
        assert search.calls == []


async def test_borderline_verdict_treats_a_non_yes_answer_as_no(postgres_url: str) -> None:
    """A stray/garbled resume value must never be read as consent to search."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    supervisor = FakeSupervisor(
        ScopeDecision(verdict=ScopeVerdict.BORDERLINE, reason="probably_unrelated")
    )
    search = RecordingSearch((hit(),))
    context = _context(supervisor=supervisor, search=search)

    async with checkpointer_lifespan(postgres_url):
        graph = get_graph()

        await graph.ainvoke(
            _inputs("What is the carry-over limit?"), context=context, config=config
        )
        resumed = await graph.ainvoke(Command(resume="maybe later"), context=context, config=config)
        outcome = resumed["outcome"]
        assert outcome.decision is QueryDecision.DECLINE
        assert search.calls == []


async def test_out_of_scope_verdict_declines_without_pausing(postgres_url: str) -> None:
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    supervisor = FakeSupervisor(
        ScopeDecision(verdict=ScopeVerdict.OUT_OF_SCOPE, reason="clearly_unrelated")
    )
    search = RecordingSearch((hit(),))
    context = _context(supervisor=supervisor, search=search)

    async with checkpointer_lifespan(postgres_url):
        graph = get_graph()

        result = await graph.ainvoke(
            _inputs("What is the recipe for sourdough?"), context=context, config=config
        )
        assert not result.get("__interrupt__")
        outcome = result["outcome"]
        assert outcome.decision is QueryDecision.DECLINE
        assert outcome.reason == "clearly_unrelated"
        assert search.calls == []


async def test_in_scope_verdict_retrieves_without_pausing(postgres_url: str) -> None:
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    supervisor = FakeSupervisor(
        ScopeDecision(verdict=ScopeVerdict.IN_SCOPE, reason="potentially_relevant")
    )
    search = RecordingSearch((hit(),))
    context = _context(supervisor=supervisor, search=search)

    async with checkpointer_lifespan(postgres_url):
        graph = get_graph()

        result = await graph.ainvoke(
            _inputs("What is the carry-over limit?"), context=context, config=config
        )
        assert not result.get("__interrupt__")
        outcome = result["outcome"]
        assert outcome.decision is QueryDecision.RETRIEVE
        assert len(outcome.hits) == 1
