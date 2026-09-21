"""Human-in-the-loop: pausing the demo graph and resuming it with an answer.

Exercises app/scripts/demo_human_in_the_loop.py's graph directly - a real
interrupt()/Command(resume=...) round trip against DocVault's real
ContextualQueryResolver interface (scripted here, not called), backed by the
same Postgres checkpointer the other phases use.
"""

import uuid

import pytest
from langgraph.types import Command

from app.ai.agent.checkpointer import checkpointer_lifespan
from app.scripts.demo_human_in_the_loop import HilContext, build_hil_demo_graph
from app.services.ai_types import ContextReason, ConversationTurn
from tests.fakes import FakeContextualResolver

pytestmark = pytest.mark.integration


async def test_ambiguous_follow_up_pauses_then_resumes_with_the_answer(postgres_url: str) -> None:
    resolver = FakeContextualResolver(
        needs_clarification=True, reason_code=ContextReason.AMBIGUOUS
    )
    thread_id = str(uuid.uuid4())

    async with checkpointer_lifespan(postgres_url) as checkpointer:
        graph = build_hil_demo_graph(checkpointer=checkpointer)
        context = HilContext(resolver=resolver)
        config = {"configurable": {"thread_id": thread_id}}

        first = await graph.ainvoke(
            {
                "question": "What about the other one?",
                "history": (ConversationTurn("What is the carry-over limit?", "Five days [1]."),),
            },
            context=context,
            config=config,
        )

        interrupts = first.get("__interrupt__")
        assert interrupts, "the graph should have paused rather than answered"
        payload = interrupts[0].value
        assert payload["question"] == "What about the other one?"
        assert payload["reason"] == ContextReason.AMBIGUOUS.value
        # resolve_reference paused before returning anything - "answered"
        # while paused would mean the graph didn't actually stop
        assert "final_answer" not in first

        resumed = await graph.ainvoke(
            Command(resume="the maternity leave policy"), context=context, config=config
        )

    assert "__interrupt__" not in resumed or not resumed["__interrupt__"]
    assert resumed["final_answer"] == (
        "standalone question resolved to: 'the maternity leave policy'"
    )
    # the node re-ran from its top on resume, so the resolver saw the
    # original question twice: once before the pause, once on resume
    assert len(resolver.calls) == 2


async def test_unambiguous_follow_up_never_pauses(postgres_url: str) -> None:
    resolver = FakeContextualResolver(needs_clarification=False)
    thread_id = str(uuid.uuid4())

    async with checkpointer_lifespan(postgres_url) as checkpointer:
        graph = build_hil_demo_graph(checkpointer=checkpointer)
        result = await graph.ainvoke(
            {"question": "What about contractors?", "history": ()},
            context=HilContext(resolver=resolver),
            config={"configurable": {"thread_id": thread_id}},
        )

    assert not result.get("__interrupt__")
    assert "final_answer" in result
