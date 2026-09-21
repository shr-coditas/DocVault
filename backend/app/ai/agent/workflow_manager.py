"""Build the scope model and run one query turn."""

import os
import uuid
from typing import Any

import psycopg
import structlog
from langchain_core.runnables import Runnable

from app.ai.agent.agent_manager import Context
from app.ai.agent.checkpointer import get_checkpointer
from app.ai.agent.graph_manager import get_graph
from app.ai.agent.llm_response_dto import ScopeDecision
from app.config import Settings
from app.services.ai_types import QueryExecutionContext, QueryOutcome

logger = structlog.stdlib.get_logger("docvault.agent")

# What's worth one retry: the DB/network hiccupped, not that the turn failed.
# Everything the graph itself might reasonably fail on - a provider outage,
# an unsafe draft, an empty result - is already caught inside the nodes and
# returned as a QueryOutcome value, never raised here. So an exception
# reaching this point is, by construction, infra-shaped rather than a
# business outcome - but only these specific types are trusted to mean that;
# anything else propagates so a real bug is not silently retried and hidden.
_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    psycopg.OperationalError,
)


def create_decision_model(settings: Settings) -> Runnable[Any, Any]:
    from langchain.chat_models import init_chat_model

    provider = settings.agent_model_provider or settings.llm_provider
    model_name = settings.agent_model or settings.llm_model
    credentials: dict[str, Any] = {}
    if provider == "google_genai" and settings.google_studio_api_key:
        credentials["api_key"] = settings.google_studio_api_key
    model = init_chat_model(
        model=model_name,
        model_provider=provider,
        temperature=0,
        max_tokens=settings.agent_max_output_tokens,
        **credentials,
    )
    return model.with_structured_output(ScopeDecision)


def _langfuse_callbacks() -> list[Any]:
    """Trace the LangGraph query agent in Langfuse, alongside LangSmith.

    Opt-in via LANGFUSE_PUBLIC_KEY (and LANGFUSE_SECRET_KEY / LANGFUSE_HOST,
    read directly by the langfuse SDK) rather than through Settings - same
    pattern as the existing LANGSMITH_TRACING setup. See backend/.env.example.
    """
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


async def run_workflow(
    user_question: str,
    execution: QueryExecutionContext,
    context: Context,
    *,
    thread_id: str | None = None,
) -> QueryOutcome:
    """Run one bounded query turn and return the completed outcome.

    ``thread_id`` is the checkpointer's short-term-memory key - callers with a
    real conversation pass its id, so the graph's own state (not just the
    ``history`` already threaded through ``execution``) persists turn to turn.
    Callers without one (the one-off ``/query`` endpoint) get a fresh random
    id per call: the compiled graph requires *some* thread_id once a
    checkpointer is attached, but a call with no conversation has nothing to
    remember across, so a throwaway id is the correct scope.
    """
    resolved_thread_id = thread_id or str(uuid.uuid4())
    config={
    "recursion_limit": context.settings.agent_max_steps,
    "tags": ["docvault_query"],
    "metadata": {"workspace_id": str(context.workspace_id)},
    "run_name": f"docvault_query_{context.workspace_id}_{user_question[:20]}",
    "callbacks": _langfuse_callbacks(),
    "configurable": {"thread_id": resolved_thread_id},
    }
    inputs = {
        "question": user_question,
        "history": execution.history,
        "document_summaries": execution.document_summaries,
        "summaries_complete": execution.summaries_complete,
    }
    graph = get_graph()
    try:
        state = await graph.ainvoke(inputs, context=context, config=config)
    except _TRANSIENT_ERRORS as exc:
        # With a checkpointer attached, `None` input resumes from the last
        # completed super-step instead of the top of the turn - guard,
        # classify, whatever already ran does not run again. Without one
        # (get_checkpointer() is None outside app startup, e.g. scripts and
        # most tests) there is no checkpoint to resume from, so the only
        # correct retry is a full re-run with the original inputs.
        logger.warning(
            "graph_run_resumed_after_transient_failure",
            thread_id=resolved_thread_id,
            failure_type=type(exc).__name__,
        )
        retry_input = None if get_checkpointer() is not None else inputs
        state = await graph.ainvoke(retry_input, context=context, config=config)
    outcome: QueryOutcome = state["outcome"]
    return outcome
