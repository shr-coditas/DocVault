"""Build the scope model and run one query turn."""

import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

import psycopg
import structlog
from langchain_core.runnables import Runnable
from langgraph.types import Command

from app.ai.agent.agent_manager import Context
from app.ai.agent.checkpointer import get_checkpointer
from app.ai.agent.graph_manager import get_graph
from app.ai.agent.llm_response_dto import CalendarIntent, ScopeDecision
from app.config import Settings
from app.services.ai_types import (
    QueryExecutionContext,
    QueryInterrupt,
    QueryOutcome,
    QueryStatus,
)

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


def _chat_model(
    settings: Settings,
    *,
    provider: str,
    model_name: str,
) -> Any:
    from langchain.chat_models import init_chat_model

    credentials: dict[str, Any] = {}
    if provider == "google_genai" and settings.google_studio_api_key:
        credentials["api_key"] = settings.google_studio_api_key
    return init_chat_model(
        model=model_name,
        model_provider=provider,
        temperature=0,
        max_tokens=settings.agent_max_output_tokens,
        **credentials,
    )


def _structured_model(
    settings: Settings,
    schema: type[Any],
    *,
    provider: str,
    model_name: str,
) -> Runnable[Any, Any]:
    model = _chat_model(settings, provider=provider, model_name=model_name)
    return model.with_structured_output(schema)


def create_decision_model(settings: Settings) -> Runnable[Any, Any]:
    return _structured_model(
        settings,
        ScopeDecision,
        provider=settings.agent_model_provider or settings.llm_provider,
        model_name=settings.agent_model or settings.llm_model,
    )


def create_calendar_intent_model(settings: Settings) -> Runnable[Any, Any]:
    """The cheap yes/no router for Sub-slice 8A.

    Falls back through the agent model to the answering model, so this is
    configurable without being mandatory - an unset pair behaves exactly like
    the supervisor's model choice rather than failing at startup.
    """
    return _structured_model(
        settings,
        CalendarIntent,
        provider=(
            settings.calendar_intent_model_provider
            or settings.agent_model_provider
            or settings.llm_provider
        ),
        model_name=(settings.calendar_intent_model or settings.agent_model or settings.llm_model),
    )


def create_calendar_agent_model(settings: Settings) -> Any:
    """The tool-calling model for Sub-slice 8A Item 3's calendar subgraph.

    Returns the bare chat model, not a structured-output wrapper: the
    subgraph calls ``.bind_tools(...)`` itself once the per-turn tool list is
    built from the caller's live Google credentials (see
    ``calendar_agent.agent_manager``) - binding here would fix the tool list
    at settings-load time, before any user is known. Shares the agent model
    setting with the supervisor rather than adding a third model knob; unlike
    the cheap yes/no detector, tool selection benefits from the same model
    quality the supervisor already uses.
    """
    return _chat_model(
        settings,
        provider=settings.agent_model_provider or settings.llm_provider,
        model_name=settings.agent_model or settings.llm_model,
    )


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


def _run_config(user_question: str, context: Context, resolved_thread_id: str) -> dict[str, Any]:
    return {
        "recursion_limit": context.settings.agent_max_steps,
        "tags": ["docvault_query"],
        "metadata": {"workspace_id": str(context.workspace_id)},
        "run_name": f"docvault_query_{context.workspace_id}_{user_question[:20]}",
        "callbacks": _langfuse_callbacks(),
        "configurable": {"thread_id": resolved_thread_id},
    }


def _run_inputs(user_question: str, execution: QueryExecutionContext) -> dict[str, Any]:
    return {
        "question": user_question,
        "history": execution.history,
        "document_summaries": execution.document_summaries,
        "summaries_complete": execution.summaries_complete,
    }


def _resume_config(context: Context, thread_id: str) -> dict[str, Any]:
    return {
        "recursion_limit": context.settings.agent_max_steps,
        "tags": ["docvault_query", "docvault_query_resume"],
        "metadata": {"workspace_id": str(context.workspace_id)},
        "run_name": f"docvault_query_resume_{context.workspace_id}",
        "callbacks": _langfuse_callbacks(),
        "configurable": {"thread_id": thread_id},
    }


def _interrupt_from_value(value: dict[str, Any]) -> QueryInterrupt:
    return QueryInterrupt(
        type=value["type"],
        question=value["question"],
        reason=value["reason"],
        payload=value.get("payload"),
    )


def _interrupt_or_outcome(state: dict[str, Any]) -> QueryOutcome | QueryInterrupt:
    interrupts = state.get("__interrupt__")
    if interrupts:
        return _interrupt_from_value(interrupts[0].value)
    outcome: QueryOutcome = state["outcome"]
    return outcome


def _custom_stream_item(payload: dict[str, Any]) -> str | QueryStatus | None:
    """Tell a ``respond`` token delta apart from a node's interim status note.

    Both are written through ``get_stream_writer()`` as ``{"type": ..., "text":
    ...}`` dicts (see ``agent_manager.respond``/``rephrase``/``supervisor``) -
    only the ``type`` distinguishes them, since both carry a non-empty
    ``text``. Anything without a recognized ``type`` is dropped rather than
    guessed at, so a future writer call must opt in deliberately.
    """
    text = payload.get("text")
    if not text:
        return None
    if payload.get("type") == "status":
        return QueryStatus(text=text)
    if payload.get("type") == "token":
        return text
    return None


async def _stream_result(
    config: dict[str, Any], final_state: dict[str, Any] | None
) -> QueryOutcome | QueryInterrupt:
    """Decide what a finished stream produced: a pause, or this turn's outcome.

    ``astream``'s ``"values"``/``"custom"`` modes do not reliably surface
    ``__interrupt__`` the way ``ainvoke``'s return value does, so the
    checkpoint's own state snapshot - the stable, documented way to read a
    pause regardless of streaming mode - is checked *first*. An ``outcome``
    in the streamed state cannot be trusted on its own: the thread_id is
    per-conversation, so a turn that pauses before ``respond`` still streams
    the previous turn's checkpointed ``outcome``, and trusting it would save
    that stale answer again instead of the pause.
    """
    snapshot = await get_graph().aget_state(config)
    interrupts = [item for task in snapshot.tasks for item in task.interrupts]
    if interrupts:
        return _interrupt_from_value(interrupts[0].value)
    if final_state is not None and "outcome" in final_state:
        outcome: QueryOutcome = final_state["outcome"]
        return outcome
    raise RuntimeError("the graph stream ended without a final outcome or interrupt")


async def run_workflow(
    user_question: str,
    execution: QueryExecutionContext,
    context: Context,
    *,
    thread_id: str | None = None,
) -> QueryOutcome | QueryInterrupt:
    """Run one bounded query turn and return the completed outcome.

    ``thread_id`` is the checkpointer's short-term-memory key - callers with a
    real conversation pass its id, so the graph's own state (not just the
    ``history`` already threaded through ``execution``) persists turn to turn.
    Callers without one (the one-off ``/query`` endpoint) get a fresh random
    id per call: the compiled graph requires *some* thread_id once a
    checkpointer is attached, but a call with no conversation has nothing to
    remember across, so a throwaway id is the correct scope.

    May return a ``QueryInterrupt`` instead of a completed outcome if the
    graph paused at the HITL scope-confirmation gate - the caller resumes it
    with ``resume_workflow``, on the same ``thread_id``.
    """
    resolved_thread_id = thread_id or str(uuid.uuid4())
    config = _run_config(user_question, context, resolved_thread_id)
    inputs = _run_inputs(user_question, execution)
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
    return _interrupt_or_outcome(state)


async def run_workflow_stream(
    user_question: str,
    execution: QueryExecutionContext,
    context: Context,
    *,
    thread_id: str | None = None,
) -> AsyncIterator[str | QueryStatus | QueryOutcome | QueryInterrupt]:
    """Like ``run_workflow``, but yield the answer as it is written.

    Yields token deltas (``str``) written by the ``respond`` node's
    ``get_stream_writer()`` calls, in order, then exactly one
    ``QueryOutcome``/``QueryInterrupt`` as the last item - the same value
    ``run_workflow`` would have returned outright. Guard/classify still run to
    completion before the first item can appear, but ``rephrase`` and
    ``supervisor`` each write one ``QueryStatus`` note before their own LLM
    call, so a multi-turn thread has *something* to show during that wait
    rather than looking frozen; a paused turn (the scope-confirmation gate)
    yields no answer tokens at all, since ``respond`` never runs before the
    pause.

    No transient-error retry here, unlike ``run_workflow``: a retry after a
    partial stream would either re-emit tokens the caller already forwarded to
    a client or silently swallow them, and neither is a safe default for a
    fault this method cannot see into. A transient failure surfaces to the
    caller as an exception instead.
    """
    resolved_thread_id = thread_id or str(uuid.uuid4())
    config = _run_config(user_question, context, resolved_thread_id)
    inputs = _run_inputs(user_question, execution)
    graph = get_graph()
    final_state: dict[str, Any] | None = None
    async for mode, payload in graph.astream(
        inputs, context=context, config=config, stream_mode=["custom", "values"]
    ):
        if mode == "custom" and isinstance(payload, dict):
            item = _custom_stream_item(payload)
            if item is not None:
                yield item
        elif mode == "values":
            final_state = payload
    yield await _stream_result(config, final_state)


async def resume_workflow(
    answer: str | dict[str, Any],
    context: Context,
    *,
    thread_id: str,
) -> QueryOutcome | QueryInterrupt:
    """Resume a turn paused at a human-in-the-loop gate.

    ``answer`` becomes whichever gate is currently paused' ``interrupt()``
    return value: ``scope_gate`` expects a literal ``"yes"``
    (case/whitespace-insensitive) to proceed, anything else declines;
    ``calendar_gate`` (Sub-slice 8A Item 4) expects a
    ``{"decision": "event"|"task", ...}`` dict instead, and treats anything
    else - including a plain string - as declined. No transient-error retry
    here, for the same reason ``run_workflow_stream`` has none: unlike a
    fresh turn, ``None`` would resume from the last checkpoint rather than
    re-supplying the human answer, so a blind retry could silently drop it.
    """
    config = _resume_config(context, thread_id)
    graph = get_graph()
    state = await graph.ainvoke(Command(resume=answer), context=context, config=config)
    return _interrupt_or_outcome(state)


async def resume_workflow_stream(
    answer: str | dict[str, Any],
    context: Context,
    *,
    thread_id: str,
) -> AsyncIterator[str | QueryStatus | QueryOutcome | QueryInterrupt]:
    """Like ``resume_workflow``, but yield the answer as it is written."""
    config = _resume_config(context, thread_id)
    graph = get_graph()
    final_state: dict[str, Any] | None = None
    async for mode, payload in graph.astream(
        Command(resume=answer), context=context, config=config, stream_mode=["custom", "values"]
    ):
        if mode == "custom" and isinstance(payload, dict):
            item = _custom_stream_item(payload)
            if item is not None:
                yield item
        elif mode == "values":
            final_state = payload
    yield await _stream_result(config, final_state)
