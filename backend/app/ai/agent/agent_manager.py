"""Nodes for the small, fail-open document-question graph."""

import asyncio
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

import structlog
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.config import get_config, get_stream_writer
from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from langsmith import traceable

from app.ai import prompts
from app.ai.agent.llm_response_dto import CalendarIntent, ScopeDecision, ScopeVerdict
from app.ai.agent.prompt_utils import (
    CALENDAR_INTENT_PROMPT,
    SUPERVISOR_PROMPT,
    make_calendar_intent_payload,
    make_scope_payload,
)
from app.config import Settings
from app.exceptions import AppError
from app.models.user import User
from app.services.ai_types import (
    ContextReason,
    ContextResolution,
    ConversationTurn,
    DocumentBrief,
    DraftAttempt,
    GeneratedAnswer,
    GuardrailOutcome,
    OutputVerdict,
    QueryDecision,
    QueryIntent,
    QueryOutcome,
    SearchHit,
    SearchMode,
    UnavailableDocument,
)
from app.services.answer_service import CitedAnswerGenerator
from app.services.contextual_query_service import (
    ContextualQueryResolver,
    ResolverUnavailableError,
)
from app.services.google_oauth_service import GoogleOAuthService
from app.services.guardrail_service import GuardrailService
from app.services.intent_service import RuleBasedIntentClassifier
from app.services.output_guardrail_service import check_output
from app.services.search_service import SearchService

logger = structlog.stdlib.get_logger("docvault.query")

RULES = RuleBasedIntentClassifier()

RULE_DECISIONS: dict[QueryIntent, QueryDecision] = {
    QueryIntent.DOCUMENT_QUESTION: QueryDecision.RETRIEVE,
    QueryIntent.CHITCHAT: QueryDecision.ANSWER_DIRECTLY,
    QueryIntent.OUT_OF_SCOPE: QueryDecision.DECLINE,
    QueryIntent.PROMPT_INJECTION: QueryDecision.BLOCK,
}

NON_RETRIEVAL_MESSAGES: dict[QueryDecision, str | None] = {
    QueryDecision.RETRIEVE: None,
    QueryDecision.ANSWER_DIRECTLY: prompts.CHITCHAT_MESSAGE,
    QueryDecision.DECLINE: prompts.DECLINE_MESSAGE,
    QueryDecision.BLOCK: prompts.BLOCK_MESSAGE,
    QueryDecision.CLARIFY: prompts.CLARIFICATION_MESSAGE,
    QueryDecision.SCOPE_UNAVAILABLE: prompts.SCOPE_UNAVAILABLE_MESSAGE,
}


@dataclass(slots=True)
class Context:
    """Request-scoped services and authorization-owned retrieval scope."""

    actor: User
    workspace_id: uuid.UUID
    search: SearchService
    answers: CitedAnswerGenerator
    supervisor: Runnable[Any, Any]
    settings: Settings
    document_ids: tuple[uuid.UUID, ...] | None = None
    unavailable_documents: tuple[UnavailableDocument, ...] = ()
    document_id: uuid.UUID | None = None
    limit: int | None = None
    semantic_min_score: float | None = None
    mode: SearchMode = SearchMode.HYBRID
    resolver: ContextualQueryResolver | None = None
    # Sub-slice 8A Item 2. Optional because an unconfigured deployment, a
    # script, or a test that never wired one must behave exactly as it did
    # before this node existed: no calendar detection, straight to the RAG
    # path.
    calendar_intent: Runnable[Any, Any] | None = None
    # Sub-slice 8A Item 3. Both optional for the same reason: an unconfigured
    # deployment or a test with neither wired must still work, just without a
    # calendar agent to route into.
    google_oauth: GoogleOAuthService | None = None
    calendar_agent_model: BaseChatModel | None = None

    @property
    def scope_degraded(self) -> bool:
        return bool(self.unavailable_documents)


class State(TypedDict):
    question: str
    history: tuple[ConversationTurn, ...]
    document_summaries: tuple[DocumentBrief, ...]
    summaries_complete: bool
    guardrails: NotRequired[GuardrailOutcome]
    intent: NotRequired[QueryIntent]
    confidence: NotRequired[float]
    decision: NotRequired[QueryDecision]
    reason: NotRequired[str]
    message: NotRequired[str]
    next_step: NotRequired[str]
    context_resolution: NotRequired[ContextResolution]
    # Sub-slice 8A Item 2: what detect_calendar_intent concluded. Recorded on
    # every turn (reset by that node, never left over from a previous one) so
    # Item 3 can route on it without re-asking the model.
    calendar_request: NotRequired[bool]
    calendar_reason: NotRequired[str]
    outcome: NotRequired[QueryOutcome]


@traceable(name="guard", tags={"node": "guard", "graph": "docvault_query"})
async def guard(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Also clears ``message`` for the new turn.

    ``guard`` is every turn's entry point, and ``message`` is the one ``State``
    field ``respond`` treats as "an earlier node already decided the final
    reply" (see its ``should_retrieve`` check) - without an explicit reset
    here, a decline/clarify from a *previous* turn would stay checkpointed
    under this thread_id and silently short-circuit retrieval on a later,
    unrelated turn that never set it itself.
    """
    question = state["question"]
    guardrails = await GuardrailService(settings=runtime.context.settings).run(question)
    if guardrails.passed:
        return {"guardrails": guardrails, "message": None, "next_step": "classify"}

    failure = guardrails.failure
    assert failure is not None
    return {
        "guardrails": guardrails,
        "intent": QueryIntent.OUT_OF_SCOPE,
        "confidence": 1.0,
        "decision": QueryDecision.BLOCK,
        "reason": f"{failure.name}: {failure.detail}",
        "message": None,
        "next_step": "respond",
    }


@traceable(name="classify", tags={"node": "classify", "graph": "docvault_query"})
async def classify(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    context = runtime.context
    judgement = await RULES.classify(state["question"])
    decision = RULE_DECISIONS[judgement.intent]
    update: dict[str, object] = {
        "intent": judgement.intent,
        "confidence": judgement.confidence,
        "decision": decision,
        "reason": judgement.reason,
        "next_step": "respond",
    }
    if decision is not QueryDecision.RETRIEVE:
        return update

    scope_failure = _scope_failure(state["question"], context)
    if scope_failure is not None:
        return {
            **update,
            "decision": QueryDecision.SCOPE_UNAVAILABLE,
            "reason": scope_failure,
        }
    return {**update, "next_step": "detect_calendar_intent"}


@traceable(
    name="detect_calendar_intent",
    tags={"node": "detect_calendar_intent", "graph": "docvault_query"},
)
async def detect_calendar_intent(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Decide whether this turn wants to write to the user's Google account.

    Placed after ``classify`` so guard has already rejected junk and the rule
    classifier has handled chitchat and injection for free - only a real
    document question ever costs this call.

    It runs *before* ``rephrase`` on purpose. Rephrasing rewrites a follow-up
    into a standalone document query, which is exactly the wrong shape here:
    *"add that to my calendar"* would come back as something like *"what is the
    team outing date"*, and the request to record it would be gone. This node
    therefore reads the raw question plus the previous turn instead.

    Fails open to the RAG path, the way ``supervisor`` already does: an
    unconfigured model, a timeout, or a malformed response all mean "not a
    calendar request", because the cost of a wrong no is an ordinary document
    answer and the cost of a wrong yes is a tool loop nobody asked for.

    Routes into the calendar subgraph only when both this call says yes *and*
    ``settings.calendar_write_enabled`` is on - the flag defaults off because
    Item 4's human confirmation gate does not exist yet (see
    ``app.config.Settings.calendar_write_enabled``), so a deployment that
    never turns it on keeps today's behaviour: a detected request still
    answers from documents.
    """
    context = runtime.context
    model = context.calendar_intent
    if model is None:
        return {
            "calendar_request": False,
            "calendar_reason": "detector_unconfigured",
            "next_step": "rephrase",
        }

    try:
        result = await asyncio.wait_for(
            model.ainvoke(
                [
                    SystemMessage(content=CALENDAR_INTENT_PROMPT),
                    HumanMessage(
                        content=make_calendar_intent_payload(
                            state["question"],
                            state["history"],
                        )
                    ),
                ]
            ),
            timeout=context.settings.agent_timeout_seconds,
        )
        if not isinstance(result, CalendarIntent):
            raise TypeError("the calendar router returned an invalid intent")
    except Exception as exc:
        logger.warning(
            "calendar_intent_unavailable",
            workspace_id=str(context.workspace_id),
            actor_id=str(context.actor.id),
            failure_type=type(exc).__name__,
        )
        return {
            "calendar_request": False,
            "calendar_reason": "detector_unavailable",
            "next_step": "rephrase",
        }

    logger.info(
        "calendar_intent_decision",
        workspace_id=str(context.workspace_id),
        actor_id=str(context.actor.id),
        is_calendar_request=result.is_calendar_request,
        reason=result.reason,
        history_turns=len(state["history"]),
    )
    route_to_calendar = result.is_calendar_request and context.settings.calendar_write_enabled
    return {
        "calendar_request": result.is_calendar_request,
        "calendar_reason": result.reason,
        "next_step": "calendar_agent" if route_to_calendar else "rephrase",
    }


async def _user_calendar_timezone(calendar_resource: Any, context: Context) -> str:
    """The user's own Google Calendar timezone, else the server-wide setting.

    One server-wide ``calendar_default_timezone`` is wrong for every user
    outside it - "1 pm" from a user in India landed at 1 pm UTC. A failure or
    an unusable answer here must not cost the turn, so it falls back quietly.
    """
    from app.ai.calendar_agent import fetch_calendar_timezone

    fallback = context.settings.calendar_default_timezone
    try:
        timezone = await asyncio.wait_for(
            fetch_calendar_timezone(calendar_resource),
            timeout=context.settings.agent_timeout_seconds,
        )
    except Exception as exc:
        logger.warning(
            "calendar_timezone_unavailable",
            workspace_id=str(context.workspace_id),
            actor_id=str(context.actor.id),
            failure_type=type(exc).__name__,
        )
        return fallback
    return timezone or fallback


@traceable(name="calendar_agent", tags={"node": "calendar_agent", "graph": "docvault_query"})
async def run_calendar_agent(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Bridge into the calendar/tasks tool-calling subgraph (Sub-slice 8A Item 3).

    Reached only when ``detect_calendar_intent`` chose "calendar_agent" - both
    the intent check and the ``calendar_write_enabled`` gate live there, so
    this function only ever runs when it is meant to.

    Mints a fresh access token and a fresh tool set for this one turn (see
    ``calendar_agent.tools``), runs the inner message-based subgraph to
    completion, and folds its final reply back into this graph's plain-dict
    state so ``respond`` can assemble the outcome exactly as it does for
    chitchat - no retrieval, a fixed-shape decision, a message already
    written.

    Every failure here - unconfigured, not connected, token refresh failed,
    the subgraph itself raised - answers with a direct message rather than
    falling through to a document search: the underlying question ("add that
    to my calendar") is not itself a document question, and searching for it
    would not help. The one exception is ``GraphBubbleUp`` (``interrupt()``
    inside the subgraph's ``calendar_gate``, Item 4): that must propagate
    unchanged so the *outer* graph pauses too, rather than being mistaken for
    a subgraph failure - see the ``except`` split below and
    docs/decisions.md.

    Resuming re-runs this whole node from the top, same as every other
    node above an interrupt in this codebase - so a paused-then-resumed turn
    mints a second access token and rebuilds the tool list before reaching
    the subgraph again. Accepted cost; see calendar_agent's own
    ``calendar_gate`` docstring.
    """
    context = runtime.context
    oauth = context.google_oauth
    model = context.calendar_agent_model
    if oauth is None or model is None:
        return {
            "decision": QueryDecision.ANSWER_DIRECTLY,
            "reason": "calendar_agent_unconfigured",
            "message": prompts.CALENDAR_UNAVAILABLE_MESSAGE,
            "next_step": "respond",
        }

    status = await oauth.status(context.actor.id)
    if not status.connected or status.needs_reconnect:
        return {
            "decision": QueryDecision.ANSWER_DIRECTLY,
            "reason": "google_not_connected",
            "message": prompts.CALENDAR_NOT_CONNECTED_MESSAGE,
            "next_step": "respond",
        }

    try:
        access_token = await oauth.access_token(context.actor.id)
    except AppError as exc:
        logger.warning(
            "calendar_agent_token_unavailable",
            workspace_id=str(context.workspace_id),
            actor_id=str(context.actor.id),
            failure_type=type(exc).__name__,
        )
        return {
            "decision": QueryDecision.ANSWER_DIRECTLY,
            "reason": "google_token_unavailable",
            "message": prompts.CALENDAR_NOT_CONNECTED_MESSAGE,
            "next_step": "respond",
        }

    from app.ai.calendar_agent import Context as CalendarContext
    from app.ai.calendar_agent import (
        build_calendar_tools,
        build_google_resources,
        get_calendar_graph,
    )

    # Passing the parent's own ambient config through unchanged is what lets
    # a `calendar_gate` interrupt inside the subgraph reach this same
    # checkpointer/thread_id, instead of running as an unrelated invocation
    # with nothing to pause into. See graph_manager.get_calendar_graph.
    parent_config = get_config()
    try:
        calendar_resource, tasks_resource = build_google_resources(access_token.get_secret_value())
        tools = build_calendar_tools(
            calendar_resource=calendar_resource, tasks_resource=tasks_resource
        )
        timezone = await _user_calendar_timezone(calendar_resource, context)
        result = await asyncio.wait_for(
            get_calendar_graph().ainvoke(
                {"messages": [HumanMessage(content=state["question"])]},
                config=parent_config,
                context=CalendarContext(
                    model=model,
                    tools=tools,
                    default_timezone=timezone,
                ),
            ),
            # The tool loop can make several model and Google API calls in one
            # turn, unlike the single call every other node here makes.
            timeout=context.settings.agent_timeout_seconds * 3,
        )
        reply = result["messages"][-1].content
    except GraphBubbleUp:
        raise
    except Exception as exc:
        logger.warning(
            "calendar_agent_unavailable",
            workspace_id=str(context.workspace_id),
            actor_id=str(context.actor.id),
            failure_type=type(exc).__name__,
        )
        return {
            "decision": QueryDecision.ANSWER_DIRECTLY,
            "reason": "calendar_agent_failed",
            "message": prompts.CALENDAR_UNAVAILABLE_MESSAGE,
            "next_step": "respond",
        }

    logger.info(
        "calendar_agent_handled",
        workspace_id=str(context.workspace_id),
        actor_id=str(context.actor.id),
    )
    return {
        "decision": QueryDecision.ANSWER_DIRECTLY,
        "reason": "calendar_agent_handled",
        "message": str(reply),
        "next_step": "respond",
    }


@traceable(name="rephrase", tags={"node": "rephrase", "graph": "docvault_query"})
async def rephrase(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    history = state["history"]
    resolver = runtime.context.resolver
    if not history or resolver is None:
        return {"next_step": "supervisor"}

    get_stream_writer()({"type": "status", "text": "Reading conversation context..."})
    try:
        resolution = await resolver.resolve(state["question"], history)
    except ResolverUnavailableError as exc:
        logger.warning(
            "context_resolution_unavailable",
            workspace_id=str(runtime.context.workspace_id),
            actor_id=str(runtime.context.actor.id),
            failure_type=type(exc).__name__,
            history_turns=len(history),
            query_chars=len(state["question"]),
        )
        resolution = ContextResolution(
            standalone_query=state["question"],
            used_history=False,
            needs_clarification=False,
            reason_code=ContextReason.FALLBACK,
        )

    if resolution.needs_clarification:
        return {
            "context_resolution": resolution,
            "decision": QueryDecision.CLARIFY,
            "reason": resolution.reason_code.value,
            "message": prompts.CLARIFICATION_MESSAGE,
            "next_step": "respond",
        }

    return {
        "question": resolution.standalone_query,
        "context_resolution": resolution,
        "next_step": "supervisor",
    }


@traceable(
    name="supervisor",
    tags={
        "node": "supervisor",
        "graph": "docvault_query",
        "llm_model_used": "gemini-3.1-flash-lite",
    },
)
async def supervisor(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Use complete selected-document summaries only as a weak scope hint."""
    context = runtime.context
    if not state["summaries_complete"] or not state["document_summaries"]:
        return {"reason": "summaries_incomplete", "next_step": "respond"}

    get_stream_writer()({"type": "status", "text": "Checking document scope..."})
    try:
        result = await asyncio.wait_for(
            context.supervisor.ainvoke(
                [
                    SystemMessage(content=SUPERVISOR_PROMPT),
                    HumanMessage(
                        content=make_scope_payload(
                            state["question"],
                            state["document_summaries"],
                        )
                    ),
                ]
            ),
            timeout=context.settings.agent_timeout_seconds,
        )
        if not isinstance(result, ScopeDecision):
            raise TypeError("the supervisor returned an invalid scope decision")
    except Exception as exc:
        logger.warning(
            "supervisor_unavailable",
            workspace_id=str(context.workspace_id),
            actor_id=str(context.actor.id),
            failure_type=type(exc).__name__,
        )
        return {"reason": "supervisor_unavailable", "next_step": "respond"}

    logger.info(
        "supervisor_scope_decision",
        workspace_id=str(context.workspace_id),
        actor_id=str(context.actor.id),
        verdict=result.verdict.value,
        reason=result.reason,
        documents=len(state["document_summaries"]),
    )
    next_step = {
        ScopeVerdict.IN_SCOPE: "respond",
        ScopeVerdict.BORDERLINE: "scope_gate",
        ScopeVerdict.OUT_OF_SCOPE: "out_of_scope",
    }[result.verdict]
    return {"reason": result.reason, "next_step": next_step}


@traceable(name="scope_gate", tags={"node": "scope_gate", "graph": "docvault_query"})
async def scope_gate(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Pause for a human answer when the supervisor is unsure enough to ask.

    Only reached on a ``borderline`` verdict - a confident ``out_of_scope``
    verdict declines directly, with no interrupt. See docs/decisions.md,
    2026-09-22, for why this narrow pause does not reintroduce leased turns.

    Resuming re-runs this node from the top: nothing above the ``interrupt()``
    call does any work, so that costs nothing. The resume value must be the
    literal string ``"yes"``; anything else - including a typo or an empty
    string - is treated as ``"no"``, because a paused turn must never
    retrieve on an ambiguous answer.
    """
    del runtime
    answer = interrupt(
        {
            "type": "scope_confirmation",
            "question": (
                "This looks like it might be outside the workspace's document "
                f'scope. Search for "{state["question"]}" anyway?'
            ),
            "reason": state["reason"],
        }
    )
    if str(answer).strip().lower() == "yes":
        return {"next_step": "respond"}
    return {"reason": "scope_confirmation_declined", "next_step": "out_of_scope"}


@traceable(name="out_of_scope", tags={"node": "out_of_scope", "graph": "docvault_query"})
async def out_of_scope(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    del runtime
    return {
        "decision": QueryDecision.DECLINE,
        "reason": state["reason"],
        "message": prompts.DECLINE_MESSAGE,
    }


@traceable(name="respond", tags={"node": "respond", "graph": "docvault_query"})
async def respond(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Run the one search/one draft path and assemble the final outcome."""
    context = runtime.context
    # Re-coerced rather than trusted as-is: LangGraph's checkpoint serializer
    # flattens StrEnum members (QueryIntent, QueryDecision are both StrEnum)
    # to plain str on a resume/replay that reads this state back from a
    # checkpoint instead of the live Python object still on the call stack -
    # a single uninterrupted run never round-trips, so this only bites a
    # fault-tolerance resume or a time-travel replay. Construction from an
    # already-correct enum member is a no-op, so this is always safe.
    intent = QueryIntent(state["intent"])
    decision = QueryDecision(state["decision"])
    message = state.get("message")
    if message is None and decision is not QueryDecision.RETRIEVE:
        message = NON_RETRIEVAL_MESSAGES[decision]

    hits: tuple[SearchHit, ...] = ()
    selected_sources: tuple[SearchHit, ...] = ()
    answer: GeneratedAnswer | None = None
    verdict: OutputVerdict | None = None
    generation_attempts = 0
    should_retrieve = decision is QueryDecision.RETRIEVE and message is None

    if should_retrieve:
        result = await context.search.search(
            context.actor,
            context.workspace_id,
            state["question"],
            mode=context.mode,
            limit=context.limit,
            semantic_min_score=context.semantic_min_score,
            document_id=context.document_id,
            document_ids=(list(context.document_ids) if context.document_ids is not None else None),
        )
        hits = result.hits
        if not hits:
            message = prompts.NO_SOURCES_MESSAGE
        else:
            generation_attempts = 1
            # Emitted on the graph's "custom" stream channel - a no-op unless
            # the caller is consuming graph.astream(stream_mode="custom"), so
            # a plain ainvoke() (tests, scripts, the non-streaming API) never
            # notices this. See run_workflow_stream for the consuming side.
            writer = get_stream_writer()
            attempt: DraftAttempt | None = None
            async for event in context.answers.draft_stream(state["question"], hits):
                if isinstance(event, str):
                    writer({"type": "token", "text": event})
                else:
                    attempt = event
            assert attempt is not None
            selected_sources = attempt.selected_sources
            if attempt.draft is None:
                message = prompts.GENERATION_UNAVAILABLE_MESSAGE
            else:
                verdict = check_output(
                    attempt.draft.text,
                    selected_sources,
                    system_prompt=prompts.SYSTEM_PROMPT,
                    settings=context.settings,
                )
                if verdict.passed:
                    answer = context.answers.finalize_draft(
                        attempt.draft,
                        selected_sources,
                    )
                elif verdict.security_failure:
                    message = prompts.UNSAFE_OUTPUT_MESSAGE
                else:
                    message = prompts.REJECTED_ANSWER_MESSAGE

    logger.info(
        "query",
        workspace_id=str(context.workspace_id),
        actor_id=str(context.actor.id),
        intent=intent.value,
        decision=decision.value,
        reason=state["reason"],
        retrieval_performed=should_retrieve,
        hits=len(hits),
        answered=answer is not None if should_retrieve else None,
        query_chars=len(state["question"]),
    )
    outcome = QueryOutcome(
        query=state["question"],
        intent=intent,
        confidence=state["confidence"],
        decision=decision,
        reason=state["reason"],
        guardrails=state["guardrails"],
        retrieval_performed=should_retrieve,
        hits=hits,
        message=message,
        answer=answer,
        selected_sources=selected_sources,
        context_resolution=state.get("context_resolution"),
        scope_degraded=context.scope_degraded,
        unavailable_documents=context.unavailable_documents,
        output_verdict=verdict,
        generation_attempts=generation_attempts,
    )
    return {"outcome": outcome}


def _scope_failure(question: str, context: Context) -> str | None:
    if context.document_ids == ():
        return "selected_scope_empty"
    if context.scope_degraded and _names_unavailable(question, context.unavailable_documents):
        return "unavailable_document_named"
    return None


def _names_unavailable(question: str, documents: Sequence[UnavailableDocument]) -> bool:
    haystack = " ".join(question.casefold().split())
    for document in documents:
        candidates = {
            " ".join(document.title.casefold().split()),
            " ".join(document.file_name.rsplit(".", 1)[0].casefold().split()),
        }
        if any(len(candidate) >= 3 and candidate in haystack for candidate in candidates):
            return True
    return False
