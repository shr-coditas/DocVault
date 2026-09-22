"""Walk (and optionally fork from) a conversation's LangGraph checkpoint history.

Every completed super-step writes a checkpoint. This lists them oldest to
newest for one thread (a conversation id), and can replay the graph from an
older checkpoint instead of the latest one - LangGraph's "time travel":
the same mechanism a debugger's step-back would use, but backed by durable
storage instead of an in-memory call stack.

    # list every checkpoint for a conversation that has already had a turn
    uv run python -m app.scripts.inspect_graph_history --thread-id <conversation_id>

    # fork from an earlier checkpoint with a different question, replaying
    # only the nodes from that point onward - needs the same actor/workspace
    # context the original turn ran with, same as run_agent.py
    uv run python -m app.scripts.inspect_graph_history --thread-id <conversation_id> \
        --replay-from <checkpoint_id> --question "..." \
        --workspace-id <uuid> --user-id <uuid> --offline
"""

import argparse
import asyncio
import sys
import uuid
from typing import Any, cast

if sys.platform == "win32":
    # psycopg3's async driver (used by the checkpointer) refuses Windows'
    # default ProactorEventLoop - see app/ai/agent/checkpointer.py. Only
    # matters running this script directly on a Windows dev box; the real
    # containers are Linux.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from langchain_core.runnables import Runnable
from langgraph.types import StateSnapshot

from app.ai.agent.agent_manager import Context
from app.ai.agent.checkpointer import checkpointer_lifespan
from app.ai.agent.graph_manager import build_graph
from app.ai.agent.llm_response_dto import ScopeDecision, ScopeVerdict
from app.ai.agent.workflow_manager import create_decision_model
from app.config import get_settings
from app.db.session import async_session_factory, dispose_engine
from app.repository.document_repository import DocumentRepository
from app.repository.document_summary_repository import DocumentSummaryRepository
from app.repository.user_repository import UserRepository
from app.services.ai_types import DocumentBrief
from app.services.answer_service import CitedAnswerGenerator
from app.services.contextual_query_service import get_default_contextual_resolver
from app.services.document_access import document_access_filter
from app.services.embedding_service import get_default_embedder
from app.services.llm_service import get_default_chat_model
from app.services.reranking_service import get_default_reranker
from app.services.search_service import SearchService
from app.utils.logging import configure_logging


class OfflineSupervisor:
    """Same fail-open stand-in run_agent.py uses - no provider key needed."""

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> ScopeDecision:
        return ScopeDecision(verdict=ScopeVerdict.IN_SCOPE, reason="offline_fail_open")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="List, or fork from, a conversation's checkpoint history."
    )
    parser.add_argument("--thread-id", required=True, help="a conversation id")
    parser.add_argument(
        "--replay-from",
        default=None,
        metavar="CHECKPOINT_ID",
        help="fork from this checkpoint instead of just listing history",
    )
    parser.add_argument("--question", default=None, help="a new question for --replay-from")
    parser.add_argument("--workspace-id", type=uuid.UUID, default=None)
    parser.add_argument("--user-id", type=uuid.UUID, default=None)
    parser.add_argument("--document-id", type=uuid.UUID, action="append", default=None)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use the scripted supervisor instead of calling a provider",
    )
    return parser.parse_args()


def _describe(snapshot: StateSnapshot) -> str:
    checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
    step = snapshot.metadata.get("step") if snapshot.metadata else "?"
    source = snapshot.metadata.get("source") if snapshot.metadata else "?"
    next_nodes = ",".join(snapshot.next) or "(end)"
    return (
        f"step={step!s:<3} checkpoint={checkpoint_id[:8]}  "
        f"source={source:<10} next={next_nodes:<12} created_at={snapshot.created_at}"
    )


async def _list_history(graph: Any, thread_id: str) -> int:
    config = {"configurable": {"thread_id": thread_id}}
    # aget_state_history yields newest first; reverse so the run reads top to
    # bottom the way it happened
    history = [snapshot async for snapshot in graph.aget_state_history(config)]
    for snapshot in reversed(history):
        print(_describe(snapshot))
    if not history:
        print(f"no checkpoints found for thread {thread_id} - has it had a turn yet?")
        return 1
    return 0


async def _replay(graph: Any, args: argparse.Namespace) -> int:
    if args.workspace_id is None or args.user_id is None:
        print("--replay-from needs --workspace-id and --user-id, same as run_agent.py")
        return 1

    config = {"configurable": {"thread_id": args.thread_id, "checkpoint_id": args.replay_from}}
    snapshot = await graph.aget_state(config)
    if snapshot.values is None or not snapshot.values:
        print(f"no checkpoint {args.replay_from} found on thread {args.thread_id}")
        return 1
    print(f"forking from checkpoint {args.replay_from[:8]} (next={','.join(snapshot.next)})")

    settings = get_settings()
    async with async_session_factory() as session:
        actor = await UserRepository(session).get(args.user_id)
        if actor is None:
            raise ValueError("that user does not exist")

        document_ids = tuple(args.document_id) if args.document_id else None
        document_summaries: tuple[DocumentBrief, ...] = ()
        if document_ids is not None:
            access = await document_access_filter(session, actor.id, args.workspace_id)
            documents = await DocumentRepository(session).accessible_active_by_ids(
                args.workspace_id, document_ids, access=access
            )
            summaries = await DocumentSummaryRepository(session).list_for_documents(document_ids)
            by_id = {summary.document_id: summary.summary for summary in summaries}
            documents_by_id = {document.id: document for document in documents}
            document_summaries = tuple(
                DocumentBrief(
                    document_id=document_id,
                    title=documents_by_id[document_id].title,
                    summary=by_id[document_id],
                )
                for document_id in document_ids
                if document_id in by_id
            )

        context = Context(
            actor=actor,
            workspace_id=args.workspace_id,
            search=SearchService(session, get_default_embedder(), reranker=get_default_reranker()),
            answers=CitedAnswerGenerator(get_default_chat_model()),
            supervisor=cast(
                Runnable[Any, Any],
                OfflineSupervisor() if args.offline else create_decision_model(settings),
            ),
            settings=settings,
            document_ids=document_ids,
            resolver=get_default_contextual_resolver(),
        )

        # Rewriting state here, then invoking with `None` input, is the fork:
        # the graph continues from this checkpoint's pending nodes with one
        # or more values changed, rather than replaying it verbatim or
        # restarting the turn from `guard`. aupdate_state does not mutate
        # the checkpoint in place - it writes a new one and returns a config
        # pointing at it, which the resume below must use instead of the
        # original `config`.
        update: dict[str, Any] = {}
        if args.question:
            update["question"] = args.question
        if document_summaries:
            update["document_summaries"] = document_summaries
            update["summaries_complete"] = len(document_summaries) == len(document_ids or ())
        if update:
            config = await graph.aupdate_state(config, update)

        result = await graph.ainvoke(None, context=context, config=config)

    outcome = result["outcome"]
    print(f"replay decision  {outcome.decision.value}  ({outcome.reason})")
    print(f"replay question  {outcome.query}")
    if outcome.answer is not None:
        print()
        print(outcome.answer.text)
    else:
        print()
        print(outcome.message)
    return 0


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings)
    async with checkpointer_lifespan(settings.database_url) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        if args.replay_from:
            return await _replay(graph, args)
        return await _list_history(graph, args.thread_id)


async def _main() -> int:
    try:
        return await _run(_arguments())
    finally:
        await dispose_engine()


def main() -> None:
    raise SystemExit(asyncio.run(_main()))


if __name__ == "__main__":
    main()
