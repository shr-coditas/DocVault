"""Human-in-the-loop: pause on an ambiguous follow-up, resume with an answer.

Not wired into the real chat API - see plan.html's Phase 4 for why (it would
need a DB migration for a new "awaiting input" message status, a relaxed
lifecycle constraint, a resume endpoint, and a concurrency guard). This
exercises LangGraph's interrupt()/Command(resume=...) for real, against
DocVault's actual ContextualQueryResolver, on its own small two-node graph -
so the production /conversations endpoint is completely untouched.

    # first call pauses and prints the clarifying question it needs
    uv run python -m app.scripts.demo_human_in_the_loop \
        "What about the other one?" \
        --history "What is the carry-over limit?" "Five days [1]." \
        --thread-id demo-1

    # second call, same --thread-id, resumes with the user's answer
    uv run python -m app.scripts.demo_human_in_the_loop \
        --thread-id demo-1 --resume "the maternity leave policy"
"""

import argparse
import asyncio
import sys
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

if sys.platform == "win32":
    # psycopg3's async driver (used by the checkpointer) refuses Windows'
    # default ProactorEventLoop - see app/ai/agent/checkpointer.py.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

from app.ai.agent.checkpointer import checkpointer_lifespan
from app.config import get_settings
from app.services.ai_types import ContextResolution, ConversationTurn
from app.services.contextual_query_service import (
    ContextualQueryResolver,
    get_default_contextual_resolver,
)


@dataclass(slots=True)
class HilContext:
    resolver: ContextualQueryResolver


class HilState(TypedDict):
    question: str
    history: tuple[ConversationTurn, ...]
    resolution: NotRequired[ContextResolution]
    final_answer: NotRequired[str]


async def resolve_reference(state: HilState, runtime: Runtime[HilContext]) -> dict[str, Any]:
    """Resolve a follow-up against history, pausing when it stays ambiguous.

    Resuming re-runs this node from the top: `resolver.resolve()` below runs
    again (a second LLM call - the real cost of this pattern), reaching the
    same ambiguous verdict, before hitting this same `interrupt()` call again
    - which this time returns the resume value instead of pausing again.
    """
    resolver = runtime.context.resolver
    resolution = await resolver.resolve(state["question"], state["history"])
    if not resolution.needs_clarification:
        return {"resolution": resolution, "question": resolution.standalone_query}

    clarified_question = interrupt(
        {"question": state["question"], "reason": resolution.reason_code.value}
    )
    return {"resolution": resolution, "question": clarified_question}


async def respond(state: HilState, runtime: Runtime[HilContext]) -> dict[str, Any]:
    del runtime
    return {"final_answer": f"standalone question resolved to: {state['question']!r}"}


def build_hil_demo_graph(checkpointer: Any = None) -> Any:
    builder = StateGraph(HilState, context_schema=HilContext)
    builder.add_node("resolve_reference", resolve_reference)
    builder.add_node("respond", respond)
    builder.add_edge(START, "resolve_reference")
    builder.add_edge("resolve_reference", "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=checkpointer)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demonstrate interrupt()/Command(resume=...) against the real resolver."
    )
    parser.add_argument("question", nargs="?", help="omit when using --resume")
    parser.add_argument(
        "--history",
        nargs="*",
        default=[],
        metavar="MESSAGE",
        help="alternating user and assistant messages, oldest first",
    )
    parser.add_argument("--thread-id", required=True)
    parser.add_argument(
        "--resume", default=None, metavar="ANSWER", help="resume a paused thread with this answer"
    )
    return parser.parse_args()


def _history(messages: list[str]) -> tuple[ConversationTurn, ...]:
    if len(messages) % 2:
        raise ValueError("--history takes alternating user and assistant messages")
    return tuple(
        ConversationTurn(messages[index], messages[index + 1])
        for index in range(0, len(messages), 2)
    )


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    config = {"configurable": {"thread_id": args.thread_id}}
    context = HilContext(resolver=get_default_contextual_resolver())

    async with checkpointer_lifespan(settings.database_url) as checkpointer:
        graph = build_hil_demo_graph(checkpointer=checkpointer)

        if args.resume is not None:
            result = await graph.ainvoke(Command(resume=args.resume), context=context, config=config)
        else:
            if not args.question:
                print("a question is required unless --resume is given")
                return 1
            result = await graph.ainvoke(
                {"question": args.question, "history": _history(args.history)},
                context=context,
                config=config,
            )

    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value
        print(f"paused: {payload['reason']}")
        print(f"clarifying question needed for: {payload['question']!r}")
        print(f"resume with: --thread-id {args.thread_id} --resume \"<answer>\"")
        return 0

    print(result["final_answer"])
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_run(_arguments())))


if __name__ == "__main__":
    main()
