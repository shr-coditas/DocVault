from functools import lru_cache
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.ai.agent.agent_manager import (
    Context,
    State,
    classify,
    detect_calendar_intent,
    guard,
    out_of_scope,
    rephrase,
    respond,
    run_calendar_agent,
    scope_gate,
    supervisor,
)
from app.ai.agent.checkpointer import get_checkpointer


def route(state: State) -> str:
    """Where the node that just ran decided to go."""
    return state["next_step"]


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> Any:
    builder = StateGraph(State, context_schema=Context)

    builder.add_node("guard", guard)
    builder.add_node("classify", classify)
    builder.add_node("detect_calendar_intent", detect_calendar_intent)
    builder.add_node("calendar_agent", run_calendar_agent)
    builder.add_node("rephrase", rephrase)
    builder.add_node("supervisor", supervisor)
    builder.add_node("scope_gate", scope_gate)
    builder.add_node("out_of_scope", out_of_scope)
    builder.add_node("respond", respond)

    builder.add_edge(START, "guard")

    builder.add_conditional_edges(
        "guard",
        route,
        ["classify", "respond"],
    )

    builder.add_conditional_edges(
        "classify",
        route,
        ["detect_calendar_intent", "respond"],
    )

    # Off by default: `calendar_write_enabled` (see app/config.py) keeps this
    # target unreachable until Sub-slice 8A Item 4 lands the human
    # confirmation gate in front of any write.
    builder.add_conditional_edges(
        "detect_calendar_intent",
        route,
        ["calendar_agent", "rephrase"],
    )
    builder.add_edge("calendar_agent", "respond")

    # Rephrasing may discover an ambiguous reference.
    builder.add_conditional_edges(
        "rephrase",
        route,
        ["supervisor", "respond"],
    )

    builder.add_conditional_edges(
        "supervisor",
        route,
        ["respond", "scope_gate", "out_of_scope"],
    )

    # A borderline verdict pauses here for a human yes/no before continuing.
    builder.add_conditional_edges(
        "scope_gate",
        route,
        ["respond", "out_of_scope"],
    )

    # This node only sets the fixed decline response.
    builder.add_edge("out_of_scope", "respond")

    # Respond assembles the final QueryOutcome.
    builder.add_edge("respond", END)

    return builder.compile(name="docvault_query", checkpointer=checkpointer)


@lru_cache(maxsize=1)
def _cached_graph(checkpointer: BaseCheckpointSaver | None) -> Any:
    return build_graph(checkpointer=checkpointer)


def get_graph() -> Any:
    """The compiled graph, checkpointed whenever app startup has one ready.

    Cached by the checkpointer instance (a process-wide singleton once
    ``app.main``'s lifespan is running), so this still returns the same
    compiled graph object on every call within one process - same as the old
    parameterless ``@lru_cache`` did, just keyed on the current checkpointer
    instead of always being ``None``.
    """
    return _cached_graph(get_checkpointer())


def draw_graph() -> str:
    """
    uv run python -c "from app.ai.agent.graph_manager import draw_graph; print(draw_graph())"
    """
    return str(get_graph().get_graph().draw_mermaid())
