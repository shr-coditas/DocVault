"""Compile the calendar/tasks tool-calling subgraph (Sub-slice 8A Item 3-4).

Compiled with the *same* checkpointer instance as the main query graph (see
``app.ai.agent.checkpointer.get_checkpointer``) and invoked from within one
node of that graph (``app.ai.agent.agent_manager.run_calendar_agent``) by
passing the ambient parent config through unchanged - the documented
"invoke a subgraph as a function" pattern. That shared checkpointer/config is
what lets ``calendar_gate``'s ``interrupt()`` (Item 4) pause and resume
correctly: with no checkpointer, calling ``interrupt()`` here would simply
raise, and with a *different* checkpointer or a fresh config, the pause would
have nowhere the outer graph's own resume call could find it. See
docs/decisions.md for the repro that established this.
"""

from functools import lru_cache
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from app.ai.agent.checkpointer import get_checkpointer
from app.ai.calendar_agent.agent_manager import Context, State, calendar_agent, calendar_gate


async def call_tools(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Run the model's pending tool call(s).

    ``handle_tool_errors=True`` is not the default - ``ToolNode`` otherwise
    only catches its own argument-validation errors and re-raises anything a
    tool itself throws (a Google 4xx included), which would crash the whole
    turn. Turning a raised exception into an error ``ToolMessage`` instead
    lets ``calendar_agent`` see what went wrong and tell the user in its own
    reply, the same way a failed search or draft degrades gracefully
    elsewhere in this codebase rather than raising.
    """
    return await ToolNode(runtime.context.tools, handle_tool_errors=True).ainvoke(state)


def route(state: State) -> str:
    """Where the node that just ran decided to go - same convention the main
    query graph's ``graph_manager.route`` uses."""
    return state["next_step"]


def build_calendar_graph(checkpointer: BaseCheckpointSaver | None = None) -> Any:
    builder = StateGraph(State, context_schema=Context)

    builder.add_node("calendar_agent", calendar_agent)
    builder.add_node("calendar_gate", calendar_gate)
    builder.add_node("tools", call_tools)

    builder.add_edge(START, "calendar_agent")
    builder.add_conditional_edges(
        "calendar_agent",
        route,
        {"calendar_gate": "calendar_gate", "tools": "tools", "__end__": END},
    )
    # A confirmed write proceeds to `tools`; a declined or garbled answer
    # ends the turn directly - see the diagram in AGENTS.md, Sub-slice 8A.
    builder.add_conditional_edges(
        "calendar_gate",
        route,
        {"tools": "tools", "__end__": END},
    )
    builder.add_edge("tools", "calendar_agent")

    return builder.compile(name="docvault_calendar", checkpointer=checkpointer)


@lru_cache(maxsize=1)
def _cached_calendar_graph(checkpointer: BaseCheckpointSaver | None) -> Any:
    return build_calendar_graph(checkpointer=checkpointer)


def get_calendar_graph() -> Any:
    """The compiled subgraph, checkpointed whenever app startup has one ready.

    Cached by the checkpointer instance, mirroring
    ``app.ai.agent.graph_manager.get_graph`` - both graphs key off the same
    process-wide singleton, so they always share one checkpointer once
    ``app.main``'s lifespan is running, and neither has one otherwise.
    """
    return _cached_calendar_graph(get_checkpointer())
