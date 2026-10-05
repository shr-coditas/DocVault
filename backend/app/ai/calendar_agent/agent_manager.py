"""Nodes for the calendar/tasks tool-calling subgraph (Sub-slice 8A Item 3-4).

A separate message-based graph, not a retrofit of the main query graph:
``ToolNode`` needs a ``messages`` channel, and the main graph's plain-dict
``next_step`` routing has none. Bolting one on would touch every node in that
graph for no benefit to the six that do not call tools. See docs/decisions.md.

Sub-slice 8A Item 4 adds ``calendar_gate``, a human confirmation pause between
the model deciding to write and ``ToolNode`` actually running that write - see
``app.config.Settings.calendar_write_enabled`` for how the outer query graph
keeps this subgraph unreachable by default until a deployment is ready for it.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, tzinfo
from typing import Annotated, Any, Literal, NotRequired, TypedDict
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import structlog
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from langsmith import traceable

logger = structlog.stdlib.get_logger("docvault.calendar_agent")

# The only two tools that change the user's Google account (Item 3 binds
# nothing else - no update/move/delete). Any other tool call routes straight
# to ``tools`` with no pause; these two route through ``calendar_gate`` first.
WRITE_TOOL_NAMES = frozenset({"create_calendar_event", "create_google_task"})

CALENDAR_GATE_QUESTION = "Add this to your Google account?"
CALENDAR_GATE_DECLINED_MESSAGE = "Okay, I didn't add anything to your Google account."

CALENDAR_AGENT_PROMPT_TEMPLATE = """You help a DocVault user record something from a \
document answer into their own Google Calendar or Google Tasks.

Current date and time: {now} ({timezone}). Interpret every date and time the \
user gives in {timezone} unless they name a different timezone.

Use create_calendar_event for something with a start and end time. Use \
create_google_task for a to-do, reminder, or deadline with no fixed duration. \
You may call search_events or get_calendars_info first to check for a clash \
(search_events needs calendars_info, so call get_calendars_info first), but \
there is no tool to update, move, or delete an existing entry - never claim to \
have used one.

If the request does not clearly say what to create or when, ask a short \
clarifying question instead of calling a tool. After a tool call succeeds or is \
declined, reply in one or two plain sentences - no markdown, no tool-call syntax."""


@dataclass(slots=True)
class Context:
    model: BaseChatModel
    tools: list[BaseTool]
    default_timezone: str


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    # Set by every node that can route (``calendar_agent``, ``calendar_gate``)
    # so ``graph_manager.route`` can read it - same convention as the main
    # query graph's plain-dict routing.
    next_step: NotRequired[str]


def _system_prompt(timezone: str) -> SystemMessage:
    """``now`` is rendered in ``timezone`` itself, not UTC: labelling a UTC
    clock as the user's zone would shift "today"/"tomorrow" near midnight."""
    try:
        zone: tzinfo = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        zone, timezone = UTC, "UTC"
    now = datetime.now(zone).strftime("%Y-%m-%d %H:%M:%S")
    return SystemMessage(content=CALENDAR_AGENT_PROMPT_TEMPLATE.format(now=now, timezone=timezone))


def _route_after_model(message: AIMessage) -> str:
    if not message.tool_calls:
        return "__end__"
    if any(call["name"] in WRITE_TOOL_NAMES for call in message.tool_calls):
        return "calendar_gate"
    return "tools"


@traceable(name="calendar_agent", tags={"node": "calendar_agent", "graph": "docvault_calendar"})
async def calendar_agent(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    context = runtime.context
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [_system_prompt(context.default_timezone), *messages]

    model = context.model.bind_tools(context.tools)
    result = await model.ainvoke(messages)
    if not isinstance(result, AIMessage):
        raise TypeError("the calendar agent model returned a non-AIMessage")

    logger.info(
        "calendar_agent_step",
        tool_calls=[call["name"] for call in result.tool_calls],
    )
    return {"messages": [result], "next_step": _route_after_model(result)}


def _pending_write_call(message: AIMessage) -> ToolCall | None:
    for call in message.tool_calls:
        if call["name"] in WRITE_TOOL_NAMES:
            return call
    return None


def _proposed_details(call: ToolCall) -> dict[str, str | None]:
    """The pending write call's args, reshaped into a kind-neutral form.

    Both ``calendar_gate``'s interrupt payload and its parsed resume answer
    use this same ``title``/``start``/``end``/``notes`` shape regardless of
    which tool the model actually picked, so the human can switch Event/Task
    without the caller needing to know either schema.
    """
    args = call["args"]
    if call["name"] == "create_calendar_event":
        return {
            "title": args.get("summary"),
            "start": args.get("start_datetime"),
            "end": args.get("end_datetime"),
            "notes": args.get("description"),
        }
    return {
        "title": args.get("title"),
        "start": args.get("due"),
        "end": None,
        "notes": args.get("notes"),
    }


def _parse_gate_answer(
    answer: object,
) -> tuple[Literal["event", "task"] | None, dict[str, str | None]]:
    """``None`` for the decision means declined - including a garbled or
    missing answer, which must never be treated as consent to write."""
    if not isinstance(answer, dict):
        return None, {}
    decision = answer.get("decision")
    if decision not in ("event", "task"):
        return None, {}
    return decision, {
        "title": answer.get("title"),
        "start": answer.get("start"),
        "end": answer.get("end"),
        "notes": answer.get("notes"),
    }


def _build_tool_call(
    call: ToolCall,
    decision: Literal["event", "task"],
    edited: dict[str, str | None],
    proposed: dict[str, str | None],
    timezone: str,
) -> ToolCall:
    """The confirmed (and possibly edited or kind-switched) write call.

    An edited field overrides the model's original proposal; an absent one
    falls back to it. Switching kind never fails for lack of a field: an
    event has no ``notes``-only Task fields to lose, and a Task drops the
    event-only ``end``/``timezone`` it never needed.
    """
    title = edited.get("title") or proposed.get("title")
    start = edited.get("start") or proposed.get("start")
    end = edited.get("end") or proposed.get("end")
    notes = edited.get("notes") or proposed.get("notes")
    args: dict[str, Any]
    if decision == "event":
        args = {
            "summary": title,
            "start_datetime": start,
            "end_datetime": end or start,
            "timezone": timezone,
            "calendar_id": "primary",
            "description": notes,
        }
        name = "create_calendar_event"
    else:
        args = {"title": title, "due": start, "notes": notes}
        name = "create_google_task"
    return ToolCall(name=name, args=args, id=call["id"], type="tool_call")


@traceable(name="calendar_gate", tags={"node": "calendar_gate", "graph": "docvault_calendar"})
async def calendar_gate(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Pause before any write tool runs - the human confirms kind and details
    in one round trip (Sub-slice 8A Item 4).

    Only reached when the model's last message includes a create-event or
    create-task call (``_route_after_model``); read-only tool calls (search,
    calendar list) skip this gate entirely. If the model's message also
    carried other tool calls alongside the write - the prompt never asks it
    to, and no test has produced it - only the write call survives into the
    message ``ToolNode`` sees; the rest are dropped, since every tool call
    left on the message must get a real result once ``tools`` runs.

    Resuming re-runs this node from the top, same as ``scope_gate`` - but
    unlike that gate, the code that ran *before* this node (minting a Google
    access token, building the tool list) is not free to repeat, because it
    lives one node up in ``run_calendar_agent``, which also reruns whole on
    resume. Accepted cost: a token refresh is cheap, and correctness matters
    more here than shaving one redundant mint.
    """
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):
        raise TypeError("calendar_gate reached with no pending AI message")
    call = _pending_write_call(last)
    if call is None:
        raise RuntimeError("calendar_gate reached with no pending write tool call")

    proposed = _proposed_details(call)
    answer = interrupt(
        {
            "type": "calendar_confirmation",
            "question": CALENDAR_GATE_QUESTION,
            "reason": "calendar_write_pending",
            "payload": {"entry_kinds": ["event", "task"], "proposed": proposed},
        }
    )
    decision, edited = _parse_gate_answer(answer)
    if decision is None:
        declined = AIMessage(content=CALENDAR_GATE_DECLINED_MESSAGE, id=last.id)
        return {"messages": [declined], "next_step": "__end__"}

    updated_call = _build_tool_call(
        call, decision, edited, proposed, runtime.context.default_timezone
    )
    updated = AIMessage(content=last.content, tool_calls=[updated_call], id=last.id)
    return {"messages": [updated], "next_step": "tools"}
