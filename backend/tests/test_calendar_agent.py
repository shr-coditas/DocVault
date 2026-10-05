"""The calendar/tasks tool-calling subgraph (Sub-slice 8A Item 3-4).

Three layers, tested separately:

* the subgraph itself (``calendar_agent`` <-> ``calendar_gate`` <->
  ``tools``) driven directly with a scripted model and fake Google resources
  - no network, no real Google account, no ``QueryService``;
* ``calendar_gate`` itself - kind switching, edits, decline, a garbled answer;
* the outer graph's bridge node (``run_calendar_agent``), which mints a token,
  builds the tools, runs the subgraph, and folds the reply back into the main
  graph's plain-dict state - and every way that bridge fails open with a direct
  message instead of falling through to a document search.

Every test that reaches a write tool call now needs a checkpointer -
``calendar_gate``'s ``interrupt()`` (Item 4) raises without one. An
``InMemorySaver`` is enough: the pause/resume mechanism it exercises is the
same regardless of which ``BaseCheckpointSaver`` backs it, and
``test_scope_gate.py`` already covers that same mechanism against the real
Postgres-backed one. Tests with no write tool call (a plain reply, or a
failure before the model ever runs) still need no checkpointer at all.
"""

import json
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.ai import calendar_agent as calendar_agent_package
from app.ai.agent import checkpointer as main_checkpointer
from app.ai.agent.agent_manager import Context
from app.ai.agent.graph_manager import build_graph, get_graph
from app.ai.calendar_agent import Context as CalendarContext
from app.ai.calendar_agent import (
    build_calendar_graph,
    build_calendar_tools,
    fetch_calendar_timezone,
)
from app.ai.calendar_agent.agent_manager import CALENDAR_GATE_DECLINED_MESSAGE, _system_prompt
from app.exceptions import ServiceUnavailableError
from app.services.ai_types import QueryDecision
from app.services.answer_service import CitedAnswerGenerator
from tests.fakes import (
    FakeCalendarResource,
    FakeChatModel,
    FakeGoogleOAuth,
    FakeTasksResource,
    OfflineCalendarRouter,
    OfflineSupervisor,
    ScriptedToolCallingModel,
)
from tests.test_query_agent import ACTOR_ID, WORKSPACE_ID, RecordingSearch, actor, brief, settings

CONFIG = {"configurable": {"thread_id": "calendar-test-thread"}}

ALL_TOOL_NAMES = {
    "create_calendar_event",
    "search_events",
    "get_calendars_info",
    "create_google_task",
}

EVENT_ARGS = {
    "summary": "Team outing",
    "start_datetime": "2026-11-14 10:00:00",
    "end_datetime": "2026-11-14 12:00:00",
    "timezone": "UTC",
}


def _tool_call(name: str, args: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id}


# -- the subgraph itself --------------------------------------------------


async def test_the_agent_creates_a_calendar_event() -> None:
    calendar = FakeCalendarResource()
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=FakeTasksResource())
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
        AIMessage(content="Added the team outing to your calendar for 14 November."),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    paused = await graph.ainvoke(
        {"messages": [HumanMessage(content="Add the team outing to my calendar")]},
        context=context,
        config=CONFIG,
    )
    interrupt = paused["__interrupt__"][0].value
    assert interrupt["type"] == "calendar_confirmation"
    assert interrupt["payload"]["proposed"]["title"] == "Team outing"
    assert calendar.created_events == []  # nothing written before confirmation

    result = await graph.ainvoke(
        Command(resume={"decision": "event"}), context=context, config=CONFIG
    )

    assert [event["summary"] for event in calendar.created_events] == ["Team outing"]
    assert (
        result["messages"][-1].content == "Added the team outing to your calendar for 14 November."
    )
    assert model.bound_tools is not None
    assert {tool.name for tool in model.bound_tools} == ALL_TOOL_NAMES


async def test_the_agent_creates_a_google_task() -> None:
    tasks = FakeTasksResource()
    tools = build_calendar_tools(calendar_resource=FakeCalendarResource(), tasks_resource=tasks)
    model = ScriptedToolCallingModel(
        AIMessage(
            content="",
            tool_calls=[
                _tool_call(
                    "create_google_task",
                    {"title": "Renew the contract", "due": "2026-10-05T00:00:00Z"},
                )
            ],
        ),
        AIMessage(content="Added a task to renew the contract."),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Remind me to renew the contract")]},
        context=context,
        config=CONFIG,
    )
    result = await graph.ainvoke(
        Command(resume={"decision": "task"}), context=context, config=CONFIG
    )

    assert [task["title"] for task in tasks.created_tasks] == ["Renew the contract"]
    assert result["messages"][-1].content == "Added a task to renew the contract."


async def test_confirming_a_different_kind_switches_the_tool() -> None:
    """The model proposed an event; the human picks Task instead."""
    calendar = FakeCalendarResource()
    tasks = FakeTasksResource()
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=tasks)
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
        AIMessage(content="Added a task for the team outing instead."),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Add the team outing")]},
        context=context,
        config=CONFIG,
    )
    result = await graph.ainvoke(
        Command(resume={"decision": "task", "notes": "bring snacks"}),
        context=context,
        config=CONFIG,
    )

    assert calendar.created_events == []
    assert len(tasks.created_tasks) == 1
    assert tasks.created_tasks[0]["title"] == "Team outing"
    assert tasks.created_tasks[0]["notes"] == "bring snacks"
    assert result["messages"][-1].content == "Added a task for the team outing instead."


async def test_declining_writes_nothing() -> None:
    calendar = FakeCalendarResource()
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=FakeTasksResource())
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Add the team outing")]},
        context=context,
        config=CONFIG,
    )
    result = await graph.ainvoke(
        Command(resume={"decision": "decline"}), context=context, config=CONFIG
    )

    assert calendar.created_events == []
    assert result["messages"][-1].content == CALENDAR_GATE_DECLINED_MESSAGE
    # The turn ended at the gate - the model was never asked for a final reply.
    assert len(model.invocations) == 1


async def test_a_garbled_resume_answer_is_treated_as_a_decline() -> None:
    calendar = FakeCalendarResource()
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=FakeTasksResource())
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Add the team outing")]},
        context=context,
        config=CONFIG,
    )
    result = await graph.ainvoke(Command(resume="yes"), context=context, config=CONFIG)

    assert calendar.created_events == []
    assert result["messages"][-1].content == CALENDAR_GATE_DECLINED_MESSAGE


async def test_the_agent_searches_before_creating() -> None:
    """A multi-round tool loop: list calendars, search, then create."""
    calendar = FakeCalendarResource(existing_events=[])
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=FakeTasksResource())
    calendars_info = json.dumps([{"id": "primary", "summary": "Primary", "timeZone": "UTC"}])
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("get_calendars_info", {}, "c1")]),
        AIMessage(
            content="",
            tool_calls=[
                _tool_call(
                    "search_events",
                    {
                        "calendars_info": calendars_info,
                        "min_datetime": "2026-11-14 00:00:00",
                        "max_datetime": "2026-11-14 23:59:59",
                    },
                    "c2",
                )
            ],
        ),
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS, "c3")]),
        AIMessage(content="No clash - added the team outing."),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Add the outing, checking for a clash first")]},
        context=context,
        config=CONFIG,
    )
    result = await graph.ainvoke(
        Command(resume={"decision": "event"}), context=context, config=CONFIG
    )

    assert len(calendar.created_events) == 1
    assert result["messages"][-1].content == "No clash - added the team outing."
    assert len(model.invocations) == 4


async def test_the_agent_can_reply_without_calling_a_tool() -> None:
    calendar = FakeCalendarResource()
    tasks = FakeTasksResource()
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=tasks)
    model = ScriptedToolCallingModel(
        AIMessage(content="Which day did you mean - the 14th or the 21st?"),
    )

    result = await build_calendar_graph().ainvoke(
        {"messages": [HumanMessage(content="Add the outing to my calendar")]},
        context=CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC"),
    )

    assert calendar.created_events == []
    assert tasks.created_tasks == []
    assert result["messages"][-1].content == "Which day did you mean - the 14th or the 21st?"


async def test_a_failed_tool_call_is_reported_not_raised() -> None:
    """A Google 4xx must not crash the turn - see graph_manager.call_tools."""
    calendar = FakeCalendarResource(fail_insert=RuntimeError("HttpError 403: insufficient scope"))
    tools = build_calendar_tools(calendar_resource=calendar, tasks_resource=FakeTasksResource())
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
        AIMessage(content="I could not add that - Google refused the request."),
    )
    graph = build_calendar_graph(checkpointer=InMemorySaver())
    context = CalendarContext(model=cast(Any, model), tools=tools, default_timezone="UTC")

    await graph.ainvoke(
        {"messages": [HumanMessage(content="Add the outing to my calendar")]},
        context=context,
        config=CONFIG,
    )
    result = await graph.ainvoke(
        Command(resume={"decision": "event"}), context=context, config=CONFIG
    )

    assert calendar.created_events == []
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "insufficient scope" in str(tool_messages[0].content)
    assert result["messages"][-1].content == "I could not add that - Google refused the request."


# -- build_calendar_tools ---------------------------------------------------


def test_build_calendar_tools_needs_either_a_token_or_explicit_resources() -> None:
    with pytest.raises(ValueError, match="access_token"):
        build_calendar_tools()


# -- the user's own calendar timezone ---------------------------------------


async def test_fetch_calendar_timezone_reads_the_primary_calendars_zone() -> None:
    zone = await fetch_calendar_timezone(FakeCalendarResource(timezone="Asia/Kolkata"))
    assert zone == "Asia/Kolkata"


async def test_fetch_calendar_timezone_rejects_an_unknown_zone() -> None:
    assert await fetch_calendar_timezone(FakeCalendarResource(timezone="Mars/Olympus")) is None


def test_the_prompt_states_the_current_time_in_the_users_zone() -> None:
    prompt = str(_system_prompt("Asia/Kolkata").content)
    assert "(Asia/Kolkata)" in prompt
    assert "UTC" not in prompt


def test_an_unknown_zone_in_the_prompt_falls_back_to_utc() -> None:
    assert "(UTC)" in str(_system_prompt("Mars/Olympus").content)


# -- the outer bridge node: run_calendar_agent -----------------------------


def _outer_context(
    *,
    google_oauth: Any,
    calendar_agent_model: Any,
    calendar_write_enabled: bool = True,
) -> Context:
    return Context(
        actor=actor(),
        workspace_id=WORKSPACE_ID,
        search=cast(Any, RecordingSearch()),
        answers=CitedAnswerGenerator(FakeChatModel()),
        supervisor=cast(Any, OfflineSupervisor()),
        settings=settings(calendar_write_enabled=calendar_write_enabled),
        calendar_intent=cast(Any, OfflineCalendarRouter(is_calendar_request=True)),
        google_oauth=google_oauth,
        calendar_agent_model=calendar_agent_model,
    )


def _use_fake_google(
    monkeypatch: pytest.MonkeyPatch, calendar: FakeCalendarResource
) -> FakeCalendarResource:
    """Swap the real Google clients the bridge node builds for fakes, so no
    test sends its fake access token to Google."""
    monkeypatch.setattr(
        calendar_agent_package,
        "build_google_resources",
        lambda access_token: (calendar, FakeTasksResource()),
    )
    return calendar


def _main_inputs(question: str) -> dict[str, Any]:
    return {
        "question": question,
        "history": (),
        "document_summaries": (brief(),),
        "summaries_complete": True,
    }


async def _run_main_graph(question: str, context: Context) -> dict[str, Any]:
    return await build_graph(checkpointer=None).ainvoke(_main_inputs(question), context=context)


async def test_a_connected_account_gets_a_written_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reaches ``calendar_gate``, so the outer graph must share a real
    checkpointer with the calendar subgraph - see ``get_calendar_graph``.
    """
    monkeypatch.setattr(main_checkpointer, "_checkpointer", InMemorySaver())
    calendar = _use_fake_google(monkeypatch, FakeCalendarResource(timezone="Asia/Kolkata"))
    oauth = FakeGoogleOAuth(connected=True)
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
        AIMessage(content="Added the team outing to your calendar."),
    )
    context = _outer_context(google_oauth=oauth, calendar_agent_model=model)
    inputs = _main_inputs("Add the team outing to my calendar")

    paused = await get_graph().ainvoke(inputs, context=context, config=CONFIG)
    assert paused["__interrupt__"][0].value["type"] == "calendar_confirmation"

    state = await get_graph().ainvoke(
        Command(resume={"decision": "event"}), context=context, config=CONFIG
    )

    outcome = state["outcome"]
    assert outcome.decision is QueryDecision.ANSWER_DIRECTLY
    assert outcome.reason == "calendar_agent_handled"
    assert outcome.message == "Added the team outing to your calendar."
    assert outcome.retrieval_performed is False
    # Minted once before the pause and again on resume - `run_calendar_agent`
    # reruns whole, same as every node above an interrupt in this codebase.
    assert oauth.token_calls == [ACTOR_ID, ACTOR_ID]
    # The user's calendar zone, not the server-wide `calendar_default_timezone`.
    assert [event["start"]["timeZone"] for event in calendar.created_events] == ["Asia/Kolkata"]


async def test_an_unreadable_calendar_timezone_falls_back_to_the_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main_checkpointer, "_checkpointer", InMemorySaver())
    calendar = _use_fake_google(
        monkeypatch, FakeCalendarResource(fail_list=RuntimeError("403 insufficient scope"))
    )
    model = ScriptedToolCallingModel(
        AIMessage(content="", tool_calls=[_tool_call("create_calendar_event", EVENT_ARGS)]),
        AIMessage(content="Added the team outing to your calendar."),
    )
    context = _outer_context(
        google_oauth=FakeGoogleOAuth(connected=True), calendar_agent_model=model
    )

    await get_graph().ainvoke(
        _main_inputs("Add the team outing to my calendar"), context=context, config=CONFIG
    )
    state = await get_graph().ainvoke(
        Command(resume={"decision": "event"}), context=context, config=CONFIG
    )

    assert state["outcome"].reason == "calendar_agent_handled"
    assert [event["start"]["timeZone"] for event in calendar.created_events] == [
        context.settings.calendar_default_timezone
    ]


async def test_an_unconnected_account_is_told_to_connect() -> None:
    oauth = FakeGoogleOAuth(connected=False)
    model = ScriptedToolCallingModel()

    state = await _run_main_graph(
        "Add the team outing to my calendar",
        _outer_context(google_oauth=oauth, calendar_agent_model=model),
    )

    outcome = state["outcome"]
    assert outcome.reason == "google_not_connected"
    assert "connect" in outcome.message.lower()
    assert model.invocations == []
    assert oauth.token_calls == []  # never minted a token for an unconnected account


async def test_a_needs_reconnect_account_is_told_to_connect() -> None:
    oauth = FakeGoogleOAuth(connected=True, needs_reconnect=True)

    state = await _run_main_graph(
        "Add the team outing to my calendar",
        _outer_context(google_oauth=oauth, calendar_agent_model=ScriptedToolCallingModel()),
    )

    assert state["outcome"].reason == "google_not_connected"


async def test_an_unconfigured_deployment_answers_directly() -> None:
    """Neither dependency wired - the same "behave as if the feature does not
    exist" contract every optional Sub-slice 8A seam keeps."""
    state = await _run_main_graph(
        "Add the team outing to my calendar",
        _outer_context(google_oauth=None, calendar_agent_model=None),
    )

    outcome = state["outcome"]
    assert outcome.reason == "calendar_agent_unconfigured"
    assert outcome.decision is QueryDecision.ANSWER_DIRECTLY


async def test_a_token_refresh_failure_fails_open_with_a_message() -> None:
    """``access_token()`` fails as an ``AppError`` (see ``GoogleOAuthService``,
    which raises ``ConflictError``/``ServiceUnavailableError``, never a bare
    exception) - this is what ``run_calendar_agent`` is written to catch."""
    oauth = FakeGoogleOAuth(
        connected=True, token_error=ServiceUnavailableError("google could not be reached")
    )

    state = await _run_main_graph(
        "Add the team outing to my calendar",
        _outer_context(google_oauth=oauth, calendar_agent_model=ScriptedToolCallingModel()),
    )

    assert state["outcome"].reason == "google_token_unavailable"


async def test_the_subgraph_failing_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model itself erroring must not crash the whole query turn."""
    _use_fake_google(monkeypatch, FakeCalendarResource())
    oauth = FakeGoogleOAuth(connected=True)

    class ExplodingModel:
        def bind_tools(self, tools: Any) -> "ExplodingModel":
            return self

        async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
            raise RuntimeError("the provider is unavailable")

    state = await _run_main_graph(
        "Add the team outing to my calendar",
        _outer_context(google_oauth=oauth, calendar_agent_model=ExplodingModel()),
    )

    outcome = state["outcome"]
    assert outcome.reason == "calendar_agent_failed"
    assert outcome.decision is QueryDecision.ANSWER_DIRECTLY


async def test_calendar_write_disabled_still_answers_from_documents() -> None:
    """`calendar_write_enabled=False` (the default) keeps today's behaviour -
    see test_calendar_intent.py's identical assertion for Item 2."""
    oauth = FakeGoogleOAuth(connected=True)
    model = ScriptedToolCallingModel()

    state = await _run_main_graph(
        "Add the team outing to my calendar",
        _outer_context(
            google_oauth=oauth, calendar_agent_model=model, calendar_write_enabled=False
        ),
    )

    outcome = state["outcome"]
    assert outcome.retrieval_performed is True
    assert outcome.decision is QueryDecision.RETRIEVE
    assert oauth.status_calls == []
    assert model.invocations == []
