"""Calendar/Tasks tools built fresh for one user's credentials.

Bound at request time from an access token minted by ``GoogleOAuthService``,
never baked in at import time or graph-compile time - the model chooses *what*
to create, never *whose* calendar (see ``agent_manager.Context``).

Only create-and-search are bound (plus the read-only calendar-list helper
``CalendarSearchEvents`` needs). ``CalendarToolkit`` also ships update/move/
delete; a model that can delete a user's calendar entries is a far larger
blast radius than "add something from a document answer" needs.

``CalendarToolkit``'s tools have no Tasks coverage - Tasks is a separate API
and scope - so ``create_google_task`` is hand-written over ``tasks/v1``.
Neither needs an explicit ``asyncio.to_thread`` wrapper: ``BaseTool``'s
default ``_arun`` already runs a sync ``_run`` in a thread executor, and the
hand-written tool is ``async def`` directly - either way the blocking
``googleapiclient`` call never reaches the event loop (see AGENTS.md §3,
"fully async").
"""

import asyncio
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import Resource, build
from langchain_core.tools import BaseTool, StructuredTool
from langchain_google_community.calendar.create_event import CalendarCreateEvent
from langchain_google_community.calendar.get_calendars_info import GetCalendarsInfo
from langchain_google_community.calendar.search_events import CalendarSearchEvents
from langchain_google_community.calendar.utils import build_calendar_service
from pydantic import BaseModel, Field


class CreateGoogleTaskInput(BaseModel):
    title: str = Field(description="The task's title.")
    notes: str | None = Field(default=None, description="Optional free-text details.")
    due: str | None = Field(
        default=None,
        description=(
            "Optional due date/time as an RFC 3339 timestamp, e.g. "
            "2026-10-05T00:00:00Z. Google Tasks stores only the date part of this."
        ),
    )


def _make_create_google_task(tasks_resource: Resource) -> BaseTool:
    async def _create(title: str, notes: str | None = None, due: str | None = None) -> str:
        body: dict[str, Any] = {"title": title}
        if notes:
            body["notes"] = notes
        if due:
            body["due"] = due
        task = await asyncio.to_thread(
            lambda: tasks_resource.tasks().insert(tasklist="@default", body=body).execute()
        )
        return f"Task created: {task.get('title')} (id {task.get('id')})"

    return StructuredTool.from_function(
        coroutine=_create,
        name="create_google_task",
        description=(
            "Create a Google Tasks item - a to-do or reminder with no fixed "
            "duration - on the user's default task list. Use this instead of "
            "create_calendar_event when the request has no start/end time."
        ),
        args_schema=CreateGoogleTaskInput,
    )


def build_google_resources(access_token: str) -> tuple[Resource, Resource]:
    """Calendar v3 and Tasks v1 clients for one access token.

    Both use googleapiclient's bundled discovery documents, so building them
    makes no network call - only ``.execute()`` does.
    """
    credentials = Credentials(token=access_token)
    calendar_resource = build_calendar_service(credentials=credentials)
    tasks_resource = build("tasks", "v1", credentials=credentials, cache_discovery=False)
    return calendar_resource, tasks_resource


async def fetch_calendar_timezone(calendar_resource: Resource) -> str | None:
    """The IANA timezone of the user's primary calendar, or ``None``.

    Read from ``events.list``'s top-level ``timeZone`` rather than
    ``calendarList``/``settings``: those need ``calendar.readonly`` or
    ``calendar.settings.readonly``, and DocVault only holds
    ``calendar.events`` (see ``google_oauth_client.REQUIRED_SCOPES``).
    ``maxResults=1`` plus a ``fields`` mask keeps the call from returning any
    of the user's actual events. A name ``zoneinfo`` cannot resolve counts as
    no answer, so a caller can fall back safely.
    """
    response = await asyncio.to_thread(
        lambda: (
            calendar_resource.events()
            .list(calendarId="primary", maxResults=1, fields="timeZone")
            .execute()
        )
    )
    name = response.get("timeZone")
    if not isinstance(name, str) or not name:
        return None
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return None
    return name


def build_calendar_tools(
    access_token: str | None = None,
    *,
    calendar_resource: Resource | None = None,
    tasks_resource: Resource | None = None,
) -> list[BaseTool]:
    """Real Google tools for this one user, this one turn.

    Production callers pass ``access_token``; tests pass pre-built fake
    ``calendar_resource``/``tasks_resource`` objects directly, so the toolkit
    wiring is exercised without a real Google account or network access.

    Credentials never survive past this call - no caching, no module-level
    state, matching ``GoogleOAuthService.access_token()``'s own "mint fresh,
    never persist" contract.
    """
    if calendar_resource is None or tasks_resource is None:
        if access_token is None:
            raise ValueError("build_calendar_tools needs an access_token or explicit resources")
        built_calendar, built_tasks = build_google_resources(access_token)
        calendar_resource = calendar_resource or built_calendar
        tasks_resource = tasks_resource or built_tasks
    return [
        CalendarCreateEvent(api_resource=calendar_resource),
        CalendarSearchEvents(api_resource=calendar_resource),
        GetCalendarsInfo(api_resource=calendar_resource),
        _make_create_google_task(tasks_resource),
    ]
