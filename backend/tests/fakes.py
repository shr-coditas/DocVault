"""Deterministic test doubles for the document-intelligence seams.

Every double here is offline and reproducible. That is the point: the
authorization tests must be able to assert exactly which chunks reached the
model, and a real embedding provider would make those assertions approximate.
"""

import json
import math
import uuid
import zlib
from collections.abc import AsyncIterator, Sequence
from typing import Any, ClassVar

from googleapiclient.discovery import Resource as GoogleApiResource
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from pydantic import SecretStr

from app.ai.agent.llm_response_dto import CalendarIntent, ScopeDecision, ScopeVerdict
from app.services.ai_types import (
    ContextReason,
    ContextResolution,
    ConversationTurn,
)
from app.services.contextual_query_service import ResolverUnavailableError
from app.services.google_oauth_service import ConnectionStatus
from app.services.llm_service import Completion, CompletionChunk, LLMUnavailableError

DIMENSIONS = 384


class FakeReranker:
    model_name = "identity"

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        return [float(len(passages) - index) for index in range(len(passages))]


def _tokens(text: str) -> list[str]:
    return [token.strip(".,;:!?()[]\"'").lower() for token in text.split()]


class FakeEmbedder:
    """Token-hash embedder: same dimensionality as bge-small, no model.

    Each token lands in one of 384 buckets by CRC32 - ``hash()`` would not do,
    because Python randomises it per process and the vectors have to be stable
    across runs. Two texts sharing a rare word therefore land close together,
    which is what lets a test say "this document is retrievable by this query"
    and mean it.
    """

    model_name = "fake-token-hash"
    dimensions = DIMENSIONS

    def __init__(self) -> None:
        # every batch this embedder was asked to embed, for assertions
        self.embedded_batches: list[list[str]] = []
        # every query embedded. This is how the intent gate is proved: embedding
        # is a strict precondition of the vector query, so an empty list after a
        # request means nothing reached the index - a stronger claim than
        # "no hits came back".
        self.embedded_queries: list[str] = []

    def vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for token in _tokens(text):
            if token:
                vector[zlib.crc32(token.encode()) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            # an empty or punctuation-only chunk still needs a unit vector, or
            # cosine distance against it is undefined
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded_batches.append(list(texts))
        return [self.vector(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        # no bge prefix here on purpose: it would add tokens that pollute the
        # buckets and weaken the similarity the tests rely on
        self.embedded_queries.append(text)
        return self.vector(text)

    def count_tokens(self, text: str) -> int:
        return max(1, len(_tokens(text)))


class ExplodingEmbedder:
    """Fails on demand, to exercise the indexing failure path."""

    model_name = "exploding"
    dimensions = DIMENSIONS

    def __init__(self, message: str = "embedding provider unavailable") -> None:
        self.message = message

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError(self.message)

    async def embed_query(self, text: str) -> list[float]:
        raise RuntimeError(self.message)

    def count_tokens(self, text: str) -> int:
        return max(1, len(_tokens(text)))


class FakeChatModel:
    """Scripted generation that records exactly what it was asked.

    ``prompts`` is the load-bearing part. Asserting on the response only proves
    what a user *saw*; asserting on what this received proves what actually left
    the building - which is the claim the access-control tests need to make, and
    the one an inaccessible document must never satisfy.
    """

    model_name = "fake-chat"

    def __init__(
        self,
        reply: str = "A grounded answer [1].",
        replies: Sequence[str] | None = None,
    ) -> None:
        # ``replies`` scripts a sequence for the tests that let a draft be
        # rejected and rewritten; the last one repeats if it runs out.
        self.replies = list(replies) if replies else [reply]
        # (system, user) for every call, in order
        self.prompts: list[tuple[str, str]] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    @property
    def last_user_prompt(self) -> str:
        return self.prompts[-1][1]

    async def complete(self, system: str, user: str) -> Completion:
        self.prompts.append((system, user))
        return Completion(
            text=self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)],
            model=self.model_name,
            input_tokens=11,
            output_tokens=7,
        )

    async def stream(self, system: str, user: str) -> AsyncIterator[CompletionChunk]:
        """Splits the scripted reply on word boundaries so a test can assert
        it arrived as more than one chunk, not just that the full text matched."""
        self.prompts.append((system, user))
        reply = self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]
        words = reply.split(" ")
        for index, word in enumerate(words):
            text = word if index == len(words) - 1 else f"{word} "
            yield CompletionChunk(text=text)
        yield CompletionChunk(
            text="", done=True, model=self.model_name, input_tokens=11, output_tokens=7
        )


class UnavailableChatModel:
    """Every call fails, to exercise the degrade-to-sources path.

    Raises the same ``LLMUnavailableError`` the real seam collapses provider
    failures into, because the point of that single exception type is that the
    caller cannot tell a timeout from a rate limit - and neither can this.
    """

    model_name = "unavailable"

    def __init__(self, message: str = "the model provider is unavailable") -> None:
        self.message = message
        self.calls = 0

    async def complete(self, system: str, user: str) -> Completion:
        self.calls += 1
        raise LLMUnavailableError(self.message)

    async def stream(self, system: str, user: str) -> AsyncIterator[CompletionChunk]:
        self.calls += 1
        raise LLMUnavailableError(self.message)
        yield CompletionChunk(text="")  # pragma: no cover - unreachable; keeps this a generator


class FakeContextualResolver:
    """Scripted follow-up resolver with call history independent of generation."""

    def __init__(
        self,
        *,
        standalone_query: str | None = None,
        needs_clarification: bool = False,
        reason_code: ContextReason = ContextReason.REWRITTEN,
    ) -> None:
        self.standalone_query = standalone_query
        self.needs_clarification = needs_clarification
        self.reason_code = reason_code
        self.calls: list[tuple[str, tuple[ConversationTurn, ...]]] = []

    async def resolve(
        self,
        current_message: str,
        history: Sequence[ConversationTurn],
    ) -> ContextResolution:
        frozen_history = tuple(history)
        self.calls.append((current_message, frozen_history))
        return ContextResolution(
            standalone_query=self.standalone_query or current_message,
            used_history=bool(history),
            needs_clarification=self.needs_clarification,
            reason_code=self.reason_code,
        )


class UnavailableContextualResolver:
    def __init__(self) -> None:
        self.calls = 0

    async def resolve(
        self,
        current_message: str,
        history: Sequence[ConversationTurn],
    ) -> ContextResolution:
        self.calls += 1
        raise ResolverUnavailableError("resolver unavailable")


class RecordingSupervisor:
    """Base for scope-router doubles that records the access-safe payload."""

    def __init__(self) -> None:
        self.briefs: list[str] = []

    @property
    def documents(self) -> list[list[dict[str, str]]]:
        return [json.loads(brief)["documents"] for brief in self.briefs]

    @property
    def questions(self) -> list[str]:
        return [json.loads(brief)["question"] for brief in self.briefs]

    async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> ScopeDecision:
        brief = str(messages[-1].content)
        self.briefs.append(brief)
        return self.decide(json.loads(brief))

    def decide(self, brief: dict[str, Any]) -> ScopeDecision:
        raise NotImplementedError


class FakeSupervisor(RecordingSupervisor):
    """Scripted scope decisions, loud if a test scripts too few."""

    def __init__(self, *decisions: ScopeDecision) -> None:
        super().__init__()
        self.decisions = list(decisions)

    def decide(self, brief: dict[str, Any]) -> ScopeDecision:
        if not self.decisions:
            raise AssertionError("the supervisor was asked one more time than scripted")
        return self.decisions.pop(0)


class UnavailableSupervisor(RecordingSupervisor):
    def decide(self, brief: dict[str, Any]) -> ScopeDecision:
        raise RuntimeError("the supervisor provider is unavailable")


class OfflineSupervisor(RecordingSupervisor):
    """Deterministic scope routing for integration tests."""

    _REASONS: ClassVar[dict[ScopeVerdict, str]] = {
        ScopeVerdict.IN_SCOPE: "potentially_relevant",
        ScopeVerdict.BORDERLINE: "probably_unrelated",
        ScopeVerdict.OUT_OF_SCOPE: "clearly_unrelated",
    }

    def __init__(self, *, verdict: ScopeVerdict = ScopeVerdict.IN_SCOPE) -> None:
        super().__init__()
        self.verdict = verdict

    def decide(self, brief: dict[str, Any]) -> ScopeDecision:
        return ScopeDecision(verdict=self.verdict, reason=self._REASONS[self.verdict])


class RecordingCalendarRouter:
    """Base for calendar-intent doubles; records the access-safe payload.

    Separate from ``RecordingSupervisor`` rather than generic over the schema:
    the two see different payload shapes (documents vs previous turns), and the
    assertions that matter are about exactly what reached each one.
    """

    def __init__(self) -> None:
        self.payloads: list[str] = []

    @property
    def questions(self) -> list[str]:
        return [json.loads(payload)["question"] for payload in self.payloads]

    @property
    def previous_turns(self) -> list[list[dict[str, str]]]:
        return [json.loads(payload)["previous_turns"] for payload in self.payloads]

    async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> CalendarIntent:
        payload = str(messages[-1].content)
        self.payloads.append(payload)
        return self.decide(json.loads(payload))

    def decide(self, payload: dict[str, Any]) -> CalendarIntent:
        raise NotImplementedError


class OfflineCalendarRouter(RecordingCalendarRouter):
    """Always answers the same way. The default is "not a calendar request",
    which is what every pre-8A test expects the graph to keep doing."""

    def __init__(self, *, is_calendar_request: bool = False) -> None:
        super().__init__()
        self.is_calendar_request = is_calendar_request

    def decide(self, payload: dict[str, Any]) -> CalendarIntent:
        return CalendarIntent(
            is_calendar_request=self.is_calendar_request,
            reason="calendar_write_requested" if self.is_calendar_request else "document_question",
        )


class UnavailableCalendarRouter(RecordingCalendarRouter):
    def decide(self, payload: dict[str, Any]) -> CalendarIntent:
        raise RuntimeError("the calendar intent provider is unavailable")


class MalformedCalendarRouter(RecordingCalendarRouter):
    """Returns the wrong type, the way a provider with broken structured
    output does - the node must treat it as an outage, not crash the turn."""

    async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> Any:
        self.payloads.append(str(messages[-1].content))
        return {"is_calendar_request": True}


# -- Sub-slice 8A Item 3: calendar/tasks tool-calling subgraph --------------


class ScriptedToolCallingModel:
    """A ``BaseChatModel`` double for the calendar agent's tool-calling loop.

    ``bind_tools`` records the tool list and returns ``self`` - the same
    Runnable, matching what a real bound model does - so a test can assert
    which tools the node actually offered the model without needing a real
    provider's tool-calling protocol.
    """

    def __init__(self, *responses: AIMessage) -> None:
        self.responses = list(responses)
        self.bound_tools: list[BaseTool] | None = None
        self.invocations: list[list[Any]] = []

    def bind_tools(self, tools: Sequence[BaseTool]) -> "ScriptedToolCallingModel":
        self.bound_tools = list(tools)
        return self

    async def ainvoke(self, messages: Sequence[Any], **kwargs: Any) -> AIMessage:
        self.invocations.append(list(messages))
        if not self.responses:
            raise AssertionError("the calendar agent model was asked one more time than scripted")
        return self.responses.pop(0)


class _FakeExecutable:
    """Mimics a googleapiclient request object: only ``.execute()`` matters."""

    def __init__(self, result: Any) -> None:
        self._result = result

    def execute(self) -> Any:
        return self._result


class FakeCalendarResource(GoogleApiResource):
    """Fakes the Calendar v3 ``Resource`` surface the bound tools call.

    Records what was created rather than validating it - the toolkit's own
    argument handling is real code under test here, this only stands in for
    the network call at the bottom. Subclasses the real ``Resource`` (without
    calling its ``__init__``, which wants a live ``http``/discovery document)
    purely so it passes the toolkit tools' own pydantic ``isinstance`` check -
    ``CalendarBaseTool`` declares ``api_resource: Resource`` with
    ``arbitrary_types_allowed``, which validates by type, not by duck typing.
    """

    def __init__(
        self,
        *,
        existing_events: list[dict[str, Any]] | None = None,
        calendars: list[dict[str, Any]] | None = None,
        fail_insert: Exception | None = None,
        timezone: str = "UTC",
        fail_list: Exception | None = None,
    ) -> None:
        self.created_events: list[dict[str, Any]] = []
        self.timezone = timezone
        self._fail_list = fail_list
        self._existing_events = existing_events or []
        self._calendars = calendars or [{"id": "primary", "summary": "Primary", "timeZone": "UTC"}]
        self._fail_insert = fail_insert

    def events(self) -> "_FakeEventsResource":
        return _FakeEventsResource(self)

    def calendarList(self) -> "_FakeCalendarListResource":  # noqa: N802 - matches googleapiclient's own naming
        return _FakeCalendarListResource(self)


class _FakeEventsResource:
    def __init__(self, parent: FakeCalendarResource) -> None:
        self._parent = parent

    # calendarId matches googleapiclient's own keyword name.
    def insert(self, calendarId: str, body: dict[str, Any], **kwargs: Any) -> _FakeExecutable:  # noqa: N803
        if self._parent._fail_insert is not None:
            raise self._parent._fail_insert
        event = {
            **body,
            "id": f"evt{len(self._parent.created_events) + 1}",
            "htmlLink": "https://calendar.google.com/event?eid=fake",
        }
        self._parent.created_events.append(event)
        return _FakeExecutable(event)

    def list(self, **kwargs: Any) -> _FakeExecutable:
        if self._parent._fail_list is not None:
            raise self._parent._fail_list
        # events.list's top-level `timeZone` is the calendar's own zone.
        return _FakeExecutable(
            {"items": self._parent._existing_events, "timeZone": self._parent.timezone}
        )


class _FakeCalendarListResource:
    def __init__(self, parent: FakeCalendarResource) -> None:
        self._parent = parent

    def list(self) -> _FakeExecutable:
        return _FakeExecutable({"items": self._parent._calendars})


class FakeTasksResource:
    """Fakes the Tasks v1 ``Resource`` surface the hand-written tool calls."""

    def __init__(self, *, fail_insert: Exception | None = None) -> None:
        self.created_tasks: list[dict[str, Any]] = []
        self._fail_insert = fail_insert

    def tasks(self) -> "FakeTasksResource":
        return self

    def insert(self, tasklist: str, body: dict[str, Any]) -> _FakeExecutable:
        if self._fail_insert is not None:
            raise self._fail_insert
        task = {**body, "id": f"task{len(self.created_tasks) + 1}"}
        self.created_tasks.append(task)
        return _FakeExecutable(task)


class FakeGoogleOAuth:
    """A ``GoogleOAuthService`` double: connection status plus token minting."""

    def __init__(
        self,
        *,
        connected: bool = True,
        needs_reconnect: bool = False,
        token: str = "fake-access-token",
        token_error: Exception | None = None,
    ) -> None:
        self.connected = connected
        self.needs_reconnect = needs_reconnect
        self.token = token
        self.token_error = token_error
        self.status_calls: list[uuid.UUID] = []
        self.token_calls: list[uuid.UUID] = []

    async def status(self, user_id: uuid.UUID) -> ConnectionStatus:
        self.status_calls.append(user_id)
        if not self.connected:
            return ConnectionStatus(connected=False)
        return ConnectionStatus(
            connected=True,
            status="needs_reconnect" if self.needs_reconnect else "active",
        )

    async def access_token(self, user_id: uuid.UUID) -> SecretStr:
        self.token_calls.append(user_id)
        if self.token_error is not None:
            raise self.token_error
        return SecretStr(self.token)
