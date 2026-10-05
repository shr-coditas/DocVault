from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ScopeVerdict(StrEnum):
    """How confidently the supervisor placed a question against the documents."""

    IN_SCOPE = "in_scope"
    # Probably unrelated, but not confidently enough to refuse outright - the
    # HITL scope-confirmation gate asks the user before searching. See
    # docs/decisions.md, 2026-09-22.
    BORDERLINE = "borderline"
    OUT_OF_SCOPE = "out_of_scope"


class ScopeDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: ScopeVerdict
    reason: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$",
    )


class CalendarIntent(BaseModel):
    """Whether this turn is asking to put something in the user's Google account.

    A model call rather than a regex, deliberately (Sub-slice 8A): the request
    that matters most - *"add that to my calendar"* - carries no date, no event
    name, and no fixed phrasing, and only means anything against the answer that
    came just before it. Patterns that catch it also catch "what does the
    document say about the calendar year", which would route a document question
    into a tool loop.

    Same ``reason`` contract as :class:`ScopeDecision`: a short snake_case label
    for logs, not prose to show the user.
    """

    model_config = ConfigDict(extra="forbid")

    is_calendar_request: bool
    reason: str = Field(
        min_length=1,
        max_length=80,
        pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$",
    )
