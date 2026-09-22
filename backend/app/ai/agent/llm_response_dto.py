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
