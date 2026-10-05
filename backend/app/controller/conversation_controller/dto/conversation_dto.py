import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.conversation import ConversationScope, MessageKind, MessageRole, MessageStatus


class ConversationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_mode: ConversationScope
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=10)

    @model_validator(mode="after")
    def validate_scope(self) -> "ConversationCreate":
        document_ids = self.document_ids or []
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("document_ids must be unique")
        if self.scope_mode is ConversationScope.WORKSPACE and document_ids:
            raise ValueError("workspace scope must not include document_ids")
        if self.scope_mode is ConversationScope.SELECTED and not document_ids:
            raise ValueError("selected scope requires at least one document_id")
        return self


class ConversationDocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: uuid.UUID
    position: int
    title: str
    file_name: str


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    scope_mode: ConversationScope
    documents: list[ConversationDocumentOut]
    created_at: datetime
    updated_at: datetime


class ConversationPageOut(BaseModel):
    items: list[ConversationOut]
    next_cursor: str | None


class ConversationMessageCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=4000)


class CalendarResumeAnswer(BaseModel):
    """Answer to a pending ``calendar_confirmation`` gate. Sub-slice 8A Item 4.

    ``title``/``start``/``end``/``notes`` are edits - any left ``None`` keep
    the proposed value the interrupt carried. ``decision`` picks the kind;
    ``decline`` writes nothing, matching a garbled or missing answer.
    """

    model_config = ConfigDict(extra="forbid")

    decision: Literal["event", "task", "decline"]
    title: str | None = Field(default=None, max_length=200)
    start: str | None = Field(default=None, max_length=40)
    end: str | None = Field(default=None, max_length=40)
    notes: str | None = Field(default=None, max_length=2000)


class ConversationMessageResume(BaseModel):
    """Answer to a pending HITL gate.

    Exactly one of ``answer`` (``scope_gate``, Slice 6H - a plain
    yes/no-shaped string) or ``calendar`` (``calendar_gate``, Sub-slice 8A
    Item 4 - a structured Event/Task answer) must be supplied; which gate is
    actually pending is server state the caller reads off the paused
    message's ``interrupt.type``, not something this DTO decides.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str | None = Field(default=None, min_length=1, max_length=20)
    calendar: CalendarResumeAnswer | None = None

    @model_validator(mode="after")
    def validate_one_shape(self) -> "ConversationMessageResume":
        if (self.answer is None) == (self.calendar is None):
            raise ValueError("exactly one of answer or calendar must be supplied")
        return self


class ConversationMessageInterruptOut(BaseModel):
    type: str
    question: str
    reason: str
    payload: dict[str, Any] | None = None


class ConversationMessageSourceOut(BaseModel):
    id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    chunk_id: uuid.UUID
    section_path: str | None
    chunk_type: str
    retrieval_rank: int
    supplied_to_model: bool
    citation_marker: int | None
    content: str | None


class UnavailableConversationDocumentOut(BaseModel):
    document_id: uuid.UUID
    title: str
    file_name: str


class ConversationMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    sequence: int
    role: MessageRole
    status: MessageStatus
    kind: MessageKind | Literal["redacted"] | None
    content: str | None
    redacted: bool = False
    sources: list[ConversationMessageSourceOut] = Field(default_factory=list)
    unavailable_documents: list[UnavailableConversationDocumentOut] = Field(default_factory=list)
    interrupt: ConversationMessageInterruptOut | None = None
    input_tokens: int | None
    output_tokens: int | None
    created_at: datetime
    updated_at: datetime


class ConversationMessagePageOut(BaseModel):
    items: list[ConversationMessageOut]
    next_after_sequence: int | None


class ConversationMessageSubmissionOut(BaseModel):
    messages: list[ConversationMessageOut]
