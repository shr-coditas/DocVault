import json
import uuid
from collections.abc import AsyncIterator

import structlog

from app.controller.conversation_controller.dto.conversation_dto import (
    ConversationCreate,
    ConversationDocumentOut,
    ConversationMessageCreate,
    ConversationMessageInterruptOut,
    ConversationMessageOut,
    ConversationMessagePageOut,
    ConversationMessageResume,
    ConversationMessageSourceOut,
    ConversationMessageSubmissionOut,
    ConversationOut,
    ConversationPageOut,
    UnavailableConversationDocumentOut,
)
from app.models.conversation import MessageStatus
from app.models.user import User
from app.services.ai_types import QueryStatus
from app.services.conversation_service import (
    REDACTED_ANSWER_MESSAGE,
    ConversationRecord,
    ConversationService,
    MessageRecord,
    MessageSubmission,
)

logger = structlog.stdlib.get_logger("docvault.conversation")


def _conversation_out(record: ConversationRecord) -> ConversationOut:
    conversation = record.conversation
    return ConversationOut(
        id=conversation.id,
        workspace_id=conversation.workspace_id,
        title=conversation.title,
        scope_mode=conversation.scope_mode,
        documents=[
            ConversationDocumentOut(
                document_id=document.document_id,
                position=document.position,
                title=document.title_snapshot,
                file_name=document.file_name_snapshot,
            )
            for document in record.documents
        ],
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
    )


def _message_out(record: MessageRecord) -> ConversationMessageOut:
    message = record.message
    unavailable_documents = [
        UnavailableConversationDocumentOut(
            document_id=document.document_id,
            title=document.title_snapshot,
            file_name=document.file_name_snapshot,
        )
        for document in record.unavailable_documents
    ]
    if record.redacted:
        return ConversationMessageOut(
            id=message.id,
            sequence=message.sequence,
            role=message.role,
            status=message.status,
            kind="redacted",
            content=REDACTED_ANSWER_MESSAGE,
            redacted=True,
            sources=[],
            unavailable_documents=unavailable_documents,
            input_tokens=None,
            output_tokens=None,
            created_at=message.created_at,
            updated_at=message.updated_at,
        )
    interrupt = None
    if message.interrupt_payload is not None:
        interrupt = ConversationMessageInterruptOut(**message.interrupt_payload)
    return ConversationMessageOut(
        id=message.id,
        sequence=message.sequence,
        role=message.role,
        status=message.status,
        kind=message.kind,
        content=message.content,
        redacted=False,
        interrupt=interrupt,
        sources=[
            ConversationMessageSourceOut(
                id=source.id,
                document_id=source.document_id,
                document_title=source.document_title_snapshot,
                chunk_id=source.chunk_id,
                section_path=source.section_path,
                chunk_type=source.chunk_type,
                retrieval_rank=source.retrieval_rank,
                supplied_to_model=source.supplied_to_model,
                citation_marker=source.citation_marker,
                content=record.source_content.get(source.chunk_id),
            )
            for source in record.sources
        ],
        unavailable_documents=unavailable_documents,
        input_tokens=message.input_tokens,
        output_tokens=message.output_tokens,
        created_at=message.created_at,
        updated_at=message.updated_at,
    )


def _submission_out(submission: MessageSubmission) -> ConversationMessageSubmissionOut:
    return ConversationMessageSubmissionOut(
        messages=[_message_out(message) for message in submission.messages],
    )


def _is_paused(submission: ConversationMessageSubmissionOut) -> bool:
    return any(message.status == MessageStatus.AWAITING_INPUT for message in submission.messages)


async def create_conversation(
    workspace_id: uuid.UUID,
    data: ConversationCreate,
    user: User,
    service: ConversationService,
) -> ConversationOut:
    return _conversation_out(await service.create(user, workspace_id, data))


async def list_conversations(
    workspace_id: uuid.UUID,
    user: User,
    service: ConversationService,
    *,
    limit: int,
    cursor: str | None,
) -> ConversationPageOut:
    page = await service.list_owned(user, workspace_id, limit=limit, cursor=cursor)
    return ConversationPageOut(
        items=[_conversation_out(record) for record in page.items],
        next_cursor=page.next_cursor,
    )


async def get_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user: User,
    service: ConversationService,
) -> ConversationOut:
    return _conversation_out(await service.get_owned(user, workspace_id, conversation_id))


async def delete_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user: User,
    service: ConversationService,
) -> None:
    await service.delete_owned(user, workspace_id, conversation_id)


async def list_messages(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user: User,
    service: ConversationService,
    *,
    after_sequence: int,
    limit: int,
) -> ConversationMessagePageOut:
    page = await service.list_messages(
        user,
        workspace_id,
        conversation_id,
        after_sequence=after_sequence,
        limit=limit,
    )
    return ConversationMessagePageOut(
        items=[_message_out(message) for message in page.items],
        next_after_sequence=page.next_after_sequence,
    )


async def submit_message(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageCreate,
    user: User,
    service: ConversationService,
) -> ConversationMessageSubmissionOut:
    submission = await service.submit_message(user, workspace_id, conversation_id, data)
    return _submission_out(submission)


async def submit_message_stream(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageCreate,
    user: User,
    service: ConversationService,
) -> AsyncIterator[str]:
    """Server-Sent Events: a ``token`` event per delta, then one ``done`` event
    carrying the completed exchange, or one ``error`` event.

    The caller (the router) must confirm the conversation exists *before*
    opening the streaming response - by the time this generator raises, the
    200 and SSE headers are already on the wire, so a failure here can only
    be reported as an in-band ``error`` event, never a different status code.
    """
    try:
        async for item in service.submit_message_stream(user, workspace_id, conversation_id, data):
            if isinstance(item, str):
                yield f"event: token\ndata: {json.dumps(item)}\n\n"
            elif isinstance(item, QueryStatus):
                yield f"event: status\ndata: {json.dumps(item.text)}\n\n"
            else:
                submission = _submission_out(item)
                event = "interrupt" if _is_paused(submission) else "done"
                yield f"event: {event}\ndata: {submission.model_dump_json()}\n\n"
    except Exception as exc:
        logger.error(
            "conversation_stream_failed",
            conversation_id=str(conversation_id),
            actor_id=str(user.id),
            failure_type=type(exc).__name__,
        )
        yield (
            "event: error\n"
            f"data: {json.dumps('The answer could not be completed. Please try again.')}\n\n"
        )


async def resume_message(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageResume,
    user: User,
    service: ConversationService,
) -> ConversationMessageSubmissionOut:
    submission = await service.resume_message(user, workspace_id, conversation_id, data)
    return _submission_out(submission)


async def resume_message_stream(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageResume,
    user: User,
    service: ConversationService,
) -> AsyncIterator[str]:
    """Server-Sent Events for a resume call - same event shapes as ``submit_message_stream``.

    A ``yes`` answer streams tokens then ``done``; a ``no`` (or a second
    pause - see ``_update_pending_message``) streams no tokens and emits
    ``interrupt`` or ``done`` with no ``token`` events at all.
    """
    try:
        async for item in service.resume_message_stream(user, workspace_id, conversation_id, data):
            if isinstance(item, str):
                yield f"event: token\ndata: {json.dumps(item)}\n\n"
            elif isinstance(item, QueryStatus):
                yield f"event: status\ndata: {json.dumps(item.text)}\n\n"
            else:
                submission = _submission_out(item)
                event = "interrupt" if _is_paused(submission) else "done"
                yield f"event: {event}\ndata: {submission.model_dump_json()}\n\n"
    except Exception as exc:
        logger.error(
            "conversation_stream_failed",
            conversation_id=str(conversation_id),
            actor_id=str(user.id),
            failure_type=type(exc).__name__,
        )
        yield (
            "event: error\n"
            f"data: {json.dumps('The answer could not be completed. Please try again.')}\n\n"
        )
