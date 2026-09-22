import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import StreamingResponse

from app.controller.conversation_controller import conversation_controller
from app.controller.conversation_controller.dto.conversation_dto import (
    ConversationCreate,
    ConversationMessageCreate,
    ConversationMessagePageOut,
    ConversationMessageResume,
    ConversationMessageSubmissionOut,
    ConversationOut,
    ConversationPageOut,
)
from app.dependencies import (
    DbSession,
    QueryServiceDep,
    require_permission,
)
from app.exceptions import ConflictError
from app.models.user import User
from app.services.conversation_service import ConversationService
from app.utils.rbac_catalog import Perm

router = APIRouter(
    prefix="/workspaces/{workspace_id}/conversations",
    tags=["conversations"],
)


def get_conversation_service(db: DbSession) -> ConversationService:
    return ConversationService(db)


def get_conversation_submission_service(
    db: DbSession,
    query: QueryServiceDep,
) -> ConversationService:
    return ConversationService(db, query=query)


ServiceDep = Annotated[ConversationService, Depends(get_conversation_service)]
SubmissionServiceDep = Annotated[
    ConversationService,
    Depends(get_conversation_submission_service),
]
CanReadDocuments = Annotated[User, Depends(require_permission(Perm.DOCUMENT_READ))]


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_conversation(
    workspace_id: uuid.UUID,
    data: ConversationCreate,
    user: CanReadDocuments,
    service: ServiceDep,
) -> ConversationOut:
    """Create a creator-private conversation with an immutable search scope."""
    return await conversation_controller.create_conversation(workspace_id, data, user, service)


@router.get("")
async def list_conversations(
    workspace_id: uuid.UUID,
    user: CanReadDocuments,
    service: ServiceDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> ConversationPageOut:
    return await conversation_controller.list_conversations(
        workspace_id,
        user,
        service,
        limit=limit,
        cursor=cursor,
    )


@router.get("/{conversation_id}")
async def get_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user: CanReadDocuments,
    service: ServiceDep,
) -> ConversationOut:
    return await conversation_controller.get_conversation(
        workspace_id, conversation_id, user, service
    )


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user: CanReadDocuments,
    service: ServiceDep,
) -> None:
    await conversation_controller.delete_conversation(workspace_id, conversation_id, user, service)


@router.get("/{conversation_id}/messages")
async def list_messages(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user: CanReadDocuments,
    service: ServiceDep,
    after_sequence: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> ConversationMessagePageOut:
    return await conversation_controller.list_messages(
        workspace_id,
        conversation_id,
        user,
        service,
        after_sequence=after_sequence,
        limit=limit,
    )


@router.post(
    "/{conversation_id}/messages",
    response_model=ConversationMessageSubmissionOut,
    status_code=status.HTTP_201_CREATED,
)
async def submit_message(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageCreate,
    user: CanReadDocuments,
    service: SubmissionServiceDep,
) -> ConversationMessageSubmissionOut:
    """Generate synchronously, then persist and return the completed exchange."""
    return await conversation_controller.submit_message(
        workspace_id,
        conversation_id,
        data,
        user,
        service,
    )


@router.post("/{conversation_id}/messages/stream")
async def submit_message_stream(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageCreate,
    user: CanReadDocuments,
    service: SubmissionServiceDep,
) -> StreamingResponse:
    """Stream the answer as Server-Sent Events, then persist the same exchange
    ``/messages`` returns synchronously.

    Ownership is checked here, before the response starts, so a missing or
    foreign conversation is still a normal 404 - once the SSE body starts
    streaming the status code is already committed, and any failure past that
    point can only be reported as an in-band ``error`` event.
    """
    await service.get_owned(user, workspace_id, conversation_id)
    return StreamingResponse(
        conversation_controller.submit_message_stream(
            workspace_id,
            conversation_id,
            data,
            user,
            service,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/{conversation_id}/messages/resume",
    response_model=ConversationMessageSubmissionOut,
)
async def resume_message(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageResume,
    user: CanReadDocuments,
    service: SubmissionServiceDep,
) -> ConversationMessageSubmissionOut:
    """Answer a pending HITL scope-confirmation gate and finish the turn."""
    return await conversation_controller.resume_message(
        workspace_id,
        conversation_id,
        data,
        user,
        service,
    )


@router.post("/{conversation_id}/messages/resume/stream")
async def resume_message_stream(
    workspace_id: uuid.UUID,
    conversation_id: uuid.UUID,
    data: ConversationMessageResume,
    user: CanReadDocuments,
    service: SubmissionServiceDep,
) -> StreamingResponse:
    """Stream a resume the same way ``/messages/stream`` streams a submission.

    Ownership and pending-confirmation existence are both checked here,
    before the response starts, for the same reason ``submit_message_stream``
    checks ownership first: past that point a failure can only be reported as
    an in-band ``error`` event, never a different status code.
    """
    if not await service.has_pending_confirmation(user, workspace_id, conversation_id):
        raise ConflictError("this conversation has no pending confirmation to resume")
    return StreamingResponse(
        conversation_controller.resume_message_stream(
            workspace_id,
            conversation_id,
            data,
            user,
            service,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
