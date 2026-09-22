"""Turn retrieved chunks into a cited answer.

This is the last step of the pipeline and the first one that sends workspace
document text to a third party. Everything before it - the permission predicate
inside the vector query, the intent gate, the guardrail chain - exists partly so
that what reaches this point is already the smallest, most legitimate set of
passages the asking user is allowed to see.

Three jobs, in order:

1. **Select.** Take sources best-first up to the configured source cap.
2. **Generate.** One call, through the ``ChatModel`` seam.
3. **Resolve citations.** Parse the bracketed markers the model wrote and map
   them back to the sources actually supplied, dropping any that do not resolve.

Steps 2 and 3 are separately callable (``draft`` and ``finalize_draft``) so the
graph can validate the raw text between them; ``answer`` runs all three in order
and is what the non-graph path still calls.

What it deliberately does *not* do is retry, re-rank, or re-query. The grade-and-
rewrite loop and the single regeneration both live in the graph, where they are
bounded by configuration and can be measured; an unmeasured retry here would
just multiply cost.
"""

import re
from collections.abc import AsyncIterator, Sequence

import structlog

from app.ai import prompts
from app.config import Settings, get_settings
from app.services.ai_types import (
    AnswerAttempt,
    AnswerDraft,
    Citation,
    DraftAttempt,
    GeneratedAnswer,
    GenerationFailure,
    SearchHit,
)
from app.services.llm_service import ChatModel, LLMUnavailableError

logger = structlog.stdlib.get_logger("docvault.answer")

# [1], [2, 3], [4,5] - one or more numbers in a single bracket. Matches what the
# system prompt asks for; anything else the model writes is simply not a citation
# as far as this parser is concerned, which is the safe direction to fail.
_CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class CitedAnswerGenerator:
    def __init__(
        self,
        model: ChatModel,
        settings: Settings | None = None,
    ) -> None:
        self.model = model
        self.settings = settings or get_settings()

    async def draft(
        self,
        question: str,
        hits: Sequence[SearchHit],
        *,
        guidance: str | None = None,
    ) -> DraftAttempt:
        """Generate over the selected sources, leaving the markers as written.

        Split out of ``answer`` for 6E. Citation resolution silently discards a
        marker that resolves to nothing, so validation has to see the text
        *before* that happens - an invented ``[7]`` is the signal, and resolving
        first would erase it. Failure stays a value for the same reason it does
        in ``answer``: a provider outage must not discard successful retrieval.
        """
        sources = tuple(self.select_sources(hits, question))
        if not sources:
            # Nothing grounded to say. Calling the model here would invite it to
            # answer from its own knowledge - the one thing the prompt forbids -
            # and bill us for the privilege.
            return DraftAttempt(None, failure=GenerationFailure.NO_SOURCES)

        system = prompts.SYSTEM_PROMPT
        user = prompts.build_user_prompt(question, sources, guidance)

        try:
            completion = await self.model.complete(system, user)
        except LLMUnavailableError as exc:
            # Logged as a fact about the provider, not as an application error:
            # the request still succeeds, with sources and no answer.
            logger.warning(
                "generation_unavailable",
                failure_type=type(exc).__name__,
                sources=len(sources),
            )
            return DraftAttempt(
                None,
                selected_sources=sources,
                failure=GenerationFailure.PROVIDER_UNAVAILABLE,
            )

        return DraftAttempt(
            AnswerDraft(
                text=completion.text.strip(),
                model=completion.model,
                input_tokens=completion.input_tokens,
                output_tokens=completion.output_tokens,
            ),
            selected_sources=sources,
        )

    async def draft_stream(
        self,
        question: str,
        hits: Sequence[SearchHit],
        *,
        guidance: str | None = None,
    ) -> AsyncIterator[str | DraftAttempt]:
        """Same contract as ``draft``, delivered as it is written.

        Yields token deltas (``str``) as the model streams them, then exactly
        one ``DraftAttempt`` as the last item - the same value ``draft`` would
        have returned outright. Callers that don't care about the deltas can
        drop every ``str`` item and keep only the final ``DraftAttempt``, which
        keeps this a strict superset of ``draft`` rather than a second contract.
        """
        sources = tuple(self.select_sources(hits, question))
        if not sources:
            yield DraftAttempt(None, failure=GenerationFailure.NO_SOURCES)
            return

        system = prompts.SYSTEM_PROMPT
        user = prompts.build_user_prompt(question, sources, guidance)

        parts: list[str] = []
        model_name = self.model.model_name
        input_tokens: int | None = None
        output_tokens: int | None = None
        try:
            async for chunk in self.model.stream(system, user):
                if chunk.text:
                    parts.append(chunk.text)
                    yield chunk.text
                if chunk.done:
                    model_name = chunk.model or model_name
                    input_tokens = chunk.input_tokens
                    output_tokens = chunk.output_tokens
        except LLMUnavailableError as exc:
            logger.warning(
                "generation_unavailable",
                failure_type=type(exc).__name__,
                sources=len(sources),
            )
            yield DraftAttempt(
                None,
                selected_sources=sources,
                failure=GenerationFailure.PROVIDER_UNAVAILABLE,
            )
            return

        yield DraftAttempt(
            AnswerDraft(
                text="".join(parts).strip(),
                model=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            selected_sources=sources,
        )

    def finalize_draft(self, draft: AnswerDraft, sources: Sequence[SearchHit]) -> GeneratedAnswer:
        """Resolve the markers a validated draft wrote into citable sources."""
        citations = self.resolve_citations(draft.text, sources)
        logger.info(
            "answer_generated",
            model=draft.model,
            sources=len(sources),
            citations=len(citations),
            input_tokens=draft.input_tokens,
            output_tokens=draft.output_tokens,
        )
        return GeneratedAnswer(
            text=draft.text,
            model=draft.model,
            citations=citations,
            input_tokens=draft.input_tokens,
            output_tokens=draft.output_tokens,
        )

    async def answer(self, question: str, hits: Sequence[SearchHit]) -> AnswerAttempt:
        """Generate a cited answer and report exactly which sources were supplied.

        Draft then resolve, with no validation in between - which is precisely
        the pre-6E behavior, and what the flag-off path still runs.
        """
        attempt = await self.draft(question, hits)
        if attempt.draft is None:
            return AnswerAttempt(
                None,
                selected_sources=attempt.selected_sources,
                failure=attempt.failure,
            )
        return AnswerAttempt(
            self.finalize_draft(attempt.draft, attempt.selected_sources),
            selected_sources=attempt.selected_sources,
        )

    def select_sources(self, hits: Sequence[SearchHit], question: str = "") -> list[SearchHit]:
        """Take hits best-first until the budget or the source cap runs out.

        Order is preserved rather than re-sorted: retrieval already ranked these
        by relevance, and the model reads earlier sources as more salient.

        A single chunk larger than the whole budget is still included when it is
        the first one - a truncated-but-grounded answer beats refusing to answer
        because one document chunks badly.
        """
        del question
        return list(hits[: self.settings.answer_max_sources])

    @staticmethod
    def resolve_citations(text: str, sources: Sequence[SearchHit]) -> tuple[Citation, ...]:
        """Map the markers the model wrote back to the sources it was given.

        Two rules, both about not over-claiming:

        - a marker outside ``1..len(sources)`` is **dropped**. The model
          occasionally invents one, and a citation that resolves to nothing is
          worse than no citation - it looks authoritative and cannot be checked.
        - each source is reported once even if cited repeatedly, in the order the
          model first used it, so the list reads like a bibliography rather than
          a log.
        """
        seen: set[int] = set()
        citations: list[Citation] = []
        for match in _CITATION_RE.finditer(text):
            for part in match.group(1).split(","):
                marker = int(part.strip())
                if marker in seen or not 1 <= marker <= len(sources):
                    continue
                seen.add(marker)
                hit = sources[marker - 1]
                citations.append(
                    Citation(
                        marker=marker,
                        document_id=hit.document_id,
                        document_title=hit.document_title,
                        chunk_id=hit.chunk_id,
                        section_path=hit.section_path,
                        chunk_type=hit.chunk_type,
                    )
                )
        return tuple(citations)
