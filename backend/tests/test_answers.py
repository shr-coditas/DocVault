"""CitedAnswerGenerator in isolation: budgeting, citation resolution, failure.

No database and no HTTP - these are the decisions the service makes on its own,
and they are the ones that are painful to pin down through a full request. The
end-to-end path is covered in ``test_query.py``.
"""

import uuid

import pytest

from app.config import Settings
from app.services.ai_types import SearchHit
from app.services.answer_service import CitedAnswerGenerator
from tests.fakes import FakeChatModel, UnavailableChatModel


def hit(marker: str) -> SearchHit:
    return SearchHit(
        document_id=uuid.uuid4(),
        document_title=f"{marker}.txt",
        file_name=f"{marker}.txt",
        chunk_id=uuid.uuid4(),
        chunk_index=0,
        content=f"content of {marker}",
        score=0.9,
        section_path="Policy > Details",
        chunk_type="paragraph",
    )


# -- budgeting -------------------------------------------------------------


def test_sources_are_taken_best_first_up_to_the_cap() -> None:
    service = CitedAnswerGenerator(FakeChatModel(), Settings(answer_max_sources=3))
    hits = [hit(str(i)) for i in range(10)]

    selected = service.select_sources(hits)

    # order preserved: retrieval already ranked these, and the model reads
    # earlier sources as more salient
    assert [source.document_title for source in selected] == ["0.txt", "1.txt", "2.txt"]


async def test_no_hits_means_no_model_call() -> None:
    model = FakeChatModel()
    service = CitedAnswerGenerator(model)

    attempt = await service.answer("anything?", [])

    assert attempt.answer is None
    assert attempt.selected_sources == ()
    assert attempt.failure == "no_sources"
    assert model.calls == 0


# -- citation resolution ---------------------------------------------------


def test_markers_resolve_to_the_sources_supplied() -> None:
    sources = [hit("a"), hit("b")]

    citations = CitedAnswerGenerator.resolve_citations("Alpha [1]. Beta [2].", sources)

    assert [citation.marker for citation in citations] == [1, 2]
    assert citations[0].document_title == "a.txt"
    assert citations[0].section_path == "Policy > Details"
    assert citations[0].chunk_type == "paragraph"
    assert citations[1].chunk_id == sources[1].chunk_id


def test_a_multi_number_marker_resolves_to_each_source() -> None:
    citations = CitedAnswerGenerator.resolve_citations("Both agree [1, 2].", [hit("a"), hit("b")])

    assert [citation.marker for citation in citations] == [1, 2]


@pytest.mark.parametrize("text", ["Out of range [3].", "Zero [0].", "Way off [99]."])
def test_unresolvable_markers_are_dropped(text: str) -> None:
    """A citation that resolves to nothing looks authoritative and cannot be checked."""
    assert CitedAnswerGenerator.resolve_citations(text, [hit("a"), hit("b")]) == ()


def test_a_source_cited_repeatedly_is_reported_once_in_first_use_order() -> None:
    citations = CitedAnswerGenerator.resolve_citations(
        "[2] then [1] then [2] again.", [hit("a"), hit("b")]
    )

    assert [citation.marker for citation in citations] == [2, 1]


def test_prose_without_markers_yields_no_citations() -> None:
    assert (
        CitedAnswerGenerator.resolve_citations("The documents do not cover this.", [hit("a")]) == ()
    )


# -- failure ---------------------------------------------------------------


async def test_a_provider_failure_returns_none_rather_than_raising() -> None:
    """A failed generation must not discard a successful retrieval."""
    model = UnavailableChatModel()
    service = CitedAnswerGenerator(model)

    attempt = await service.answer("what is the policy?", [hit("a")])

    assert attempt.answer is None
    assert len(attempt.selected_sources) == 1
    assert attempt.failure == "provider_unavailable"
    assert model.calls == 1


async def test_a_successful_answer_carries_the_model_and_its_token_counts() -> None:
    service = CitedAnswerGenerator(FakeChatModel(reply="Grounded [1]."))

    attempt = await service.answer("what is the policy?", [hit("a")])
    answer = attempt.answer

    assert answer is not None
    assert answer.text == "Grounded [1]."
    assert answer.model == "fake-chat"
    assert (answer.input_tokens, answer.output_tokens) == (11, 7)
    assert [citation.marker for citation in answer.citations] == [1]
    assert [source.document_title for source in attempt.selected_sources] == ["a.txt"]


# -- streaming ---------------------------------------------------------------


async def test_draft_stream_yields_deltas_then_the_completed_draft() -> None:
    service = CitedAnswerGenerator(FakeChatModel(reply="Grounded [1] answer."))

    events = [event async for event in service.draft_stream("what is the policy?", [hit("a")])]

    *deltas, final = events
    assert all(isinstance(delta, str) for delta in deltas)
    assert len(deltas) > 1  # arrived as more than one chunk, not one big write
    assert "".join(deltas) == "Grounded [1] answer."
    assert final.draft is not None
    assert final.draft.text == "Grounded [1] answer."
    assert (final.draft.input_tokens, final.draft.output_tokens) == (11, 7)
    assert [source.document_title for source in final.selected_sources] == ["a.txt"]


async def test_draft_stream_with_no_sources_yields_only_the_failure() -> None:
    service = CitedAnswerGenerator(FakeChatModel())

    events = [event async for event in service.draft_stream("anything?", [])]

    assert len(events) == 1
    assert events[0].draft is None
    assert events[0].failure == "no_sources"


async def test_draft_stream_provider_failure_yields_no_partial_text() -> None:
    service = CitedAnswerGenerator(UnavailableChatModel())

    events = [event async for event in service.draft_stream("what is the policy?", [hit("a")])]

    assert len(events) == 1
    assert events[0].draft is None
    assert events[0].failure == "provider_unavailable"
    assert len(events[0].selected_sources) == 1
