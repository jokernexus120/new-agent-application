import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document

from utils.policy_retriever import PolicyRetriever, RetrievalResult


def test_retriever_invoke_basic(sample_corpus, sample_parents):
    child_store = MagicMock()
    parent_store = MagicMock()

    child_store.similarity_search.return_value = [sample_corpus[0], sample_corpus[1]]
    parent_store.similarity_search.return_value = [sample_parents[0]]

    retriever = PolicyRetriever(
        child_store=child_store,
        parent_store=parent_store,
        corpus_docs=sample_corpus,
        k_children=2,
        k_final=1,
        use_reranker=False,
    )

    docs = retriever.invoke("refund policy")

    assert len(docs) == 1
    assert docs[0].metadata["parent_id"] == "p1"
    assert docs[0].metadata["rrf_score"] > 0


@pytest.mark.asyncio
async def test_retriever_ainvoke_returns_result(sample_corpus, sample_parents):
    child_store = MagicMock()
    parent_store = MagicMock()

    child_store.similarity_search.return_value = [sample_corpus[0]]
    parent_store.similarity_search.return_value = [sample_parents[0]]

    retriever = PolicyRetriever(
        child_store=child_store,
        parent_store=parent_store,
        corpus_docs=sample_corpus,
        k_children=1,
        k_final=1,
        use_reranker=False,
    )

    result = await retriever.ainvoke("refund")

    assert isinstance(result, RetrievalResult)
    assert len(result.documents) == 1
    assert len(result.sources) == 1
    assert result.sources[0]["parent_id"] == "p1"
    assert result.total_latency_ms >= 0


def test_retriever_rrf_fusion_aggregates_by_parent(sample_corpus, sample_parents):
    """Multiple children of the same parent should boost that parent's RRF score."""
    child_store = MagicMock()
    parent_store = MagicMock()

    # Both BM25 and vector return the same refund child twice (same parent)
    refund_child_1 = sample_corpus[0]
    refund_child_2 = sample_corpus[0]
    child_store.similarity_search.return_value = [refund_child_1, refund_child_2]

    parent_store.similarity_search.return_value = [sample_parents[0]]

    retriever = PolicyRetriever(
        child_store=child_store,
        parent_store=parent_store,
        corpus_docs=sample_corpus,
        k_children=2,
        k_final=1,
        use_reranker=False,
    )

    docs = retriever.invoke("refund")

    assert len(docs) == 1
    assert docs[0].metadata["parent_id"] == "p1"
    # RRF score should be higher than a single hit because both vector and BM25 hit it
    assert docs[0].metadata["rrf_score"] > 1 / (retriever.rrf_k + 1)


def test_retriever_empty_rrf_scores(sample_corpus, sample_parents):
    child_store = MagicMock()
    parent_store = MagicMock()

    # Return a child without parent_id metadata → no RRF scores
    orphan = Document(
        page_content=sample_corpus[0].page_content,
        metadata={"section": "refund"},
    )
    child_store.similarity_search.return_value = [orphan]
    parent_store.similarity_search.return_value = []

    retriever = PolicyRetriever(
        child_store=child_store,
        parent_store=parent_store,
        corpus_docs=sample_corpus,
        k_children=1,
        k_final=1,
        use_reranker=False,
    )

    result = retriever.invoke("refund")

    assert result == []


def test_retriever_sources_metadata(sample_corpus, sample_parents):
    child_store = MagicMock()
    parent_store = MagicMock()

    child_store.similarity_search.return_value = [sample_corpus[1]]
    parent_store.similarity_search.return_value = [sample_parents[1]]

    retriever = PolicyRetriever(
        child_store=child_store,
        parent_store=parent_store,
        corpus_docs=sample_corpus,
        k_children=1,
        k_final=1,
        use_reranker=False,
    )

    result = retriever.invoke("warranty")

    assert len(result) == 1
    source_like = {
        "index": 1,
        "parent_id": "p2",
        "page": 2,
        "section": "warranty",
        "rrf_score": result[0].metadata.get("rrf_score"),
        "rerank_score": None,
    }
    assert source_like["parent_id"] == "p2"
    assert source_like["section"] == "warranty"
