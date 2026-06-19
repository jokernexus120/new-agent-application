"""
Minimal retrieval evaluation harness.

Run with:
    python -m test.test_retrieval_eval

This measures recall@k and MRR on a tiny golden set. In production this would
load a real PolicyRetriever and a larger golden set from disk.
"""
from dataclasses import dataclass
from typing import List


@dataclass
class EvalCase:
    query: str
    relevant_parent_ids: List[str]


# Tiny example golden set. Replace with real policy QA pairs for production use.
GOLDEN_SET = [
    EvalCase("how do I get a refund?", ["p1"]),
    EvalCase("shipping cost", ["p3"]),
    EvalCase("warranty duration", ["p2"]),
]


def evaluate_retriever(retriever, cases: List[EvalCase], k: int = 3) -> dict:
    """
    Evaluate a retriever on a golden set.

    Args:
        retriever: Object with .invoke(query) returning List[Document]
        cases: List of EvalCase
        k: Cut-off rank for recall@k

    Returns:
        Dict with recall_at_k and mrr
    """
    hits = 0
    reciprocal_ranks = []

    for case in cases:
        docs = retriever.invoke(case.query)
        returned_ids = [d.metadata.get("parent_id") for d in docs[:k]]

        # Recall@k: at least one relevant doc in top-k
        if any(rid in case.relevant_parent_ids for rid in returned_ids):
            hits += 1

        # MRR: reciprocal of the rank of the first relevant doc
        found = False
        for rank, rid in enumerate(returned_ids, start=1):
            if rid in case.relevant_parent_ids:
                reciprocal_ranks.append(1.0 / rank)
                found = True
                break
        if not found:
            reciprocal_ranks.append(0.0)

    recall = hits / len(cases) if cases else 0.0
    mrr = sum(reciprocal_ranks) / len(cases) if cases else 0.0

    return {
        "cases": len(cases),
        "k": k,
        "recall_at_k": round(recall, 3),
        "mrr": round(mrr, 3),
    }


if __name__ == "__main__":
    # Example: evaluate against a mocked retriever
    from unittest.mock import MagicMock
    from langchain_core.documents import Document
    from utils.policy_retriever import PolicyRetriever

    child_store = MagicMock()
    parent_store = MagicMock()

    corpus = [
        Document(page_content="refund within 7 days", metadata={"parent_id": "p1"}),
        Document(page_content="1 year warranty", metadata={"parent_id": "p2"}),
        Document(page_content="free shipping over 99", metadata={"parent_id": "p3"}),
    ]

    parents = [
        Document(page_content="Refund policy details", metadata={"parent_id": "p1"}),
        Document(page_content="Warranty policy details", metadata={"parent_id": "p2"}),
        Document(page_content="Shipping policy details", metadata={"parent_id": "p3"}),
    ]

    def mock_similarity_search(query, **kwargs):
        query_lower = (query or "").lower()
        if "refund" in query_lower:
            return [corpus[0]]
        if "warranty" in query_lower or "duration" in query_lower:
            return [corpus[1]]
        if "shipping" in query_lower or "ship" in query_lower:
            return [corpus[2]]
        return []

    def mock_parent_search(query, **kwargs):
        pid = kwargs.get("filter", {}).get("parent_id")
        for p in parents:
            if p.metadata.get("parent_id") == pid:
                return [p]
        return []

    child_store.similarity_search = mock_similarity_search
    parent_store.similarity_search = mock_parent_search

    retriever = PolicyRetriever(
        child_store=child_store,
        parent_store=parent_store,
        corpus_docs=corpus,
        k_children=3,
        k_final=1,
        use_reranker=False,
    )

    metrics = evaluate_retriever(retriever, GOLDEN_SET, k=3)
    print(metrics)
