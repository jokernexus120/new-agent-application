import pytest
from langchain_core.documents import Document


@pytest.fixture
def sample_corpus():
    """Small child corpus for BM25 and RRF tests."""
    return [
        Document(
            page_content="refund policy: full refund within 7 days for unopened items",
            metadata={"parent_id": "p1", "section": "refund", "page": 1},
        ),
        Document(
            page_content="warranty policy: 1 year manufacturer warranty",
            metadata={"parent_id": "p2", "section": "warranty", "page": 2},
        ),
        Document(
            page_content="shipping policy: free shipping over 99 yuan",
            metadata={"parent_id": "p3", "section": "shipping", "page": 3},
        ),
    ]


@pytest.fixture
def sample_parents():
    """Parent documents corresponding to sample_corpus."""
    return [
        Document(
            page_content="Full refund policy details...",
            metadata={"parent_id": "p1", "section": "refund", "page": 1},
        ),
        Document(
            page_content="Warranty policy details...",
            metadata={"parent_id": "p2", "section": "warranty", "page": 2},
        ),
        Document(
            page_content="Shipping policy details...",
            metadata={"parent_id": "p3", "section": "shipping", "page": 3},
        ),
    ]
