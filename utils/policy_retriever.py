from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from collections import defaultdict
import chromadb


class PolicyRetriever:
    """
    Hybrid retriever: vector (child) + BM25 (child) → RRF → parent expansion.
    Assumes index was built offline by build_index.py.
    """

    def __init__(
        self,
        child_store: Chroma,
        parent_store: Chroma,
        corpus_docs: List[Document],   # all child docs, for BM25
        k_children: int = 20,
        k_final: int = 3,
        rrf_k: int = 60,
    ):
        self.child_store  = child_store
        self.parent_store = parent_store
        self.k_children   = k_children
        self.k_final      = k_final
        self.rrf_k        = rrf_k

        # BM25 built on child docs — keep Document objects so we have metadata
        self.corpus_docs = corpus_docs
        tokenized = [doc.page_content.lower().split() for doc in corpus_docs]
        self.bm25 = BM25Okapi(tokenized)

    def invoke(
        self,
        query: str,
        filter: Optional[Dict] = None,
    ) -> List[Document]:

        # ── Step 1: vector search on children ────────────────────────
        search_kwargs = {"k": self.k_children}
        if filter:
            search_kwargs["filter"] = filter
        vector_children = self.child_store.similarity_search(query, **search_kwargs)

        # ── Step 2: BM25 search on children ──────────────────────────
        scores_bm25 = self.bm25.get_scores(query.lower().split())

        # If section filter is active, zero out non-matching docs
        if filter and "section" in filter:
            section = filter["section"]
            for i, doc in enumerate(self.corpus_docs):
                if doc.metadata.get("section") != section:
                    scores_bm25[i] = 0.0

        import numpy as np
        top_bm25_indices = np.argsort(scores_bm25)[-self.k_children:][::-1]
        bm25_children = [self.corpus_docs[i] for i in top_bm25_indices]

        # ── Step 3: RRF fusion on parent_id ──────────────────────────
        rrf_scores: Dict[str, float] = defaultdict(float)

        for rank, doc in enumerate(vector_children):
            pid = doc.metadata.get("parent_id")
            if pid:
                rrf_scores[pid] += 1 / (self.rrf_k + rank + 1)

        for rank, doc in enumerate(bm25_children):
            pid = doc.metadata.get("parent_id")
            if pid:
                rrf_scores[pid] += 1 / (self.rrf_k + rank + 1)

        if not rrf_scores:
            return []

        # ── Step 4: expand top parent_ids → full parent docs ─────────
        top_parent_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        top_parent_ids = top_parent_ids[:self.k_final]

        parent_docs = []
        for pid in top_parent_ids:
            results = self.parent_store.similarity_search(
                query="",
                k=1,
                filter={"parent_id": pid},
            )
            if results:
                # Attach RRF score for observability
                results[0].metadata["rrf_score"] = round(rrf_scores[pid], 6)
                parent_docs.append(results[0])

        return parent_docs