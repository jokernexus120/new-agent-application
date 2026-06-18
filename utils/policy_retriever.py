from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi
from collections import defaultdict
import chromadb
import numpy as np

from FlagEmbedding import FlagReranker


class PolicyRetriever:
    """
    Hybrid retriever: vector (child) + BM25 (child) → RRF → parent expansion → Rerank.
    Assumes index was built offline by build_index.py.
    """

    def __init__(
            self,
            child_store: Chroma,
            parent_store: Chroma,
            corpus_docs: List[Document],  # all child docs, for BM25
            k_children: int = 20,
            k_final: int = 3,
            rrf_k: int = 60,
            rerank_model_path: str = "/Users/clarknexus/Desktop/E/Mine/Model/bge-reranker-v2-m3",
            use_reranker: bool = True,
    ):
        self.child_store = child_store
        self.parent_store = parent_store
        self.k_children = k_children
        self.k_final = k_final
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker

        # BM25 built on child docs — keep Document objects so we have metadata
        self.corpus_docs = corpus_docs
        tokenized = [doc.page_content.lower().split() for doc in corpus_docs]
        self.bm25 = BM25Okapi(tokenized)

        # Initialize reranker
        if self.use_reranker:
            try:
                self.reranker = FlagReranker(
                    rerank_model_path,
                    use_fp16=True,  # 使用FP16加速推理
                )
                print(f"✅ Reranker loaded from {rerank_model_path}")
            except Exception as e:
                print(f"⚠️ Failed to load reranker: {e}")
                print("⚠️ Falling back to no reranking")
                self.use_reranker = False
                self.reranker = None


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
        # Expand more candidates than final k for reranking
        expand_k = self.k_final * 2 if self.use_reranker else self.k_final
        top_parent_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        top_parent_ids = top_parent_ids[:expand_k]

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

        # ── Step 5: Rerank the expanded results ──────────────────────
        if self.use_reranker and parent_docs:
            parent_docs = self._rerank_documents(
                query=query,
                documents=parent_docs,
                top_k=self.k_final,
            )
        else:
            # If no reranker, just take top k
            parent_docs = parent_docs[:self.k_final]

        return parent_docs
    

    def _rerank_documents(
            self,
            query: str,
            documents: List[Document],
            top_k: Optional[int] = None,
    ) -> List[Document]:
        """
        Rerank documents using BGE-reranker-v2-m3.

        Args:
            query: The query string
            documents: List of documents to rerank
            top_k: Number of top documents to return (if None, returns all)
        """
        if not documents or not self.use_reranker:
            return documents[:top_k] if top_k else documents

        # Prepare pairs for reranking
        pairs = [[query, doc.page_content] for doc in documents]

        try:
            # Compute relevance scores
            scores = self.reranker.compute_score(pairs, normalize=True)

            # Handle both single score and list of scores
            if isinstance(scores, float):
                scores = [scores]

            # Create list of (score, document) pairs
            scored_docs = list(zip(scores, documents))

            # Sort by score descending
            scored_docs.sort(key=lambda x: x[0], reverse=True)

            # Select top_k if specified
            if top_k:
                scored_docs = scored_docs[:top_k]

            # Extract documents and add rerank scores to metadata
            reranked = []
            for score, doc in scored_docs:
                doc.metadata["rerank_score"] = round(score, 6)
                reranked.append(doc)

            return reranked

        except Exception as e:
            print(f"⚠️ Reranking failed: {e}")
            return documents[:top_k] if top_k else documents
