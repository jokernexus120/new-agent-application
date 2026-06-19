import asyncio
import logging
import pickle
import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from FlagEmbedding import FlagReranker
from utils.logger import get_trace_id

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Structured output of a retrieval pass."""

    documents: List[Document]
    sources: List[Dict[str, Any]]
    total_latency_ms: float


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
        bm25: Optional[BM25Okapi] = None,
    ):
        self.child_store = child_store
        self.parent_store = parent_store
        self.k_children = k_children
        self.k_final = k_final
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker

        # BM25 built on child docs — keep Document objects so we have metadata
        self.corpus_docs = corpus_docs
        if bm25 is not None:
            self.bm25 = bm25
        else:
            tokenized = [doc.page_content.lower().split() for doc in corpus_docs]
            self.bm25 = BM25Okapi(tokenized)

        # Initialize reranker
        self.reranker = None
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

    @classmethod
    def from_persisted(
        cls,
        child_store: Chroma,
        parent_store: Chroma,
        bm25_path: str,
        **kwargs,
    ) -> "PolicyRetriever":
        """Load a retriever from a previously persisted BM25 index."""
        with open(bm25_path, "rb") as f:
            data = pickle.load(f)
        return cls(
            child_store=child_store,
            parent_store=parent_store,
            corpus_docs=data["corpus_docs"],
            bm25=data["bm25"],
            **kwargs,
        )

    def invoke(
        self,
        query: str,
        filter: Optional[Dict] = None,
    ) -> List[Document]:
        """Synchronous entry point (kept for backward compatibility)."""
        result = self._sync_invoke(query, filter)
        return result.documents

    async def ainvoke(
        self,
        query: str,
        filter: Optional[Dict] = None,
    ) -> RetrievalResult:
        """Async entry point that offloads CPU-bound work to a thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._sync_invoke, query, filter)

    def _sync_invoke(
        self,
        query: str,
        filter: Optional[Dict] = None,
    ) -> RetrievalResult:
        start_ts = time.perf_counter()
        trace_id = get_trace_id()

        # ── Step 1: vector search on children ────────────────────────
        t0 = time.perf_counter()
        search_kwargs = {"k": self.k_children}
        if filter:
            search_kwargs["filter"] = filter
        vector_children = self.child_store.similarity_search(query, **search_kwargs)
        vector_latency_ms = (time.perf_counter() - t0) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="vector_search",
            latency_ms=vector_latency_ms,
            results_count=len(vector_children),
            extra={
                "k": self.k_children,
                "top_parent_ids": [d.metadata.get("parent_id") for d in vector_children[:5]],
            },
        )

        # ── Step 2: BM25 search on children ──────────────────────────
        t0 = time.perf_counter()
        scores_bm25 = self.bm25.get_scores(query.lower().split())

        # If section filter is active, zero out non-matching docs
        if filter and "section" in filter:
            section = filter["section"]
            for i, doc in enumerate(self.corpus_docs):
                if doc.metadata.get("section") != section:
                    scores_bm25[i] = 0.0

        top_bm25_indices = np.argsort(scores_bm25)[-self.k_children:][::-1]
        bm25_children = [self.corpus_docs[i] for i in top_bm25_indices]
        bm25_latency_ms = (time.perf_counter() - t0) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="bm25_search",
            latency_ms=bm25_latency_ms,
            results_count=len(bm25_children),
            extra={
                "k": self.k_children,
                "top_parent_ids": [d.metadata.get("parent_id") for d in bm25_children[:5]],
            },
        )

        # ── Step 3: RRF fusion on parent_id ──────────────────────────
        t0 = time.perf_counter()
        rrf_scores: Dict[str, float] = {}

        for rank, doc in enumerate(vector_children):
            pid = doc.metadata.get("parent_id")
            if pid:
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1 / (self.rrf_k + rank + 1)

        for rank, doc in enumerate(bm25_children):
            pid = doc.metadata.get("parent_id")
            if pid:
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1 / (self.rrf_k + rank + 1)

        rrf_latency_ms = (time.perf_counter() - t0) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="rrf_fusion",
            latency_ms=rrf_latency_ms,
            results_count=len(rrf_scores),
            extra={
                "top_rrf_scores": sorted(rrf_scores.values(), reverse=True)[:5],
            },
        )

        if not rrf_scores:
            total_latency_ms = (time.perf_counter() - start_ts) * 1000
            self._log_stage(
                trace_id=trace_id,
                query=query,
                stage="final",
                latency_ms=total_latency_ms,
                results_count=0,
                extra={"reason": "no rrf scores"},
            )
            return RetrievalResult(documents=[], sources=[], total_latency_ms=total_latency_ms)

        # ── Step 4: expand top parent_ids → full parent docs ─────────
        t0 = time.perf_counter()
        expand_k = self.k_final * 2 if self.use_reranker else self.k_final
        top_parent_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:expand_k]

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

        expansion_latency_ms = (time.perf_counter() - t0) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="parent_expansion",
            latency_ms=expansion_latency_ms,
            results_count=len(parent_docs),
            extra={"expand_k": expand_k},
        )

        # ── Step 5: Rerank the expanded results ──────────────────────
        t0 = time.perf_counter()
        if self.use_reranker and parent_docs:
            parent_docs = self._rerank_documents(
                query=query,
                documents=parent_docs,
                top_k=self.k_final,
            )
        else:
            parent_docs = parent_docs[:self.k_final]
        rerank_latency_ms = (time.perf_counter() - t0) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="rerank",
            latency_ms=rerank_latency_ms,
            results_count=len(parent_docs),
            extra={
                "use_reranker": self.use_reranker,
                "top_rerank_scores": [d.metadata.get("rerank_score") for d in parent_docs[:5]],
            },
        )

        # Build structured sources
        sources = []
        for i, doc in enumerate(parent_docs, start=1):
            sources.append({
                "index": i,
                "parent_id": doc.metadata.get("parent_id"),
                "page": doc.metadata.get("page"),
                "section": doc.metadata.get("section"),
                "rrf_score": doc.metadata.get("rrf_score"),
                "rerank_score": doc.metadata.get("rerank_score"),
            })

        total_latency_ms = (time.perf_counter() - start_ts) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="final",
            latency_ms=total_latency_ms,
            results_count=len(parent_docs),
            extra={
                "parent_ids": [s["parent_id"] for s in sources],
                "sections": [s["section"] for s in sources],
            },
        )

        return RetrievalResult(
            documents=parent_docs,
            sources=sources,
            total_latency_ms=total_latency_ms,
        )

    def _rerank_documents(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """Rerank documents using BGE-reranker-v2-m3."""
        if not documents or not self.use_reranker:
            return documents[:top_k] if top_k else documents

        pairs = [[query, doc.page_content] for doc in documents]

        try:
            scores = self.reranker.compute_score(pairs, normalize=True)

            if isinstance(scores, float):
                scores = [scores]

            scored_docs = list(zip(scores, documents))
            scored_docs.sort(key=lambda x: x[0], reverse=True)

            if top_k:
                scored_docs = scored_docs[:top_k]

            reranked = []
            for score, doc in scored_docs:
                doc.metadata["rerank_score"] = round(score, 6)
                reranked.append(doc)

            return reranked

        except Exception as e:
            logger.warning(f"Reranking failed: {e}")
            return documents[:top_k] if top_k else documents

    def _log_stage(
        self,
        trace_id: str,
        query: str,
        stage: str,
        latency_ms: float,
        results_count: int,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit a structured retrieval log entry."""
        payload = {
            "trace_id": trace_id,
            "query": query,
            "stage": stage,
            "latency_ms": round(latency_ms, 2),
            "results_count": results_count,
        }
        if extra:
            payload.update(extra)
        logger.info("retrieval_stage", extra=payload)
