"""
Enhanced Policy Retriever - 符合文章思想的检索器
实现了：
1. 混合检索（Dense + Sparse）
2. Parent-Child结构
3. MySQL作为真相源
4. 三列文本分离使用
5. 健康检查和降级机制
6. 完整的引用溯源
"""
import asyncio
import logging
import pickle
import re
import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sqlalchemy import text

from FlagEmbedding import FlagReranker
from utils.logger import get_trace_id

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Structured output of a retrieval pass."""
    documents: List[Document]
    sources: List[Dict[str, Any]]
    total_latency_ms: float
    # ★★★ 新增：检索元信息，用于追踪 ★★★
    retrieval_metadata: Optional[Dict[str, Any]] = None


class PolicyNewRetriever:
    """
    ★★★ 增强版混合检索器 ★★★

    检索流程：
    1. 向量检索（Dense）- 使用embed_text
    2. BM25检索（Sparse）- 使用sparse_text
    3. RRF融合
    4. Parent扩展 - 从MySQL获取完整上下文（真相源）
    5. Rerank重排序
    6. 构建可引用的sources

    对应文章思想：
    - "混合检索：Dense + Sparse"
    - "MySQL是真相源，向量库只是索引"
    - "三列文本分离：content/embed_text/sparse_text"
    - "搜得准、可引用、可溯源"
    """

    def __init__(
            self,
            child_store: Chroma,
            parent_store: Chroma,
            corpus_docs: List[Document],  # all child docs, for BM25
            mysql_engine,  # ★★★ 新增：MySQL连接引擎 ★★★
            Session,  # ★★★ 新增：SQLAlchemy Session类 ★★★
            k_children: int = 20,
            k_final: int = 3,
            rrf_k: int = 60,
            rerank_model_path: str = "/Users/clarknexus/Desktop/E/Mine/Model/bge-reranker-v2-m3",
            use_reranker: bool = True,
            bm25: Optional[BM25Okapi] = None,
            # ★★★ 新增：是否启用健康检查 ★★★
            enable_health_check: bool = True,
    ):
        self.child_store = child_store
        self.parent_store = parent_store
        self.mysql_engine = mysql_engine  # ★★★ 保存MySQL引擎 ★★★
        self.Session = Session  # ★★★ 保存Session类 ★★★
        self.k_children = k_children
        self.k_final = k_final
        self.rrf_k = rrf_k
        self.use_reranker = use_reranker
        self.enable_health_check = enable_health_check

        # BM25 built on child docs — keep Document objects so we have metadata
        self.corpus_docs = corpus_docs
        if bm25 is not None:
            self.bm25 = bm25
        else:
            # ★★★ 注意：理想情况应使用sparse_text，但为了兼容现有索引，这里使用原文 ★★★
            # ★★★ 修改点：如果corpus_docs中有sparse_text，优先使用 ★★★
            tokenized = []
            for doc in corpus_docs:
                # 尝试使用sparse_text
                sparse_text = doc.metadata.get("sparse_text")
                if sparse_text:
                    tokenized.append(sparse_text.lower().split())
                else:
                    tokenized.append(doc.page_content.lower().split())
            self.bm25 = BM25Okapi(tokenized)

        # Initialize reranker
        self.reranker = None
        if self.use_reranker:
            try:
                self.reranker = FlagReranker(
                    rerank_model_path,
                    use_fp16=True,  # 使用FP16加速推理
                )
                logger.info(f"✅ Reranker loaded from {rerank_model_path}")
            except Exception as e:
                logger.warning(f"⚠️ Failed to load reranker: {e}")
                logger.warning("⚠️ Falling back to no reranking")
                self.use_reranker = False

        # ★★★ 新增：健康状态追踪 ★★★
        self.mysql_available = True
        self.chroma_available = True
        self.last_health_check = time.time()
        self.health_check_interval = 300  # 5分钟检查一次

    @classmethod
    def from_persisted(
            cls,
            child_store: Chroma,
            parent_store: Chroma,
            bm25_path: str,
            mysql_engine,  # MySQL引擎
            Session,  # Session类
            **kwargs,
    ) -> "PolicyNewRetriever":
        """从持久化的BM25索引加载（生产级别 - 只加载纯数据）"""

        with open(bm25_path, "rb") as f:
            data = pickle.load(f)

        # ★★★ 检查版本（可选） ★★★
        version = data.get("version", "0.0.0")
        if version < "1.0.0":
            logger.warning(f"BM25索引版本 {version} 较旧，建议重新构建")

        # ★★★ 从纯字典重建 Document 对象 ★★★
        corpus_docs = []
        for item in data["corpus"]:
            doc = Document(
                page_content=item["content"],  # 使用content作为展示文本
                metadata={
                    "chunk_type": item.get("chunk_type"),
                    "title_path": item.get("title_path"),
                    "parent_id": item.get("parent_id"),
                    "chunk_level": item.get("chunk_level"),
                    "page_num": item.get("page_num"),
                    "section": item.get("section"),
                    "quality_tag": item.get("quality_tag"),
                    "sparse_text": item.get("sparse_text"),  # 用于BM25检索
                    "embed_text": item.get("embed_text"),
                    "table_caption": item.get("table_caption"),
                    "row_index": item.get("row_index"),
                    "col_map": item.get("col_map"),
                    "token_count": item.get("token_count"),
                    "vector_id": item.get("vector_id"),
                }
            )
            corpus_docs.append(doc)

        logger.info(f"Loaded {len(corpus_docs)} documents from BM25 index (version {version})")

        return cls(
            child_store=child_store,
            parent_store=parent_store,
            corpus_docs=corpus_docs,  # 使用重建的文档列表
            bm25=data["bm25"],
            mysql_engine=mysql_engine,
            Session=Session,
            **kwargs,
        )

    # ★★★ 新增：健康检查方法 ★★★
    def _health_check(self) -> Tuple[bool, List[str]]:
        """
        检查所有组件是否健康
        对应文章："降级不是静默发生，而是可见、可追踪"
        """
        # 检查是否需要执行健康检查
        current_time = time.time()
        if current_time - self.last_health_check < self.health_check_interval:
            return (self.mysql_available and self.chroma_available, [])

        self.last_health_check = current_time
        issues = []

        # ★★★ 检查MySQL ★★★
        try:
            session = self.Session()
            session.execute(text("SELECT 1"))
            session.close()
            self.mysql_available = True
        except Exception as e:
            self.mysql_available = False
            issues.append(f"MySQL不可用: {e}")
            logger.error(f"MySQL健康检查失败: {e}")

        # ★★★ 检查Chroma ★★★
        try:
            self.child_store.similarity_search("test", k=1)
            self.chroma_available = True
        except Exception as e:
            self.chroma_available = False
            issues.append(f"Chroma不可用: {e}")
            logger.error(f"Chroma健康检查失败: {e}")

        # ★★★ 记录健康状态 ★★★
        if issues:
            logger.warning(f"健康检查发现问题: {', '.join(issues)}")
            return (False, issues)
        return (True, [])

    # ★★★ 新增：文本清理方法（用于Sparse检索） ★★★
    def _clean_for_sparse(self, text: str) -> str:
        """
        清理文本用于关键词检索
        与索引时的处理保持一致
        对应文章："sparseText：给FULLTEXT的纯文本（去Markdown噪声，保留中英数字）"
        """
        # 去除 Markdown 符号
        cleaned = re.sub(r'[#*\[\]()\-_>|]', ' ', text)
        # 去除多余空白
        cleaned = re.sub(r'\s+', ' ', cleaned)
        # 保留中文、英文、数字
        cleaned = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5\s]', '', cleaned)
        return cleaned.strip()

    # ★★★ 新增：从MySQL获取Parent文档 ★★★
    def _get_parents_from_mysql(
            self,
            parent_ids: List[str],
            rrf_scores: Dict[str, float]
    ) -> List[Document]:
        """
        ★★★ 从MySQL获取parent文档（真相源） ★★★
        对应文章："业务真相在MySQL，向量库只是索引"

        这里使用MySQL的content字段作为展示文本，
        实现了"三列文本分离"中的content用途
        """
        if not parent_ids:
            return []

        session = self.Session()
        try:
            # ★★★ 从MySQL查询完整的parent数据 ★★★
            # 使用content字段作为展示文本
            results = session.execute(
                text("""
                    SELECT 
                        id, 
                        content,           -- ★★★ 展示原文 ★★★
                        embed_text,        -- ★★★ 向量化用文本 ★★★
                        sparse_text,       -- ★★★ 关键词检索用文本 ★★★
                        title_path,
                        chunk_type,
                        page_num,
                        section,
                        quality_tag,
                        parent_id,
                        chunk_level,
                        table_caption,
                        col_map,
                        token_count
                    FROM doc_chunks 
                    WHERE parent_id IN :parent_ids 
                      AND chunk_level = 0
                      AND status = 1
                    ORDER BY 
                        -- ★★★ 按RRF分数排序 ★★★
                        FIELD(parent_id, :parent_ids_ordered)
                """),
                {
                    "parent_ids": tuple(parent_ids),
                    "parent_ids_ordered": parent_ids
                }
            ).fetchall()

            documents = []
            for row in results:
                # ★★★ 使用content作为展示文本 ★★★
                doc = Document(
                    page_content=row.content,  # 使用MySQL中的原文
                    metadata={
                        "chunk_id": row.id,
                        "parent_id": row.parent_id or row.id,  # parent_id可能是NULL
                        "title_path": row.title_path,
                        "page": row.page_num,
                        "section": row.section,
                        "chunk_type": row.chunk_type,
                        "quality_tag": row.quality_tag,
                        "rrf_score": rrf_scores.get(str(row.parent_id or row.id), 0),
                        "table_caption": row.table_caption,
                        "col_map": row.col_map,
                        "token_count": row.token_count,
                        # ★★★ 标记来源 ★★★
                        "source": "mysql",
                        # ★★★ 可引用标识 ★★★
                        "citation": self._build_citation(row.title_path, row.page_num),
                    }
                )
                documents.append(doc)

            logger.info(f"从MySQL获取了 {len(documents)} 个parent文档")
            return documents

        except Exception as e:
            logger.error(f"MySQL查询失败: {e}")
            # ★★★ 降级：如果MySQL查询失败，从Chroma获取 ★★★
            logger.warning("降级到从Chroma获取parent文档")
            return self._get_parents_from_chroma(parent_ids, rrf_scores)
        finally:
            session.close()

    # ★★★ 新增：降级方案 - 从Chroma获取Parent ★★★
    def _get_parents_from_chroma(
            self,
            parent_ids: List[str],
            rrf_scores: Dict[str, float]
    ) -> List[Document]:
        """
        降级方案：从Chroma获取parent（当MySQL不可用时）
        """
        parent_docs = []
        for pid in parent_ids:
            try:
                results = self.parent_store.similarity_search(
                    query="",
                    k=1,
                    filter={"parent_id": pid},
                )
                if results:
                    doc = results[0]
                    # 添加RRF分数
                    doc.metadata["rrf_score"] = rrf_scores.get(pid, 0)
                    doc.metadata["source"] = "chroma_fallback"
                    parent_docs.append(doc)
            except Exception as e:
                logger.error(f"从Chroma获取parent {pid} 失败: {e}")
                continue

        logger.warning(f"从Chroma获取了 {len(parent_docs)} 个parent文档（降级模式）")
        return parent_docs

    # ★★★ 新增：构建引用信息 ★★★
    def _build_citation(self, title_path: str, page_num: int) -> str:
        """
        构建可引用的标识
        对应文章："搜得准、可引用、可溯源"
        """
        if title_path:
            return f"{title_path} (Page {page_num})"
        return f"Page {page_num}"

    # ★★★ 新增：构建完整的Sources ★★★
    def _build_sources(
            self,
            documents: List[Document],
            query: str
    ) -> List[Dict[str, Any]]:
        """
        构建完整的引用信息
        对应文章："可引用、可溯源"
        """
        sources = []
        for i, doc in enumerate(documents, start=1):
            # 获取metadata中的信息
            title_path = doc.metadata.get("title_path", "")
            page = doc.metadata.get("page", 0)
            section = doc.metadata.get("section", "general")
            quality_tag = doc.metadata.get("quality_tag", "unknown")
            source = doc.metadata.get("source", "unknown")

            # 构建引用信息
            source_info = {
                "index": i,
                "parent_id": doc.metadata.get("parent_id"),
                "page": page,
                "section": section,
                "title_path": title_path,
                # ★★★ 内容预览 ★★★
                "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                # ★★★ 评分信息 ★★★
                "rrf_score": doc.metadata.get("rrf_score"),
                "rerank_score": doc.metadata.get("rerank_score"),
                "quality_tag": quality_tag,
                # ★★★ 可引用标识 ★★★
                "citation": self._build_citation(title_path, page),
                "source": source,
                "chunk_type": doc.metadata.get("chunk_type"),
                # ★★★ 表格信息 ★★★
                "table_caption": doc.metadata.get("table_caption"),
                "col_map": doc.metadata.get("col_map"),
            }
            sources.append(source_info)

        return sources

    # ★★★ 新增：降级检索方法 ★★★
    def _fallback_retrieve(self, query: str, filter: Optional[Dict] = None) -> RetrievalResult:
        """
        降级检索：当主流程失败时使用
        对应文章："降级不是静默发生"
        """
        logger.warning(f"使用降级检索: {query}")

        try:
            # 尝试至少用一种方式检索
            if self.chroma_available:
                docs = self.child_store.similarity_search(
                    query,
                    k=self.k_final,
                    filter=filter if filter else {}
                )

                # 尝试从MySQL获取完整内容
                if self.mysql_available:
                    parent_ids = [doc.metadata.get("parent_id") for doc in docs if doc.metadata.get("parent_id")]
                    if parent_ids:
                        docs = self._get_parents_from_mysql(parent_ids, {})

                return RetrievalResult(
                    documents=docs,
                    sources=self._build_sources(docs, query),
                    total_latency_ms=0,
                    retrieval_metadata={"fallback": True, "reason": "chroma_only"}
                )
        except Exception as e:
            logger.error(f"降级检索也失败: {e}")

        # 完全失败，返回空结果
        return RetrievalResult(
            documents=[],
            sources=[],
            total_latency_ms=0,
            retrieval_metadata={"fallback": True, "reason": "all_failed"}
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
        """
        同步检索主流程
        对应文章完整的检索流程
        """
        start_ts = time.perf_counter()
        trace_id = get_trace_id()

        # ★★★ 执行健康检查 ★★★
        if self.enable_health_check:
            healthy, issues = self._health_check()
            if not healthy:
                logger.warning(f"健康检查失败，使用降级检索: {issues}")
                return self._fallback_retrieve(query, filter)

        # ── Step 1: 向量检索 (Dense) ────────────────────────────────
        # ★★★ 使用embed_text进行向量检索（已在Chroma中存储） ★★★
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

        # ── Step 2: BM25检索 (Sparse) ──────────────────────────────
        # ★★★ 使用sparse_text进行关键词检索 ★★★
        # 对查询做同样的清理，与索引时的sparse_text保持一致
        t0 = time.perf_counter()
        clean_query = self._clean_for_sparse(query)
        scores_bm25 = self.bm25.get_scores(clean_query.lower().split())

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
                # ★★★ 记录清理后的查询 ★★★
                "clean_query": clean_query[:100],
            },
        )

        # ── Step 3: RRF融合 ──────────────────────────────────────────
        # ★★★ 在parent_id层面进行融合 ★★★
        t0 = time.perf_counter()
        rrf_scores: Dict[str, float] = {}

        # 为vector结果添加分数
        for rank, doc in enumerate(vector_children):
            pid = doc.metadata.get("parent_id")
            if pid:
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1 / (self.rrf_k + rank + 1)

        # 为BM25结果添加分数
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
                "unique_parents": len(rrf_scores),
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
            return RetrievalResult(
                documents=[],
                sources=[],
                total_latency_ms=total_latency_ms,
                retrieval_metadata={"reason": "no_rrf_scores"}
            )

        # ── Step 4: Parent扩展 ──────────────────────────────────────
        # ★★★ 从MySQL获取parent文档（真相源） ★★★
        t0 = time.perf_counter()
        expand_k = self.k_final * 2 if self.use_reranker else self.k_final
        top_parent_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:expand_k]

        # ★★★ 从MySQL获取完整的parent文档 ★★★
        parent_docs = self._get_parents_from_mysql(top_parent_ids, rrf_scores)

        expansion_latency_ms = (time.perf_counter() - t0) * 1000
        self._log_stage(
            trace_id=trace_id,
            query=query,
            stage="parent_expansion",
            latency_ms=expansion_latency_ms,
            results_count=len(parent_docs),
            extra={
                "expand_k": expand_k,
                "source": "mysql" if parent_docs and parent_docs[0].metadata.get(
                    "source") == "mysql" else "chroma_fallback",
            },
        )

        # ── Step 5: Rerank重排序 ──────────────────────────────────
        # ★★★ 使用BGE-reranker进行精排 ★★★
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

        # ── Step 6: 构建Sources ──────────────────────────────────────
        # ★★★ 构建完整的引用信息 ★★★
        sources = self._build_sources(parent_docs, query)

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
                "citations": [s["citation"] for s in sources],
            },
        )

        # ★★★ 返回结果，包含检索元信息 ★★★
        return RetrievalResult(
            documents=parent_docs,
            sources=sources,
            total_latency_ms=total_latency_ms,
            retrieval_metadata={
                "total_latency_ms": total_latency_ms,
                "vector_latency_ms": vector_latency_ms,
                "bm25_latency_ms": bm25_latency_ms,
                "rrf_latency_ms": rrf_latency_ms,
                "expansion_latency_ms": expansion_latency_ms,
                "rerank_latency_ms": rerank_latency_ms,
                "num_parents_found": len(parent_docs),
                "source": "mysql" if parent_docs and parent_docs[0].metadata.get(
                    "source") == "mysql" else "chroma_fallback",
            }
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
            "query": query[:200],  # 限制长度
            "stage": stage,
            "latency_ms": round(latency_ms, 2),
            "results_count": results_count,
        }
        if extra:
            payload.update(extra)
        logger.info("retrieval_stage", extra=payload)

    # ★★★ 新增：获取检索统计信息 ★★★
    def get_stats(self) -> Dict[str, Any]:
        """
        获取检索器统计信息
        用于监控和诊断
        """
        return {
            "mysql_available": self.mysql_available,
            "chroma_available": self.chroma_available,
            "use_reranker": self.use_reranker,
            "k_children": self.k_children,
            "k_final": self.k_final,
            "corpus_size": len(self.corpus_docs),
            "last_health_check": self.last_health_check,
            "health_check_interval": self.health_check_interval,
        }