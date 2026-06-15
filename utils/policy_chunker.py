"""
scripts/build_index.py  — production chunker for million-token PDFs
"""
import hashlib
import asyncio
import re
from typing import List, Tuple, Generator
from langchain_core.documents import Document
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.pdf import PyPDFLoader

from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
import chromadb
import tiktoken
import os
from dotenv import load_dotenv
load_dotenv()

ALIYUN_API_KEY     = os.getenv("ALIYUN_API_KEY")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "/Users/clarknexus/Desktop/E/Mine/PythonCode/new-agent-application/chroma_db")
PDF_PATH           = "/Users/clarknexus/Desktop/E/Mine/PythonCode/new-agent-application/policy/SkyReach_Airlines_Conditions_of_Carriage.pdf"
MD_PATH = "/Users/clarknexus/Desktop/E/Mine/PythonCode/new-agent-application/policy/SkyReach_Airlines_Conditions_of_Carriage.md"
CHILD_COLLECTION  = "policy_child"   # what gets searched
PARENT_COLLECTION = "policy_parent"  # what gets returned to LLM


class ProductionPolicyChunker:

    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        # Chapter-level separators — tried in order
        self.parent_separators = [
            # 中文章节（保留原有）
            r"\n第[一二三四五六七八九十百千万]+章",
            r"\n第[0-9一二三四五六七八九十百千万]+条",
            r"\n【[^】]+】",

            # 英文章节（新增）
            r"\n(?:CHAPTER|Chapter)\s+[IVX0-9]+",  # CHAPTER 1, Chapter I
            r"\n(?:SECTION|Section)\s+[0-9.]+",  # Section 1.2
            r"\n(?:ARTICLE|Article)\s+[0-9]+",  # Article 3

            # 通用标题格式（新增）
            r"\n#{1,6}\s+[^\n]+",  # Markdown标题
            r"\n[0-9]+\.\s+[A-Z][^\n]{3,}",  # "1. Title" 格式

            # 段落边界（保留）
            "\n\n\n",
            "\n\n",
        ]
        self.child_separators = ["\n\n", "\n", "。", "；", "，", " "]

        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=100,
            length_function=self._count_tokens,
            separators=self.parent_separators,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50,
            length_function=self._count_tokens,
            separators=self.child_separators,
        )

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def _infer_section(self, text: str) -> str:
        """Extract section label from chunk for metadata filtering."""
        patterns = {
            "refund":   r"退款|退货|退还|refund",
            "shipping": r"配送|运费|快递|shipping|delivery",
            "privacy":  r"隐私|个人信息|数据|privacy",
            "payment":  r"支付|付款|结算|payment",
            "warranty": r"保修|质保|warranty",
        }
        for label, pattern in patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return label
        return "general"

    def stream_pages(self, pdf_path: str) -> Generator[Document, None, None]:
        """
        Yield one page at a time — never loads full PDF into memory.
        PyPDFLoader.lazy_load() is the key: it reads page by page.
        """
        loader = PyPDFLoader(pdf_path)
        for page in loader.lazy_load():   # ← lazy, not .load()
            yield page

    def chunk_page(self,pdf_path, page: Document) -> Tuple[List[Document], List[Document]]:
        """Split one page into parent + child chunks."""
        text = page.page_content
        if not text.strip():
            return [], []

        page_num = page.metadata.get("page", 0)
        parents, children = [], []

        parent_texts = self.parent_splitter.split_text(text)

        for i, parent_text in enumerate(parent_texts):
            parent_id = hashlib.md5(
                f"{pdf_path}_{page_num}_{i}".encode()
            ).hexdigest()

            section = self._infer_section(parent_text)

            parent_doc = Document(
                page_content=parent_text,
                metadata={
                    "chunk_level": "parent",
                    "parent_id": parent_id,
                    "page": page_num,
                    "chunk_index": i,
                    "section": section,           # ← used for intent filtering
                    "token_count": self._count_tokens(parent_text),
                    "doc_type": "policy",
                }
            )
            parents.append(parent_doc)

            # Each parent produces N children
            child_texts = self.child_splitter.split_text(parent_text)
            for j, child_text in enumerate(child_texts):
                child_doc = Document(
                    page_content=child_text,
                    metadata={
                        "chunk_level": "child",
                        "parent_id": parent_id,    # ← link back to parent
                        "page": page_num,
                        "section": section,
                        "child_index": j,
                        "doc_type": "policy",
                    }
                )
                children.append(child_doc)

        return parents, children
