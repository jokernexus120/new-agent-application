"""
scripts/build_index.py  — production chunker supporting PDF and Markdown
"""
import hashlib
import re
from typing import List, Tuple, Generator
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
import chromadb
import tiktoken
import os
from dotenv import load_dotenv
load_dotenv()

ALIYUN_API_KEY     = os.getenv("ALIYUN_API_KEY")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
PDF_PATH = "/Users/clarknexus/Desktop/E/Mine/PythonCode/new-agent-application/policy/SkyReach_Airlines_Conditions_of_Carriage.pdf"
MD_PATH  = "/Users/clarknexus/Desktop/E/Mine/PythonCode/new-agent-application/policy/SkyReach_Airlines_Conditions_of_Carriage.md"
CHILD_COLLECTION  = "policy_child"
PARENT_COLLECTION = "policy_parent"
BATCH_SIZE = 50


class ProductionPolicyChunker:

    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

        self.parent_separators = [
            # Chinese sections
            r"\n第[一二三四五六七八九十百千万]+章",
            r"\n第[0-9一二三四五六七八九十百千万]+条",
            r"\n【[^】]+】",
            # English sections
            r"\n(?:CHAPTER|Chapter)\s+[IVX0-9]+",
            r"\n(?:SECTION|Section)\s+[0-9.]+",
            r"\n(?:ARTICLE|Article)\s+[0-9]+",
            # Markdown headings — most important for .md files
            "\n# ",
            "\n## ",
            "\n### ",
            "\n#### ",
            # Numbered titles
            r"\n[0-9]+\.\s+[A-Z][^\n]{3,}",
            # Paragraph boundaries
            "\n\n\n",
            "\n\n",
        ]

        self.child_separators = ["\n\n", "\n", "。", "；", "，", ". ", " "]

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
        """Infer section label for intent-based filtering."""
        patterns = {
            "refund":    r"退款|退货|退还|refund|cancellation|cancel",
            "shipping":  r"配送|运费|快递|shipping|delivery|baggage|luggage",
            "privacy":   r"隐私|个人信息|数据|privacy|personal.data",
            "payment":   r"支付|付款|结算|payment|fare|ticket|price",
            "warranty":  r"保修|质保|warranty|liability|compensation",
        }
        for label, pattern in patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return label
        return "general"

    # ── PDF streaming ──────────────────────────────────────────────────────

    def stream_pages(self, pdf_path: str) -> Generator[Document, None, None]:
        """Yield one PDF page at a time — never loads full file into memory."""
        loader = PyPDFLoader(pdf_path)
        for page in loader.lazy_load():
            yield page

    def chunk_page(self, pdf_path: str, page: Document) -> Tuple[List[Document], List[Document]]:
        """Split one PDF page into (parent_docs, child_docs)."""
        text = page.page_content
        if not text.strip():
            return [], []

        page_num = page.metadata.get("page", 0)
        return self._split_text(
            text=text,
            source=pdf_path,
            page_num=page_num,
        )

    # ── Markdown streaming ─────────────────────────────────────────────────

    def stream_sections(self, md_path: str) -> Generator[Document, None, None]:
        """
        Split markdown by top-level heading (#) and yield one section at a time.
        This is the markdown equivalent of stream_pages — each section is one chunk
        of work, never the whole file at once.
        """
        with open(md_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Split on top-level headings — keep the heading attached to its content
        # re.split with a capture group keeps the delimiter in the result list
        parts = re.split(r'(\n# |\A# )', content)

        buffer = ""
        section_index = 0

        for part in parts:
            if part in ('\n# ', '# '):
                # Flush previous section
                if buffer.strip():
                    yield Document(
                        page_content=buffer.strip(),
                        metadata={
                            "source":        md_path,
                            "section_index": section_index,
                            "file_type":     "markdown",
                        }
                    )
                    section_index += 1
                buffer = "# "   # start new section with heading marker
            else:
                buffer += part

        # Flush last section
        if buffer.strip():
            yield Document(
                page_content=buffer.strip(),
                metadata={
                    "source":        md_path,
                    "section_index": section_index,
                    "file_type":     "markdown",
                }
            )

    def chunk_section(self, md_path: str, section: Document) -> Tuple[List[Document], List[Document]]:
        """Split one markdown section into (parent_docs, child_docs)."""
        text = section.page_content
        if not text.strip():
            return [], []

        section_index = section.metadata.get("section_index", 0)
        return self._split_text(
            text=text,
            source=md_path,
            page_num=section_index,   # reuse page_num field for section index
        )

    # ── Shared splitting logic ─────────────────────────────────────────────

    def _split_text(
        self,
        text: str,
        source: str,
        page_num: int,
    ) -> Tuple[List[Document], List[Document]]:
        """
        Core splitting logic shared by both PDF and Markdown paths.
        Returns (parent_docs, child_docs).
        """
        parents:  List[Document] = []
        children: List[Document] = []

        parent_texts = self.parent_splitter.split_text(text)

        for i, parent_text in enumerate(parent_texts):
            if not parent_text.strip():
                continue

            parent_id = hashlib.md5(
                f"{source}_{page_num}_{i}".encode()
            ).hexdigest()

            section = self._infer_section(parent_text)

            parent_doc = Document(
                page_content=parent_text,
                metadata={
                    "chunk_level": "parent",
                    "parent_id":   parent_id,
                    "page":        page_num,
                    "chunk_index": i,
                    "section":     section,
                    "token_count": self._count_tokens(parent_text),
                    "doc_type":    "policy",
                    "source":      source,
                }
            )
            parents.append(parent_doc)

            child_texts = self.child_splitter.split_text(parent_text)
            for j, child_text in enumerate(child_texts):
                if not child_text.strip():
                    continue
                children.append(Document(
                    page_content=child_text,
                    metadata={
                        "chunk_level": "child",
                        "parent_id":   parent_id,
                        "page":        page_num,
                        "section":     section,
                        "child_index": j,
                        "doc_type":    "policy",
                        "source":      source,
                    }
                ))

        return parents, children


# ── Builder ────────────────────────────────────────────────────────────────

def build_index(source_path: str, reset: bool = False):
    """
    Build Chroma index from either a PDF or Markdown file.
    Detects file type automatically from the extension.
    """
    is_markdown = source_path.endswith(".md")
    file_type   = "Markdown" if is_markdown else "PDF"

    print(f"Source:   {source_path}  ({file_type})")
    print(f"ChromaDB: {CHROMA_PERSIST_DIR}")
    print()

    # ── Embeddings ────────────────────────────────────────────────────
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v3",
        dashscope_api_key=ALIYUN_API_KEY,
    )

    # ── Chroma client ─────────────────────────────────────────────────
    client   = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    existing = [c.name for c in client.list_collections()]

    if reset:
        for name in [CHILD_COLLECTION, PARENT_COLLECTION]:
            if name in existing:
                client.delete_collection(name)
                print(f"Dropped: {name}")
    else:
        both_exist = CHILD_COLLECTION in existing and PARENT_COLLECTION in existing
        if both_exist:
            answer = input("Collections already exist. Rebuild? [y/N]: ").strip().lower()
            if answer != "y":
                print("Aborted.")
                return

    child_store = Chroma(
        collection_name=CHILD_COLLECTION,
        embedding_function=embeddings,
        client=client,
    )
    parent_store = Chroma(
        collection_name=PARENT_COLLECTION,
        embedding_function=embeddings,
        client=client,
    )

    # ── Stream and chunk ──────────────────────────────────────────────
    chunker      = ProductionPolicyChunker()
    parent_batch: List[Document] = []
    child_batch:  List[Document] = []
    total_units, total_parents, total_children = 0, 0, 0

    print("-" * 50)

    if is_markdown:
        # Markdown path — stream by section
        for section in chunker.stream_sections(source_path):
            total_units += 1
            parents, children = chunker.chunk_section(source_path, section)
            parent_batch.extend(parents)
            child_batch.extend(children)

            if len(child_batch) >= BATCH_SIZE:
                child_store.add_documents(child_batch)
                parent_store.add_documents(parent_batch)
                total_parents  += len(parent_batch)
                total_children += len(child_batch)
                print(f"  Section {total_units:>4} | parents={total_parents:>5} | children={total_children:>5}")
                parent_batch, child_batch = [], []
    else:
        # PDF path — stream by page
        for page in chunker.stream_pages(source_path):
            total_units += 1
            parents, children = chunker.chunk_page(source_path, page)
            parent_batch.extend(parents)
            child_batch.extend(children)

            if len(child_batch) >= BATCH_SIZE:
                child_store.add_documents(child_batch)
                parent_store.add_documents(parent_batch)
                total_parents  += len(parent_batch)
                total_children += len(child_batch)
                print(f"  Page {total_units:>4} | parents={total_parents:>5} | children={total_children:>5}")
                parent_batch, child_batch = [], []

    # ── Flush remainder ───────────────────────────────────────────────
    if child_batch:
        child_store.add_documents(child_batch)
        parent_store.add_documents(parent_batch)
        total_parents  += len(parent_batch)
        total_children += len(child_batch)

    # ── Summary ───────────────────────────────────────────────────────
    print("-" * 50)
    print(f"Done.")
    print(f"  {'Sections' if is_markdown else 'Pages'} : {total_units}")
    print(f"  Parents  : {total_parents}  → '{PARENT_COLLECTION}'")
    print(f"  Children : {total_children} → '{CHILD_COLLECTION}'")
    print()
    print("Start the service: uvicorn main:app --reload")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=MD_PATH,       help="Path to .md or .pdf file")
    parser.add_argument("--reset",  action="store_true",   help="Drop existing collections first")
    args = parser.parse_args()

    if not os.path.exists(args.source):
        print(f"ERROR: File not found at {args.source}")
        raise SystemExit(1)

    build_index(source_path=args.source, reset=args.reset)