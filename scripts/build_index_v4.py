"""
Offline index builder — 流式写入增强版
支持 MinerU JSON 解析 (content_list.json, content_list_v2.json, model.json)
优化版：增加章节级聚合切片策略 + 标题层级校正 + 噪声过滤 + 表格语义增强
"""
import sys
import os
import argparse
import hashlib
import re
import json
import pickle
from typing import List, Tuple, Generator, Dict, Optional, Iterator
from datetime import datetime
from dataclasses import dataclass, asdict, field
import time
from chromadb.api.types import EmbeddingFunction
from typing import List
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

import chromadb
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
import tiktoken
from rank_bm25 import BM25Okapi
import pymysql
from pymysql.cursors import DictCursor
import pymupdf
from sqlalchemy import create_engine, text, Column, Integer, String, Text, JSON, DateTime, Enum
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.dialects.mysql import insert
from sqlalchemy.pool import QueuePool

from config.config import Config

# ── Config ──────────────────────────────────────────────────────────────────
ALIYUN_API_KEY = os.getenv("ALIYUN_API_KEY")
CHROMA_PERSIST_DIR = Config.CHROMA_PERSIST_DIR

DEFAULT_PDF_PATH = Config.DEFAULT_PDF_PATH
DEFAULT_MINERU_JSON = Config.DEFAULT_MINERU_JSON
CHILD_COLLECTION = "policy_child"
PARENT_COLLECTION = "policy_parent"
BATCH_SIZE = 50
BM25_INDEX_PATH = Config.BM25_INDEX_PATH

# MySQL配置
MYSQL_HOST = Config.MYSQL_HOST
MYSQL_PORT = Config.MYSQL_PORT
MYSQL_USER = Config.MYSQL_USER
MYSQL_PASSWORD = Config.MYSQL_PASSWORD
MYSQL_DATABASE = Config.MYSQL_DB

# ── Database Models ──────────────────────────────────────────────────────────
Base = declarative_base()


class DocChunk(Base):
    __tablename__ = 'doc_chunks'
    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(String(64), nullable=False, comment='文档ID')
    chunk_type = Column(String(64), nullable=False, comment='块类型')
    content = Column(Text, nullable=False, comment='展示原文')
    embed_text = Column(Text, nullable=False, comment='向量化用文本')
    sparse_text = Column(Text, nullable=False, comment='关键词检索用文本')
    title_path = Column(String(1024), comment='标题路径')
    parent_id = Column(Integer, comment='父块ID')
    chunk_level = Column(Integer, default=0, comment='0=parent, 1=child')
    vector_id = Column(String(64), comment='向量库中的ID')
    collection_name = Column(String(64), comment='所属collection名')
    table_caption = Column(String(255), comment='表格标题')
    row_index = Column(Integer, comment='行号')
    col_map = Column(JSON, comment='列名映射')
    page_num = Column(Integer, comment='页码')
    section = Column(String(64), comment='章节分类')
    token_count = Column(Integer, comment='token数')
    quality_tag = Column(Enum('high', 'medium', 'low', 'fallback'), default='high')
    status = Column(Integer, default=1)
    error_msg = Column(Text)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


# ── Progress Tracker ──────────────────────────────────────────────────────────

@dataclass
class BuildProgress:
    """构建进度追踪"""
    doc_id: str
    total_pages: int = 0
    processed_pages: int = 0
    total_chunks: int = 0
    parent_count: int = 0
    child_count: int = 0
    chroma_written: int = 0
    mysql_written: int = 0
    errors: List[Dict] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)
    last_update: float = field(default_factory=time.time)
    chunk_rate: float = 0.0

    def update(self, chunks_count: int = 0):
        self.total_chunks += chunks_count
        now = time.time()
        elapsed = now - self.last_update
        if elapsed > 0 and chunks_count > 0:
            self.chunk_rate = chunks_count / elapsed
        self.last_update = now

    def summary(self) -> str:
        elapsed = time.time() - self.start_time
        return (f"📊 进度: 页 {self.processed_pages}/{self.total_pages}, "
                f"切片 {self.total_chunks}, "
                f"Parent {self.parent_count}, Child {self.child_count}, "
                f"速率 {self.chunk_rate:.1f}/s, "
                f"耗时 {elapsed:.1f}s")


class DashScopeEmbeddingFunction(EmbeddingFunction):
    """将 LangChain 的 DashScopeEmbeddings 适配为 ChromaDB 的 EmbeddingFunction"""

    def __init__(self, dashscope_embeddings):
        self.embeddings = dashscope_embeddings

    def __call__(self, input: List[str]) -> List[List[float]]:
        embeddings = self.embeddings.embed_documents(input)
        return [emb.tolist() if isinstance(emb, np.ndarray) else emb for emb in embeddings]


# ── Title Level Refiner ──────────────────────────────────────────────────

class TitleLevelRefiner:
    """
    标题层级后处理器
    基于正则模式修正 MinerU 的标题层级推断
    """

    # 章节边界关键词（遇到这些关键词时，开启新的独立章节）
    CHAPTER_BOUNDARY_PATTERNS = [
        r'^第[一二三四五六七八九十百千万]+章',
        r'^第[0-9一二三四五六七八九十百千万]+章',
        r'^Chapter\s+[IVX0-9]+',
        r'^CHAPTER\s+[IVX0-9]+',
        r'^附录',
        r'^附\s+录',
        r'^附件',
        r'^附则',
        r'^Annex',
        r'^Appendix',
    ]

    # 强制为一级标题的模式
    LEVEL1_PATTERNS = [
        r'^第[一二三四五六七八九十百千万]+章',
        r'^第[0-9一二三四五六七八九十百千万]+章',
        r'^Chapter\s+[IVX0-9]+',
        r'^CHAPTER\s+[IVX0-9]+',
        r'^附录',
        r'^附\s+录',
    ]

    # 强制为二级标题的模式
    LEVEL2_PATTERNS = [
        r'^第[一二三四五六七八九十百千万]+条',
        r'^第[0-9一二三四五六七八九十百千万]+条',
        r'^Article\s+[0-9]+',
        r'^Section\s+[0-9.]+',
    ]

    @classmethod
    def is_chapter_boundary(cls, text: str) -> bool:
        """判断是否为章节边界（开启新章节）"""
        for pattern in cls.CHAPTER_BOUNDARY_PATTERNS:
            if re.match(pattern, text.strip()):
                return True
        return False

    @classmethod
    def refine_level(cls, text: str, original_level: int) -> int:
        """
        修正标题层级
        返回修正后的层级（0 表示这是独立章节边界，但层级需要特殊处理）
        """
        text_stripped = text.strip()

        # 检查强制一级标题模式
        for pattern in cls.LEVEL1_PATTERNS:
            if re.match(pattern, text_stripped):
                return 1

        # 检查强制二级标题模式
        for pattern in cls.LEVEL2_PATTERNS:
            if re.match(pattern, text_stripped):
                return 2

        # 如果是章节边界但没有匹配到强制层级，默认为一级
        if cls.is_chapter_boundary(text_stripped):
            return 1

        # 其他情况保持原层级
        return original_level

    @classmethod
    def should_reset_stack(cls, text: str) -> bool:
        """
        判断是否应该重置标题栈
        用于处理附录、附则等独立章节
        """
        text_stripped = text.strip()
        reset_patterns = [
            r'^附录',
            r'^附\s+录',
            r'^附件',
            r'^附则',
            r'^Annex',
            r'^Appendix',
        ]
        for pattern in reset_patterns:
            if re.match(pattern, text_stripped):
                return True
        return False


# ── Noise Filter ──────────────────────────────────────────────────────────

class NoiseFilter:
    """
    噪声过滤器
    过滤 MinerU 漏掉的页眉、页脚、水印、页码等噪音
    """

    # 页码模式
    PAGE_PATTERNS = [
        r'^第?\s*\d+\s*页\s*[/共]?\s*\d*\s*页?$',
        r'^\s*\d+\s*/\s*\d+\s*$',
        r'^\s*-\s*\d+\s*-\s*$',
        r'^\s*\(\s*\d+\s*\)\s*$',
        r'^\s*P\.?\s*\d+\s*$',
        r'^\s*Page\s*\d+\s*$',
    ]

    # 水印/标记模式
    WATERMARK_PATTERNS = [
        r'DRAFT',
        r'CONFIDENTIAL',
        r'机密',
        r'草稿',
        r'内部资料',
        r'仅供内部使用',
    ]

    # 纯数字模式（短数字可能是页码）
    PURE_NUMBER_PATTERN = r'^\s*\d+\s*$'

    @classmethod
    def is_noise(cls, text: str) -> bool:
        """
        判断文本是否为噪声
        """
        if not text or not text.strip():
            return True

        text_stripped = text.strip()

        # 检查页码模式
        for pattern in cls.PAGE_PATTERNS:
            if re.match(pattern, text_stripped):
                return True

        # 检查水印模式（忽略大小写）
        for pattern in cls.WATERMARK_PATTERNS:
            if re.search(pattern, text_stripped, re.IGNORECASE):
                return True

        # 纯数字且长度 < 10（可能是页码）
        if re.match(cls.PURE_NUMBER_PATTERN, text_stripped) and len(text_stripped) < 10:
            return True

        # 极短文本且包含特殊字符（可能是标记）
        if len(text_stripped) < 3 and re.match(r'^[^\w\s]+$', text_stripped):
            return True

        return False


# ── MinerU Streaming Parser ──────────────────────────────────────────────────

class MinerUStreamingParser:
    """
    MinerU流式解析器 - 基于MinerU的JSON输出
    支持 content_list.json, content_list_v2.json, model.json
    增强版：集成标题层级修正 + 噪声过滤
    """

    def __init__(self, json_path: str):
        self.json_path = json_path
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self._title_stack: List[Dict] = []
        self._current_page = 0
        self._content_list = None
        self._total_pages = 0
        self._json_version = None
        self._title_refiner = TitleLevelRefiner()
        self._noise_filter = NoiseFilter()

    def load_content_list(self):
        """加载MinerU的JSON文件"""
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        absolute_path = self.json_path
        is_right = 0

        if absolute_path.endswith('_content_list.json'):
            self._json_version = 'v1'
            self._content_list = data
            pages = set()
            for item in data:
                if 'page_idx' in item:
                    pages.add(item['page_idx'])
            self._total_pages = len(pages)
            is_right = 1
            print(f"✅ 检测到 content_list.json 格式，共 {self._total_pages} 页")

        if absolute_path.endswith('_content_list_v2.json'):
            self._json_version = 'v2'
            self._content_list = data
            self._total_pages = len(data)
            is_right = 1
            print(f"✅ 检测到 content_list_v2.json 格式，共 {self._total_pages} 页")

        if absolute_path.endswith('_model.json'):
            self._json_version = 'model'
            self._content_list = data
            self._total_pages = len(self._content_list)
            is_right = 1
            print(f"✅ 检测到 model.json 格式，共 {self._total_pages} 页")

        if is_right != 1:
            raise ValueError(f"不支持的JSON格式: {type(data)}")

        return self

    def parse_stream(self, pdf_path: str = None) -> Generator[Dict, None, None]:
        """流式解析MinerU输出，逐块生成结构化元素"""
        if self._content_list is None:
            self.load_content_list()

        if self._json_version == 'v2':
            yield from self._parse_v2()
        elif self._json_version == 'v1':
            yield from self._parse_v1()
        elif self._json_version == 'model':
            yield from self._parse_model()
        else:
            raise ValueError(f"不支持的JSON版本: {self._json_version}")

    def _parse_v2(self) -> Generator[Dict, None, None]:
        """解析 content_list_v2.json (按页分组)"""
        for page_idx, page_items in enumerate(self._content_list):
            self._current_page = page_idx + 1

            for item in page_items:
                item_type = item.get('type', '')
                if item_type in ['page_header', 'page_footer', 'page_number', 'page_aside_text', 'page_footnote']:
                    continue
                yield from self._process_item(item, page_idx + 1)

            yield {"type": "_page_marker", "page_num": page_idx + 1, "total": self._total_pages}

    def _parse_v1(self) -> Generator[Dict, None, None]:
        """解析 content_list.json (平铺列表)"""
        last_page = -1

        for item in self._content_list:
            page_idx = item.get('page_idx', 0)
            item_type = item.get('type', '')

            if item_type in ['header', 'footer', 'page_number', 'aside_text', 'page_footnote']:
                continue

            if page_idx != last_page and last_page >= 0:
                yield {"type": "_page_marker", "page_num": page_idx + 1, "total": self._total_pages}

            last_page = page_idx
            self._current_page = page_idx + 1
            yield from self._process_item(item, page_idx + 1)

        if last_page >= 0:
            yield {"type": "_page_marker", "page_num": last_page + 1, "total": self._total_pages}

    def _parse_model(self) -> Generator[Dict, None, None]:
        """
        解析 model.json (二维数组格式)
        结构: [[{page1_items}], [{page2_items}], ...]
        """
        for page_idx, page_items in enumerate(self._content_list):
            self._current_page = page_idx + 1

            for item in page_items:
                item_type = item.get('type', '')
                bbox = item.get('bbox', [])
                content = item.get('content')

                if item_type in ['header', 'footer', 'page_number']:
                    continue

                # ── 文档标题 (一级标题) ──
                if item_type == 'doc_title':
                    text = self._extract_text_from_content(content)
                    if text:
                        # 噪声过滤
                        if self._noise_filter.is_noise(text):
                            continue
                        refined_level = self._title_refiner.refine_level(text, 1)
                        # 检查是否需要重置栈（如附录）
                        if self._title_refiner.should_reset_stack(text):
                            self._title_stack = []
                        self._update_title_stack(text, refined_level)
                        yield {
                            "type": "title",
                            "level": refined_level,
                            "text": text,
                            "page": page_idx + 1,
                            "bbox": bbox,
                            "metadata": item
                        }

                # ── 段落标题 ──
                elif item_type == 'paragraph_title':
                    text = self._extract_text_from_content(content)
                    if text:
                        # 噪声过滤
                        if self._noise_filter.is_noise(text):
                            continue
                        # 判断是否为章/节标题来调整层级
                        level = 2
                        if text and ('章' in text or 'Chapter' in text):
                            level = 1
                        elif text and ('条' in text or 'Article' in text or 'Section' in text):
                            level = 2
                        # 应用层级修正
                        refined_level = self._title_refiner.refine_level(text, level)
                        # 检查是否需要重置栈（如附录）
                        if self._title_refiner.should_reset_stack(text):
                            self._title_stack = []
                        self._update_title_stack(text, refined_level)
                        yield {
                            "type": "title",
                            "level": refined_level,
                            "text": text,
                            "page": page_idx + 1,
                            "bbox": bbox,
                            "metadata": item
                        }

                # ── 普通文本段落 ──
                elif item_type == 'text':
                    text = self._extract_text_from_content(content)
                    if text and text.strip():
                        # 噪声过滤
                        if self._noise_filter.is_noise(text):
                            continue
                        yield {
                            "type": "paragraph",
                            "text": text,
                            "page": page_idx + 1,
                            "bbox": bbox,
                            "metadata": item
                        }

                # ── 表格 ──
                elif item_type == 'table':
                    if content and isinstance(content, str):
                        table_data = self._extract_table_from_html(content)
                        if table_data:
                            # 表格语义增强：生成自然语言摘要
                            enriched = self._enrich_table_semantic(table_data)
                            yield {
                                "type": "table",
                                **enriched,
                                "page": page_idx + 1,
                                "bbox": bbox,
                                "metadata": item
                            }
                    elif content and isinstance(content, dict):
                        html = content.get('table_body', '') or content.get('html', '')
                        caption = content.get('table_caption', '')
                        if isinstance(caption, list):
                            caption = self._extract_text_from_content(caption)
                        if html:
                            table_data = self._extract_table_from_html(html)
                            if table_data:
                                table_data['caption'] = caption or table_data.get('caption', '表格')
                                enriched = self._enrich_table_semantic(table_data)
                                yield {
                                    "type": "table",
                                    **enriched,
                                    "page": page_idx + 1,
                                    "bbox": bbox,
                                    "metadata": item
                                }

                # ── 列表 ──
                elif item_type == 'list':
                    if content and isinstance(content, list):
                        for idx, list_item in enumerate(content):
                            if isinstance(list_item, str) and list_item.strip():
                                if self._noise_filter.is_noise(list_item):
                                    continue
                                yield {
                                    "type": "list_item",
                                    "text": list_item,
                                    "page": page_idx + 1,
                                    "list_index": idx,
                                    "metadata": item
                                }
                    elif content and isinstance(content, str) and content.strip():
                        if self._noise_filter.is_noise(content):
                            continue
                        yield {
                            "type": "list_item",
                            "text": content,
                            "page": page_idx + 1,
                            "metadata": item
                        }

                # ── OCR 文本 ──
                elif item_type == 'ocr_text':
                    text = item.get('text', '')
                    if text and text.strip():
                        if self._noise_filter.is_noise(text):
                            continue
                        if self._is_likely_title(text, bbox):
                            refined_level = self._title_refiner.refine_level(text, 3)
                            if self._title_refiner.should_reset_stack(text):
                                self._title_stack = []
                            self._update_title_stack(text, refined_level)
                            yield {
                                "type": "title",
                                "level": refined_level,
                                "text": text,
                                "page": page_idx + 1,
                                "bbox": bbox,
                                "metadata": item
                            }
                        else:
                            yield {
                                "type": "paragraph",
                                "text": text,
                                "page": page_idx + 1,
                                "bbox": bbox,
                                "metadata": item
                            }

                # ── 图片 ──
                elif item_type in ['image', 'chart']:
                    caption = ''
                    if content:
                        caption = self._extract_text_from_content(content)
                    if caption and self._noise_filter.is_noise(caption):
                        caption = ''
                    yield {
                        "type": "image",
                        "img_path": item.get('img_path', ''),
                        "caption": caption,
                        "page": page_idx + 1,
                        "bbox": bbox,
                        "metadata": item
                    }

                # ── 其他类型 ──
                else:
                    text = self._extract_text_from_content(content)
                    if text and text.strip():
                        if self._noise_filter.is_noise(text):
                            continue
                        yield {
                            "type": "paragraph",
                            "text": text,
                            "page": page_idx + 1,
                            "bbox": bbox,
                            "metadata": item
                        }

            yield {"type": "_page_marker", "page_num": page_idx + 1, "total": self._total_pages}

    def _enrich_table_semantic(self, table_data: Dict) -> Dict:
        """
        表格语义增强：生成自然语言摘要，用于提升检索召回率
        """
        caption = table_data.get('caption', '')
        headers = table_data.get('headers', [])
        rows = table_data.get('rows', [])

        # 生成语义摘要
        summary_parts = []

        if caption and caption.strip():
            summary_parts.append(f"表格标题：{caption}")

        if headers:
            summary_parts.append(f"包含列：{', '.join(headers)}")

        if rows:
            summary_parts.append(f"共 {len(rows)} 行数据")

            # 提取关键数值用于语义描述
            numeric_values = []
            for row in rows:
                for cell in row:
                    # 提取数字（包括带单位的，如 "1000元"）
                    numbers = re.findall(r'(\d+\.?\d*)\s*(?:元|美元|欧元|英镑|万|千|亿|%|公里|kg|kg|吨)?', str(cell))
                    if numbers:
                        numeric_values.extend(numbers)

            if numeric_values:
                # 去重并限制数量
                unique_values = list(set(numeric_values))[:5]
                if unique_values:
                    summary_parts.append(f"包含数值：{', '.join(unique_values)}")

        # 存储到 table_data 的语义字段
        table_data['semantic_summary'] = '；'.join(summary_parts) if summary_parts else caption

        # 同时生成 embed_text 用的描述
        table_data['embed_description'] = f"{caption}。{'，'.join(summary_parts[1:])}" if summary_parts else caption

        return table_data

    def _extract_table_from_html(self, html_content: str) -> Optional[Dict]:
        """从 HTML 表格字符串中提取结构化的表格数据"""
        if not html_content or not isinstance(html_content, str):
            return None

        import re

        headers = []
        rows = []

        thead_match = re.search(r'<thead[^>]*>(.*?)</thead>', html_content, re.DOTALL | re.IGNORECASE)
        if thead_match:
            ths = re.findall(r'<th[^>]*>(.*?)</th>', thead_match.group(1), re.DOTALL | re.IGNORECASE)
            if ths:
                headers = [re.sub(r'<[^>]+>', ' ', th).strip() for th in ths]

        if not headers:
            first_tr_match = re.search(r'<tr[^>]*>(.*?)</tr>', html_content, re.DOTALL | re.IGNORECASE)
            if first_tr_match:
                ths = re.findall(r'<th[^>]*>(.*?)</th>', first_tr_match.group(1), re.DOTALL | re.IGNORECASE)
                if ths:
                    headers = [re.sub(r'<[^>]+>', ' ', th).strip() for th in ths]

        tr_matches = re.findall(r'<tr[^>]*>(.*?)</tr>', html_content, re.DOTALL | re.IGNORECASE)
        for tr_html in tr_matches:
            tds = re.findall(r'<td[^>]*>(.*?)</td>', tr_html, re.DOTALL | re.IGNORECASE)
            if tds:
                row = [re.sub(r'<[^>]+>', ' ', td).strip() for td in tds]
                ths_in_tr = re.findall(r'<th[^>]*>(.*?)</th>', tr_html, re.DOTALL | re.IGNORECASE)
                if ths_in_tr and not headers:
                    headers = [re.sub(r'<[^>]+>', ' ', th).strip() for th in ths_in_tr]
                elif tds:
                    rows.append(row)

        if not headers and rows:
            headers = rows[0]
            rows = rows[1:]

        if headers:
            headers = [self._clean_html_entities(h) for h in headers]
        if rows:
            rows = [[self._clean_html_entities(cell) for cell in row] for row in rows]

        return {
            "caption": "",
            "headers": headers,
            "rows": rows,
            "html": html_content
        }

    def _clean_html_entities(self, text: str) -> str:
        """清理 HTML 实体"""
        if not text:
            return text
        import html
        text = html.unescape(text)
        text = text.replace('&quot;', '"')
        text = text.replace('&amp;', '&')
        text = text.replace('&lt;', '<')
        text = text.replace('&gt;', '>')
        text = text.replace('&nbsp;', ' ')
        text = text.replace('&#x27;', "'")
        text = text.replace('&#x2F;', '/')
        return text

    def _is_likely_title(self, text: str, bbox: List) -> bool:
        """判断文本是否可能是标题"""
        if not text:
            return False

        text_stripped = text.strip()

        title_patterns = [
            r'^第[一二三四五六七八九十百千万]+章',
            r'^第[0-9一二三四五六七八九十百千万]+条',
            r'^【[^】]+】',
            r'^[A-Z][A-Z\s]{2,}',
            r'^[0-9]+\.\s+[A-Z]',
            r'^(CHAPTER|Chapter|SECTION|Section|ARTICLE|Article)\s+',
            r'^[A-Z][a-z]+(\s+[A-Z][a-z]+){0,3}$',
        ]

        for pattern in title_patterns:
            if re.match(pattern, text_stripped):
                return True

        if bbox and len(bbox) >= 4:
            y_center = (bbox[1] + bbox[3]) / 2
            if y_center < 0.4 and len(text_stripped) < 50:
                return True

        return False

    def _extract_text_from_lines(self, lines: List) -> str:
        """从lines结构中提取文本"""
        text_parts = []
        for line in lines:
            if isinstance(line, dict):
                spans = line.get('spans', [])
                for span in spans:
                    if isinstance(span, dict):
                        content = span.get('content', '')
                        if content:
                            text_parts.append(content)
        return ''.join(text_parts)

    def _extract_table_from_block(self, block: Dict) -> Optional[Dict]:
        """从block中提取表格数据"""
        lines = block.get('lines', [])
        if not lines:
            return None

        all_text = self._extract_text_from_lines(lines)

        rows = [row.strip() for row in all_text.split('\n') if row.strip()]
        if len(rows) < 2:
            return None

        headers = []
        data_rows = []
        for i, row in enumerate(rows):
            if '|' in row:
                cells = [cell.strip() for cell in row.split('|') if cell.strip()]
            elif '\t' in row:
                cells = [cell.strip() for cell in row.split('\t') if cell.strip()]
            else:
                cells = [row]

            if i == 0:
                headers = cells
            else:
                data_rows.append(cells)

        return {
            "caption": "",
            "headers": headers,
            "rows": data_rows
        }

    def _process_item(self, item: Dict, page_num: int) -> Generator[Dict, None, None]:
        """处理单个内容项 (v1/v2通用)"""
        item_type = item.get('type', 'text')
        content = item.get('content', {})

        if item_type == 'title':
            title_level = item.get('level', 1)
            title_content = self._extract_text_from_content(content)
            if title_content:
                if self._noise_filter.is_noise(title_content):
                    return
                refined_level = self._title_refiner.refine_level(title_content, title_level)
                if self._title_refiner.should_reset_stack(title_content):
                    self._title_stack = []
                self._update_title_stack(title_content, refined_level)
                yield {
                    "type": "title",
                    "level": refined_level,
                    "text": title_content,
                    "page": page_num,
                    "bbox": item.get('bbox'),
                    "metadata": item
                }
        elif item_type == 'paragraph':
            paragraph_content = self._extract_text_from_content(content)
            if paragraph_content:
                if self._noise_filter.is_noise(paragraph_content):
                    return
                yield {
                    "type": "paragraph",
                    "text": paragraph_content,
                    "page": page_num,
                    "bbox": item.get('bbox'),
                    "metadata": item
                }
        elif item_type == 'table':
            table_data = self._extract_table_from_item(item)
            if table_data:
                enriched = self._enrich_table_semantic(table_data)
                yield {
                    "type": "table",
                    **enriched,
                    "page": page_num,
                    "bbox": item.get('bbox'),
                    "metadata": item
                }
        elif item_type in ['image', 'chart']:
            caption = self._extract_text_from_content(content)
            if caption and self._noise_filter.is_noise(caption):
                caption = ''
            yield {
                "type": "image",
                "img_path": item.get('img_path', ''),
                "caption": caption,
                "page": page_num,
                "bbox": item.get('bbox'),
                "metadata": item
            }
        elif item_type == 'equation':
            equation_content = item.get('text', '') or self._extract_text_from_content(content)
            if equation_content:
                if self._noise_filter.is_noise(equation_content):
                    return
                yield {
                    "type": "equation",
                    "text": equation_content,
                    "page": page_num,
                    "bbox": item.get('bbox'),
                    "metadata": item
                }
        elif item_type == 'list':
            list_items = item.get('list_items', [])
            if list_items:
                for idx, list_item in enumerate(list_items):
                    if self._noise_filter.is_noise(list_item):
                        continue
                    yield {
                        "type": "list_item",
                        "text": list_item,
                        "page": page_num,
                        "list_index": idx,
                        "metadata": item
                    }
        elif item_type == 'code':
            code_content = item.get('code_body', '') or self._extract_text_from_content(content)
            if code_content:
                if self._noise_filter.is_noise(code_content):
                    return
                yield {
                    "type": "code",
                    "text": code_content,
                    "language": item.get('code_language', ''),
                    "page": page_num,
                    "bbox": item.get('bbox'),
                    "metadata": item
                }
        elif item_type == 'algorithm':
            algorithm_content = item.get('algorithm_content', '') or self._extract_text_from_content(content)
            if algorithm_content:
                if self._noise_filter.is_noise(algorithm_content):
                    return
                yield {
                    "type": "algorithm",
                    "text": algorithm_content,
                    "caption": item.get('algorithm_caption', ''),
                    "page": page_num,
                    "bbox": item.get('bbox'),
                    "metadata": item
                }

    def _extract_text_from_content(self, content) -> str:
        """从MinerU的content结构中提取纯文本"""
        if not content:
            return ""

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            texts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get('type') == 'text':
                        texts.append(item.get('content', ''))
                    elif 'content' in item:
                        texts.append(str(item['content']))
                elif isinstance(item, str):
                    texts.append(item)
            return ''.join(texts)

        if isinstance(content, dict):
            for key in ['title_content', 'paragraph_content', 'content', 'text']:
                if key in content:
                    val = content[key]
                    if isinstance(val, list):
                        return ''.join([self._extract_text_from_content(v) for v in val])
                    elif isinstance(val, str):
                        return val

        return str(content) if content else ""

    def _extract_table_from_item(self, item: Dict) -> Optional[Dict]:
        """从item中提取表格数据 (v1/v2)"""
        content = item.get('content', {})

        html = ''
        if isinstance(content, dict):
            html = content.get('table_body', '') or content.get('html', '')

        caption = ''
        if isinstance(content, dict):
            if 'table_caption' in content:
                caption = self._extract_text_from_content(content['table_caption'])

        if html:
            return {
                'caption': caption,
                'headers': [],
                'rows': [],
                'html': html
            }

        if 'text' in item and item['text']:
            return {
                'caption': caption,
                'headers': [],
                'rows': [],
                'html': item['text']
            }

        return None

    def _update_title_stack(self, text: str, level: int):
        """更新标题栈（增强版：支持章节边界重置）"""
        # 如果是章节边界，清空栈后重新开始
        if self._title_refiner.should_reset_stack(text):
            self._title_stack = []
        else:
            # 正常层级逻辑：弹出所有层级 >= 当前层级的标题
            while self._title_stack and self._title_stack[-1].get("level", 0) >= level:
                self._title_stack.pop()
        self._title_stack.append({"text": text, "level": level})

    def get_title_path(self) -> str:
        """获取当前标题路径"""
        path = " > ".join([t["text"] for t in self._title_stack])
        if len(path) > 900:
            truncated = path[:900]
            last_sep = truncated.rfind(' > ')
            if last_sep > 0:
                path = truncated[:last_sep] + ' > ...'
            else:
                path = truncated[:900] + '...'
        return path


# ── Streaming PDF Parser (Fallback) ──────────────────────────────────────────

class StreamingPDFParser:
    """
    流式PDF解析器 - 逐页生成结构化元素
    作为MinerU的fallback
    """

    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self._title_stack: List[Dict] = []
        self._title_refiner = TitleLevelRefiner()
        self._noise_filter = NoiseFilter()

    def parse_stream(self, pdf_path: str) -> Generator[Dict, None, None]:
        try:
            doc = pymupdf.open(pdf_path)
        except Exception as e:
            if "encrypted" in str(e).lower():
                raise ValueError(f"PDF 已加密，需要密码: {pdf_path}")
            raise e

        total_pages = len(doc)

        for page_num in range(total_pages):
            page = doc[page_num]
            blocks = page.get_text("dict")["blocks"]

            for block in blocks:
                if block["type"] == 0:
                    text = "".join([span["text"] for line in block["lines"]
                                    for span in line["spans"]])
                    text = text.strip()
                    if not text:
                        continue

                    # 噪声过滤
                    if self._noise_filter.is_noise(text):
                        continue

                    elem_type = self._classify_element(text, block)

                    if elem_type == "title":
                        level = self._get_title_level(text, block)
                        refined_level = self._title_refiner.refine_level(text, level)
                        if self._title_refiner.should_reset_stack(text):
                            self._title_stack = []
                        self._update_title_stack(text, refined_level)
                        yield {
                            "type": "title",
                            "level": refined_level,
                            "text": text,
                            "page": page_num + 1,
                            "bbox": block.get("bbox")
                        }
                    elif elem_type == "table":
                        table_data = self._extract_table(block, page)
                        if table_data:
                            enriched = self._enrich_table_semantic(table_data)
                            yield {
                                "type": "table",
                                **enriched,
                                "page": page_num + 1
                            }
                    else:
                        yield {
                            "type": "paragraph",
                            "text": text,
                            "page": page_num + 1,
                            "bbox": block.get("bbox")
                        }
                elif block["type"] == 1:
                    yield {
                        "type": "image",
                        "page": page_num + 1,
                        "bbox": block.get("bbox")
                    }

            yield {"type": "_page_marker", "page_num": page_num + 1, "total": total_pages}

        doc.close()

    def _enrich_table_semantic(self, table_data: Dict) -> Dict:
        """表格语义增强（与MinerU版本一致）"""
        caption = table_data.get('caption', '')
        headers = table_data.get('headers', [])
        rows = table_data.get('rows', [])

        summary_parts = []

        if caption and caption.strip():
            summary_parts.append(f"表格标题：{caption}")

        if headers:
            summary_parts.append(f"包含列：{', '.join(headers)}")

        if rows:
            summary_parts.append(f"共 {len(rows)} 行数据")

            numeric_values = []
            for row in rows:
                for cell in row:
                    numbers = re.findall(r'(\d+\.?\d*)\s*(?:元|美元|欧元|英镑|万|千|亿|%|公里|kg|kg|吨)?', str(cell))
                    if numbers:
                        numeric_values.extend(numbers)

            if numeric_values:
                unique_values = list(set(numeric_values))[:5]
                if unique_values:
                    summary_parts.append(f"包含数值：{', '.join(unique_values)}")

        table_data['semantic_summary'] = '；'.join(summary_parts) if summary_parts else caption
        table_data['embed_description'] = f"{caption}。{'，'.join(summary_parts[1:])}" if summary_parts else caption

        return table_data

    def _update_title_stack(self, text: str, level: int):
        """更新标题栈"""
        if self._title_refiner.should_reset_stack(text):
            self._title_stack = []
        else:
            while self._title_stack and self._title_stack[-1].get("level", 0) >= level:
                self._title_stack.pop()
        self._title_stack.append({"text": text, "level": level})

    def get_title_path(self) -> str:
        """获取当前标题路径"""
        path = " > ".join([t["text"] for t in self._title_stack])
        if len(path) > 900:
            truncated = path[:900]
            last_sep = truncated.rfind(' > ')
            if last_sep > 0:
                path = truncated[:last_sep] + ' > ...'
            else:
                path = truncated[:900] + '...'
        return path

    def _classify_element(self, text: str, block: Dict) -> str:
        """分类元素类型"""
        if "|" in text or "\t" in text:
            return "table"

        title_patterns = [
            r"^第[一二三四五六七八九十百千万]+章",
            r"^第[0-9一二三四五六七八九十百千万]+条",
            r"^【[^】]+】",
            r"^#{1,6}\s+",
            r"^[0-9]+\.\s+[A-Z]",
        ]
        for pattern in title_patterns:
            if re.match(pattern, text.strip()):
                return "title"

        if re.match(r"^(CHAPTER|Chapter|SECTION|Section|ARTICLE|Article)\s+", text.strip()):
            return "title"

        if block.get("lines"):
            font_size = block["lines"][0]["spans"][0].get("size", 0)
            if font_size > 14:
                return "title"

        return "paragraph"

    def _get_title_level(self, text: str, block: Dict) -> int:
        """获取标题层级"""
        if re.match(r"^第[一二三四五六七八九十百千万]+章", text.strip()):
            return 1
        if re.match(r"^第[0-9一二三四五六七八九十百千万]+条", text.strip()):
            return 2
        if re.match(r"^【[^】]+】", text.strip()):
            return 3
        return 1

    def _extract_table(self, block: Dict, page) -> Optional[Dict]:
        """提取表格数据"""
        try:
            text = "".join([span["text"] for line in block["lines"]
                            for span in line["spans"]])

            rows = [row.strip() for row in text.split("\n") if row.strip()]
            if len(rows) < 2:
                return None

            headers = []
            data_rows = []
            for i, row in enumerate(rows):
                cells = [cell.strip() for cell in row.split("|") if cell.strip()]
                if not cells:
                    cells = [cell.strip() for cell in row.split("\t") if cell.strip()]

                if i == 0:
                    headers = cells
                else:
                    data_rows.append(cells)

            if headers and data_rows:
                return {
                    "caption": f"表格_{block.get('bbox', [''])[0]}",
                    "headers": headers,
                    "rows": data_rows
                }
        except Exception:
            pass
        return None


# ── Streaming Index Builder ──────────────────────────────────────────────────

class StreamingIndexBuilder:
    """
    流式索引构建器 - 边解析边写入
    支持MinerU JSON和原生PDF解析
    优化版：增加章节级聚合切片策略 + 标题层级校正
    """

    def __init__(self, batch_size: int = BATCH_SIZE, use_mineru: bool = True):
        self.parser = None
        self.batch_size = batch_size
        self.use_mineru = use_mineru
        self.embeddings = DashScopeEmbeddings(
            model="text-embedding-v3",
            dashscope_api_key=ALIYUN_API_KEY,
        )

        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

        self.mysql_engine = create_engine(
            f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4",
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
            pool_recycle=3600
        )
        self.Session = sessionmaker(bind=self.mysql_engine)

        self._chunk_buffer: List[Dict] = []
        self._chroma_buffer: List[Dict] = []
        self._bm25_buffer: List[Dict] = []

        self._pending_parents: Dict[int, Dict] = {}
        self._child_counter = 0

        # 章节级聚合缓冲区
        self._section_buffer: List[Dict] = []
        self._section_title_path: str = ""
        self._section_texts: List[str] = []
        self._section_start_page: int = 1

        # 切片配置（可通过命令行调整）
        self.SECTION_MAX_TOKENS = 800
        self.CHUNK_SIZE = 400
        self.CHUNK_OVERLAP = 50

        self._init_collections()
        self._init_mysql_tables()

        self.progress = BuildProgress(doc_id="")

    def _init_collections(self):
        """初始化Chroma collections"""
        chroma_embedding_fn = DashScopeEmbeddingFunction(self.embeddings)

        for name in [CHILD_COLLECTION, PARENT_COLLECTION]:
            existing = [c.name for c in self.client.list_collections()]
            if name in existing:
                print(f"🔄 删除旧集合: {name} (维度不匹配)")
                self.client.delete_collection(name)

            self.client.create_collection(
                name=name,
                embedding_function=chroma_embedding_fn,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_dimension": 1024
                }
            )
            print(f"✅ 创建集合: {name} (维度: 1024, 使用 DashScope embeddings)")

    def _init_mysql_tables(self):
        with self.mysql_engine.connect() as conn:
            result = conn.execute(text("""
                SELECT COUNT(*) as table_exists
                FROM information_schema.TABLES 
                WHERE TABLE_SCHEMA = :database 
                  AND TABLE_NAME = 'doc_chunks'
            """), {"database": MYSQL_DATABASE})

            if result.scalar() > 0:
                return

            conn.execute(text("""
                CREATE TABLE doc_chunks (
                    id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    doc_id VARCHAR(64) NOT NULL,
                    chunk_type VARCHAR(64) NOT NULL,
                    content TEXT NOT NULL,
                    embed_text TEXT NOT NULL,
                    sparse_text TEXT NOT NULL,
                    title_path VARCHAR(1024),
                    parent_id BIGINT,
                    chunk_level TINYINT DEFAULT 0,
                    vector_id VARCHAR(64),
                    collection_name VARCHAR(64),
                    table_caption VARCHAR(255),
                    row_index INT,
                    col_map JSON,
                    page_num INT,
                    section VARCHAR(64),
                    token_count INT,
                    quality_tag ENUM('high', 'medium', 'low', 'fallback') DEFAULT 'high',
                    status TINYINT DEFAULT 1,
                    error_msg TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    INDEX idx_doc_id (doc_id),
                    INDEX idx_parent (parent_id),
                    INDEX idx_vector (vector_id),
                    INDEX idx_status (status),
                    INDEX idx_section (section),
                    FULLTEXT INDEX idx_sparse (sparse_text) WITH PARSER ngram
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """))
            conn.commit()

    def _clean_for_sparse(self, text: str) -> str:
        cleaned = re.sub(r'[#*\[\]()\-_>|]', ' ', text)
        cleaned = re.sub(r'\s+', ' ', cleaned)
        cleaned = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5\s]', '', cleaned)
        return cleaned.strip()

    def _infer_section(self, text: str) -> str:
        patterns = {
            "refund": r"退款|退货|退还|refund",
            "shipping": r"配送|运费|快递|shipping|delivery",
            "privacy": r"隐私|个人信息|数据|privacy",
            "payment": r"支付|付款|结算|payment",
            "warranty": r"保修|质保|warranty",
            "confidential": r"保密|机密|confidential",
        }
        for label, pattern in patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return label
        return "general"

    def _count_tokens(self, text: str) -> int:
        try:
            tokenizer = tiktoken.get_encoding("cl100k_base")
            return len(tokenizer.encode(text))
        except:
            return len(text) // 4

    def _simple_split_enhanced(self, text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
        """
        增强版文本分块，支持中文和英文多种分隔符
        """
        if chunk_size is None:
            chunk_size = self.CHUNK_SIZE
        if overlap is None:
            overlap = self.CHUNK_OVERLAP

        if len(text) <= chunk_size:
            return [text]

        separators = [
            '\n\n',
            '\n',
            '。',
            '．',
            '. ',
            '.',
            '！',
            '!',
            '？',
            '?',
            '；',
            ';',
            '，',
            ', ',
            ',',
            ' ',
            '',
        ]

        text_splitter = RecursiveCharacterTextSplitter(
            separators=separators,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
        )

        return text_splitter.split_text(text)

    def _flush_section_buffer(self, doc_id: str) -> List[Dict]:
        """
        将章节缓冲区的内容聚合为一个 Parent Chunk，并切分为 Child Chunks
        """
        if not self._section_texts:
            return []

        full_text = '\n'.join(self._section_texts)
        if not full_text.strip():
            return []

        chunks = []
        title_path = self._section_title_path
        page_num = self._section_start_page

        # ---- 1. 创建 Parent Chunk (章节级) ----
        # 使用表格语义增强的 embed_text
        parent_embed = self._generate_section_embed(title_path, full_text)
        parent_sparse = self._clean_for_sparse(full_text[:500])

        parent_chunk = {
            "chunk_type": "section",
            "content": full_text,
            "embed_text": parent_embed,
            "sparse_text": parent_sparse,
            "title_path": title_path,
            "parent_id": None,
            "chunk_level": 0,
            "page_num": page_num,
            "section": self._infer_section(full_text),
            "token_count": self._count_tokens(full_text),
            "quality_tag": "high" if title_path else "medium",
            "doc_id": doc_id,
            "table_caption": None,
            "row_index": None,
            "col_map": None,
            "collection_name": PARENT_COLLECTION,
        }
        chunks.append(parent_chunk)

        # ---- 2. 如果章节内容超过阈值，切分为 Child Chunks ----
        if len(full_text) > self.CHUNK_SIZE:
            child_texts = self._simple_split_enhanced(full_text)

            for j, child_text in enumerate(child_texts):
                if not child_text.strip():
                    continue

                child_embed = f"{title_path}：{child_text}" if title_path else child_text
                child_sparse = self._clean_for_sparse(child_text)

                child_chunk = {
                    "chunk_type": "section_fragment",
                    "content": child_text,
                    "embed_text": child_embed,
                    "sparse_text": child_sparse,
                    "title_path": title_path,
                    "parent_id": None,
                    "chunk_level": 1,
                    "page_num": page_num,
                    "section": self._infer_section(child_text),
                    "token_count": self._count_tokens(child_text),
                    "quality_tag": "high" if title_path else "medium",
                    "doc_id": doc_id,
                    "table_caption": None,
                    "row_index": j,
                    "col_map": None,
                    "collection_name": CHILD_COLLECTION,
                }
                chunks.append(child_chunk)

        self._section_texts = []
        self._section_title_path = ""
        self._section_start_page = 1

        return chunks

    def _generate_section_embed(self, title_path: str, text: str) -> str:
        """
        生成章节的 embed_text
        如果有标题路径，使用标题路径 + 内容摘要
        """
        if title_path:
            # 取前 300 字符作为摘要
            summary = text[:300] + "..." if len(text) > 300 else text
            return f"{title_path}：{summary}"
        else:
            return text[:500] if len(text) > 500 else text

    def _process_element_with_section_agg(self, elem: Dict, doc_id: str, title_path: str) -> List[Dict]:
        """
        增强版元素处理：先按章节聚合，再统一切片
        """
        elem_type = elem.get("type", "paragraph")
        page_num = elem.get("page", 1)
        text = elem.get("text", "")

        # ---- 处理标题：先 flush 当前章节，再更新标题 ----
        if elem_type == "title":
            flush_chunks = []
            if self._section_texts:
                flush_chunks = self._flush_section_buffer(doc_id)

            self._section_title_path = title_path
            self._section_start_page = page_num

            if text.strip():
                self._section_texts.append(f"## {text}")

            return flush_chunks

        # ---- 处理表格：特殊处理，使用语义增强 ----
        if elem_type == "table":
            # 表格单独处理，不加入章节聚合
            table_chunks = self._process_table(elem, title_path, doc_id, page_num)
            # 表格的语义摘要也加入章节缓冲区
            caption = elem.get("caption", "表格")
            semantic_summary = elem.get("semantic_summary", caption)
            if semantic_summary:
                self._section_texts.append(f"[表格：{semantic_summary}]")
                self._section_start_page = min(self._section_start_page, page_num)
            return table_chunks

        # ---- 处理普通文本元素 ----
        if elem_type in ["paragraph", "list_item", "code", "algorithm", "equation"]:
            if not text.strip():
                return []

            self._section_texts.append(text)
            self._section_start_page = min(self._section_start_page, page_num)

            total_len = sum(len(t) for t in self._section_texts)
            if total_len > self.SECTION_MAX_TOKENS * 4:
                return self._flush_section_buffer(doc_id)

            return []

        # ---- 处理图片 ----
        if elem_type == "image":
            caption = elem.get("caption", "")
            if caption:
                self._section_texts.append(f"[图片：{caption}]")
            else:
                self._section_texts.append("[图片]")
            self._section_start_page = min(self._section_start_page, page_num)
            return []

        if text.strip():
            self._section_texts.append(text)
            self._section_start_page = min(self._section_start_page, page_num)

        return []

    def _process_element(self, elem: Dict, doc_id: str, title_path: str) -> List[Dict]:
        """元素处理入口"""
        return self._process_element_with_section_agg(elem, doc_id, title_path)

    def _process_table(self, table_elem: Dict, title_path: str,
                       doc_id: str, page_num: int) -> List[Dict]:
        """
        处理表格（增强版：使用语义摘要作为 embed_text）
        """
        chunks = []
        caption = table_elem.get("caption", "表格")
        headers = table_elem.get("headers", [])
        rows = table_elem.get("rows", [])
        html = table_elem.get("html", "")
        semantic_summary = table_elem.get("semantic_summary", caption)
        embed_description = table_elem.get("embed_description", caption)

        if not rows and not html:
            return chunks

        if html:
            table_content = f"{caption}\n{html}"
        else:
            table_markdown = f"| {' | '.join(headers)} |\n"
            table_markdown += f"| {' | '.join(['---'] * len(headers))} |\n"
            for row in rows:
                while len(row) < len(headers):
                    row.append("")
                table_markdown += f"| {' | '.join(row[:len(headers)])} |\n"
            table_content = f"{caption}\n{table_markdown}"

        # 使用语义增强的 embed_text
        table_embed = f"{title_path}：{embed_description}" if title_path else embed_description
        table_sparse = self._clean_for_sparse(f"{caption} {' '.join(headers)} {semantic_summary}")

        chunks.append({
            "chunk_type": "table",
            "content": table_content,
            "embed_text": table_embed,
            "sparse_text": table_sparse,
            "title_path": title_path,
            "parent_id": None,
            "chunk_level": 0,
            "page_num": page_num,
            "section": self._infer_section(caption),
            "token_count": self._count_tokens(table_content),
            "quality_tag": "high",
            "doc_id": doc_id,
            "table_caption": caption,
            "row_index": None,
            "col_map": {"headers": headers, "semantic_summary": semantic_summary} if headers else {
                "semantic_summary": semantic_summary},
            "collection_name": PARENT_COLLECTION,
        })

        if rows and headers:
            for idx, row in enumerate(rows):
                row_dict = {}
                for i, header in enumerate(headers):
                    if i < len(row):
                        row_dict[header] = row[i]
                    else:
                        row_dict[header] = ""

                row_text = "，".join([f"{k}: {v}" for k, v in row_dict.items() if v])
                if row_text:
                    row_content = f"{caption} 第{idx + 1}行：{row_text}"
                    row_embed = f"{title_path} > {caption}：{row_text}"
                    row_sparse = self._clean_for_sparse(f"{caption} {row_text}")

                    chunks.append({
                        "chunk_type": "table_row",
                        "content": row_content,
                        "embed_text": row_embed,
                        "sparse_text": row_sparse,
                        "title_path": title_path,
                        "parent_id": None,
                        "chunk_level": 1,
                        "page_num": page_num,
                        "section": self._infer_section(caption),
                        "token_count": self._count_tokens(row_text),
                        "quality_tag": "high",
                        "doc_id": doc_id,
                        "table_caption": caption,
                        "row_index": idx,
                        "col_map": row_dict,
                        "collection_name": CHILD_COLLECTION,
                    })

        return chunks

    def _assign_parent_ids(self, chunks: List[Dict], parent_counter: int) -> Tuple[List[Dict], int]:
        """为chunks分配parent_id"""
        parent_indices = [i for i, c in enumerate(chunks) if c.get("chunk_level") == 0]

        for i, chunk in enumerate(chunks):
            if chunk.get("chunk_level") == 0:
                parent_counter += 1
                chunk["parent_id"] = parent_counter
                self._pending_parents[parent_counter] = chunk
            else:
                nearest_parent_idx = max([idx for idx in parent_indices if idx < i], default=-1)
                if nearest_parent_idx >= 0:
                    chunk["parent_id"] = chunks[nearest_parent_idx].get("parent_id")

        return chunks, parent_counter

    def _flush_buffers(self, doc_id: str, force: bool = False):
        """写入缓冲区"""
        if not self._chunk_buffer:
            return

        chunks_to_write = self._chunk_buffer.copy()
        self._chunk_buffer.clear()

        parents = [c for c in chunks_to_write if c.get("chunk_level") == 0]
        children = [c for c in chunks_to_write if c.get("chunk_level") == 1]

        if not parents and not children:
            return

        if parents:
            self._write_to_chroma_batch(parents, PARENT_COLLECTION)
            self.progress.parent_count += len(parents)

        if children:
            self._write_to_chroma_batch(children, CHILD_COLLECTION)
            self.progress.child_count += len(children)

        self._write_to_mysql_batch(chunks_to_write)
        self.progress.mysql_written += len(chunks_to_write)

        self._bm25_buffer.extend(children)

        self.progress.update(len(chunks_to_write))

        if self.progress.total_chunks % 100 == 0:
            print(f"  {self.progress.summary()}")

    def _write_to_chroma_batch(self, chunks: List[Dict], collection_name: str):
        """写入Chroma"""
        if not chunks:
            return

        collection = self.client.get_or_create_collection(collection_name)

        documents = []
        metadatas = []
        ids = []

        for chunk in chunks:
            documents.append(chunk["embed_text"])

            metadata = {
                "chunk_type": chunk["chunk_type"],
                "title_path": chunk.get("title_path", ""),
                "parent_id": chunk.get("parent_id"),
                "chunk_level": chunk.get("chunk_level", 0),
                "page_num": chunk.get("page_num", 1),
                "section": chunk.get("section", "general"),
                "quality_tag": chunk.get("quality_tag", "high"),
                "doc_id": chunk.get("doc_id", ""),
            }
            metadatas.append(metadata)

            vector_id = hashlib.md5(
                f"{chunk['content'][:50]}_{chunk.get('title_path', '')}_{len(ids)}".encode()
            ).hexdigest()
            ids.append(vector_id)
            chunk["vector_id"] = vector_id

        embeddings = self.embeddings.embed_documents(documents)

        collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

        self.progress.chroma_written += len(chunks)

    def _write_to_mysql_batch(self, chunks: List[Dict]):
        """写入MySQL"""
        session = self.Session()
        try:
            for chunk in chunks:
                col_map = chunk.get("col_map")
                if col_map and not isinstance(col_map, str):
                    col_map = json.dumps(col_map, ensure_ascii=False)

                insert_stmt = insert(DocChunk).values({
                    "doc_id": chunk.get("doc_id", ""),
                    "chunk_type": chunk.get("chunk_type", ""),
                    "content": chunk.get("content", ""),
                    "embed_text": chunk.get("embed_text", ""),
                    "sparse_text": chunk.get("sparse_text", ""),
                    "title_path": chunk.get("title_path", ""),
                    "parent_id": chunk.get("parent_id"),
                    "chunk_level": chunk.get("chunk_level", 0),
                    "vector_id": chunk.get("vector_id", ""),
                    "collection_name": chunk.get("collection_name", ""),
                    "table_caption": chunk.get("table_caption"),
                    "row_index": chunk.get("row_index"),
                    "col_map": col_map,
                    "page_num": chunk.get("page_num", 1),
                    "section": chunk.get("section", "general"),
                    "token_count": chunk.get("token_count", 0),
                    "quality_tag": chunk.get("quality_tag", "high"),
                    "status": 1,
                })

                update_stmt = insert_stmt.on_duplicate_key_update(
                    content=insert_stmt.inserted.content,
                    embed_text=insert_stmt.inserted.embed_text,
                    sparse_text=insert_stmt.inserted.sparse_text,
                    updated_at=datetime.now()
                )
                session.execute(update_stmt)

            session.commit()
        except Exception as e:
            session.rollback()
            print(f"MySQL写入失败: {e}")
            raise
        finally:
            session.close()

    def _finalize_bm25(self):
        """构建BM25索引"""
        if not self._bm25_buffer:
            return

        print(f"\n📊 构建BM25索引，共 {len(self._bm25_buffer)} 个child块...")

        tokenized = [c["sparse_text"].lower().split() for c in self._bm25_buffer]
        bm25 = BM25Okapi(tokenized)

        os.makedirs(os.path.dirname(BM25_INDEX_PATH) or ".", exist_ok=True)
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump({
                "version": "2.1.0",
                "bm25": bm25,
                "corpus": self._bm25_buffer,
                "metadata": {
                    "created_at": datetime.now().isoformat(),
                    "num_docs": len(self._bm25_buffer),
                    "embedding_model": "text-embedding-v3",
                    "builder": "streaming_optimized"
                }
            }, f)
        print(f"✅ BM25索引已保存: {BM25_INDEX_PATH}")

    def build_index_streaming(self, pdf_path: str, doc_id: Optional[str] = None,
                              mineru_json_path: Optional[str] = None):
        """
        ★★★ 流式构建索引 - 主入口 ★★★
        支持MinerU JSON或原生PDF解析
        """
        if doc_id is None:
            doc_id = hashlib.md5(pdf_path.encode()).hexdigest()[:16]

        self.progress.doc_id = doc_id

        if self.use_mineru and mineru_json_path:
            print(f"🚀 使用MinerU解析: {mineru_json_path}")
            self.parser = MinerUStreamingParser(mineru_json_path).load_content_list()
        else:
            print(f"🚀 使用内置PDF解析器: {pdf_path}")
            self.parser = StreamingPDFParser()

        print(f"📄 文档ID: {doc_id}")
        print(f"📦 批次大小: {self.batch_size}")
        print(f"📐 章节聚合阈值: {self.SECTION_MAX_TOKENS} tokens")
        print(f"📐 切片大小: {self.CHUNK_SIZE} 字符, 重叠: {self.CHUNK_OVERLAP} 字符")
        print(f"🔧 优化: 标题层级校正 + 噪声过滤 + 表格语义增强")
        print("-" * 60)

        parent_counter = 0
        page_counter = 0
        total_pages = 0

        for elem in self.parser.parse_stream(pdf_path):
            if elem.get("type") == "_page_marker":
                page_counter += 1
                total_pages = elem.get("total", 0)
                self.progress.processed_pages = page_counter
                continue

            title_path = self.parser.get_title_path()
            chunks = self._process_element(elem, doc_id, title_path)

            if not chunks:
                continue

            chunks, parent_counter = self._assign_parent_ids(chunks, parent_counter)
            self._chunk_buffer.extend(chunks)

            if len(self._chunk_buffer) >= self.batch_size:
                self._flush_buffers(doc_id)

        # 最后 flush 剩余的章节内容
        final_chunks = self._flush_section_buffer(doc_id)
        if final_chunks:
            final_chunks, parent_counter = self._assign_parent_ids(final_chunks, parent_counter)
            self._chunk_buffer.extend(final_chunks)

        if self._chunk_buffer:
            self._flush_buffers(doc_id, force=True)

        self._finalize_bm25()
        self._print_collection_info()

        elapsed = time.time() - self.progress.start_time
        print("-" * 60)
        print(f"✅ 流式构建完成！")
        print(f"  📄 文档ID: {doc_id}")
        print(f"  📄 总页数: {total_pages}")
        print(f"  📊 总切片: {self.progress.total_chunks}")
        print(f"  ├─ Parent块: {self.progress.parent_count}")
        print(f"  ├─ Child块: {self.progress.child_count}")
        print(f"  ├─ Chroma写入: {self.progress.chroma_written}")
        print(f"  └─ MySQL写入: {self.progress.mysql_written}")
        print(f"  ⏱️  总耗时: {elapsed:.2f}s")
        print(f"  ⚡ 平均速率: {self.progress.total_chunks / elapsed:.1f} chunks/s")

        return {
            "doc_id": doc_id,
            "total_pages": total_pages,
            "total_chunks": self.progress.total_chunks,
            "parent_count": self.progress.parent_count,
            "child_count": self.progress.child_count,
            "elapsed": elapsed,
            "rate": self.progress.total_chunks / elapsed
        }

    def _print_collection_info(self):
        """Print collection info after build."""
        print("\n📋 Collection Info:")
        for name in [CHILD_COLLECTION, PARENT_COLLECTION]:
            collection = self.client.get_collection(name)
            count = collection.count()
            metadata = collection.metadata
            peek = collection.peek(limit=1)

            embeddings = peek.get("embeddings")
            if embeddings is not None and len(embeddings) > 0 and embeddings[0] is not None:
                dim = len(embeddings[0])
            else:
                dim = "N/A"

            print(f"  [{name}] count={count}, dim={dim}, metadata={metadata}")


# ── Health Check ──────────────────────────────────────────────────────────

class HealthChecker:
    """健康对账工具"""

    def __init__(self):
        self.mysql_engine = create_engine(
            f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}?charset=utf8mb4"
        )
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    def check(self):
        print("🔍 开始健康对账...")
        with self.mysql_engine.connect() as conn:
            missing = conn.execute(text("""
                SELECT id, doc_id, content[:50] as content_preview, vector_id
                FROM doc_chunks 
                WHERE status = 1 
                  AND (vector_id IS NULL OR vector_id = '')
                LIMIT 100
            """)).fetchall()

            if missing:
                print(f"⚠️ 发现 {len(missing)} 条记录缺少向量ID")
                for row in missing:
                    print(f"  - ID: {row.id}, 文档: {row.doc_id}, 预览: {row.content_preview}...")
            else:
                print("✅ 所有记录都有向量ID")

            total = conn.execute(text("SELECT COUNT(*) FROM doc_chunks WHERE status=1")).scalar()
            vector_null = conn.execute(
                text("SELECT COUNT(*) FROM doc_chunks WHERE status=1 AND (vector_id IS NULL OR vector_id = '')")
            ).scalar()

            print(f"\n📊 统计:")
            print(f"  - 总记录数: {total}")
            print(f"  - 缺少向量ID: {vector_null}")
            print(f"  - 健康率: {(total - vector_null) / total * 100:.2f}%" if total > 0 else "  - 无数据")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Streaming RAG Index Builder with MinerU Support (Optimized)")
    parser.add_argument("--pdf", type=str, default=DEFAULT_PDF_PATH,
                        help="PDF文件路径")
    parser.add_argument("--mineru-json", type=str, default=DEFAULT_MINERU_JSON,
                        help="MinerU输出的content_list.json路径")
    parser.add_argument("--use-mineru", action="store_true", default=True,
                        help="使用MinerU解析")
    parser.add_argument("--no-mineru", action="store_true",
                        help="不使用MinerU，使用内置PDF解析器")
    parser.add_argument("--reset", action="store_true",
                        help="重置数据库和向量库")
    parser.add_argument("--health-check", action="store_true",
                        help="执行健康对账")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="批次大小，影响内存占用")
    parser.add_argument("--section-max-tokens", type=int, default=800,
                        help="章节聚合阈值（token数），超过后触发切片")
    parser.add_argument("--chunk-size", type=int, default=400,
                        help="子块大小（字符数）")
    parser.add_argument("--chunk-overlap", type=int, default=50,
                        help="子块重叠（字符数）")
    args = parser.parse_args()

    if args.health_check:
        checker = HealthChecker()
        checker.check()
        return

    use_mineru = args.use_mineru and not args.no_mineru
    mineru_json = args.mineru_json if use_mineru else None

    if use_mineru and not os.path.exists(mineru_json):
        print(f"⚠️ MinerU JSON文件不存在: {mineru_json}")
        print("尝试使用其他格式...")
        base_path = mineru_json.replace('_content_list.json', '')
        alternatives = [
            f"{base_path}_content_list_v2.json",
            f"{base_path}_model.json",
        ]
        for alt in alternatives:
            if os.path.exists(alt):
                mineru_json = alt
                print(f"✅ 找到替代文件: {mineru_json}")
                break
        else:
            print("❌ 未找到任何MinerU JSON文件，回退到内置解析器")
            use_mineru = False
            mineru_json = None

    builder = StreamingIndexBuilder(batch_size=args.batch_size, use_mineru=use_mineru)

    builder.SECTION_MAX_TOKENS = args.section_max_tokens
    builder.CHUNK_SIZE = args.chunk_size
    builder.CHUNK_OVERLAP = args.chunk_overlap

    if args.reset:
        print("🔄 重置模式: 清理现有数据...")
        for name in [CHILD_COLLECTION, PARENT_COLLECTION]:
            existing = [c.name for c in builder.client.list_collections()]
            if name in existing:
                builder.client.delete_collection(name)
        with builder.mysql_engine.connect() as conn:
            conn.execute(text("TRUNCATE TABLE doc_chunks"))
            conn.commit()
        print("✅ 数据已清理")

    builder.build_index_streaming(
        pdf_path=args.pdf,
        mineru_json_path=mineru_json if use_mineru else None
    )


if __name__ == "__main__":
    main()