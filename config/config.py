

import os
from dotenv import load_dotenv
load_dotenv()

class Config:
    """统一的配置类，集中管理所有常量"""
    # 日志持久化存储
    LOG_FILE = "logfile/app.log"
    if not os.path.exists(os.path.dirname(LOG_FILE)):
        os.makedirs(os.path.dirname(LOG_FILE))
    MAX_BYTES = 5*1024*1024
    BACKUP_COUNT = 3

    # PostgreSQL数据库配置参数
    DB_URI = os.getenv("DB_URI", "postgresql://root:root@localhost:5432/postgres?sslmode=disable")
    MIN_SIZE = 5
    MAX_SIZE = 10

    # Redis数据库配置参数
    REDIS_HOST = "localhost"
    REDIS_PORT = 6379
    REDIS_DB = 0
    SESSION_TIMEOUT = 300
    TTL = 3600

    # openai:调用gpt模型,qwen:调用阿里通义千问大模型,oneapi:调用oneapi方案支持的模型,ollama:调用本地开源大模型
    LLM_TYPE = "qwen"

    # API服务地址和端口
    HOST = "0.0.0.0"
    PORT = 8001

    # Agent runtime timeout (seconds)
    AGENT_TOTAL_TIMEOUT = float(os.getenv("AGENT_TOTAL_TIMEOUT", "1000.0"))

    MYSQL_HOST = "localhost"
    MYSQL_PORT = 3306
    MYSQL_USER = "root"
    MYSQL_PASSWORD = "root"
    MYSQL_DB = "MyFirstDatabase"

    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "")
    BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", os.path.join(CHROMA_PERSIST_DIR, "bm25_index.pkl"))

    JAVA_API_BASE = "http://localhost:8080/api"  # replace with Config.JAVA_API_BASE
    JAVA_API_TOKEN = "Bearer <your-token>"  # replace with Config.JAVA_API_TOKEN

    MINERU_TOKEN = os.getenv("MINERU_TOKEN", "")

    DEFAULT_PDF_PATH = os.getenv("DEFAULT_PDF_PATH", "")
    DEFAULT_MINERU_JSON = os.getenv("DEFAULT_MINERU_JSON", "")