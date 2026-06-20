import sys
#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ============================================================
# ⚠️ 必须在所有其他导入之前设置这些环境变量
# 包括 FlagEmbedding、transformers、huggingface_hub 等
# ============================================================
import os
import sys

# 强制离线模式 - 阻止任何 HuggingFace 网络请求
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

# 使用镜像源（如果网络不好）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 禁用遥测和警告
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

print("=" * 60)
print(f"✅ HF_HUB_OFFLINE: {os.environ.get('HF_HUB_OFFLINE')}")
print(f"✅ TRANSFORMERS_OFFLINE: {os.environ.get('TRANSFORMERS_OFFLINE')}")
print(f"✅ HF_ENDPOINT: {os.environ.get('HF_ENDPOINT')}")
print("=" * 60)
import asyncio
import logging
import json
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from fastapi import BackgroundTasks
import aiomysql
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import AsyncPostgresStore
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from routers.agent import create_customer_service_graph
from config.config import Config
from models.schemas import AgentResponse, ChatRequest, HumanSessionClosedRequest
from harness import init_tool_harness, ToolStatus, AgentHarness, set_service_info
from routers.agent.human_history_sync import HumanHistorySync
from routers.intent_analyzer import IntentAnalyzer
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
from config.llm_loader import llm_config_loader
from gateway.scene_aware_gateway import SceneAwareGateway
from tools.api_tools import call_order_api
from utils.logger import configure_logging, get_trace_id
from utils.redis_utils import RedisSessionManager
from tools.api_tools import call_brands_api
from tools.api_tools import call_categories_api
from utils.logger import TraceIdMiddleware
from utils.policy_new_retriever import PolicyNewRetriever
from langchain_core.messages import BaseMessage

import os
from dotenv import load_dotenv
load_dotenv()


# Add these lines at the very top, before FastAPI/LangChain imports
os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "my-agent")

# Debug: print to confirm values are loaded
print("LANGSMITH_API_KEY:", os.getenv("LANGSMITH_API_KEY"))
print("LANGSMITH_TRACING:", os.getenv("LANGSMITH_TRACING"))
print("LANGSMITH_PROJECT:", os.getenv("LANGSMITH_PROJECT"))


# ── Environment ────────────────────────────────────────────────────────────
AliYunKey            = os.getenv("ALIYUN_API_KEY")
ALIYUN_BASE_URL      = os.getenv("ALIYUN_BASE_URL")
ALIYUN_CHAT_MODEL    = os.getenv("ALIYUN_CHAT_MODEL")
ALIYUN_EMBEDDING_MODEL = os.getenv("ALIYUN_EMBEDDING_MODEL")


# ── Logger ─────────────────────────────────────────────────────────────────
# ✅ Replace with
configure_logging(
    log_file=Config.LOG_FILE,
    max_bytes=Config.MAX_BYTES,
    backup_count=Config.BACKUP_COUNT,
)
logger = logging.getLogger(__name__)



# ── Message trimming hook (unchanged from your original) ──────────────────
def trimmed_messages_hook(state):
    trimmed = trim_messages(
        messages=state["messages"],
        max_tokens=20,
        strategy="last",
        token_counter=len,
        start_on="human",
        allow_partial=False,
    )
    return {"llm_input_messages": trimmed}

# ── Lifespan ───────────────────────────────────────────────────────────────
# ── Lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        # Tool harness
        tool_harness = init_tool_harness(default_timeout=3.0)
        tool_harness.register("product", failure_threshold=3, recovery_timeout=60.0)
        tool_harness.register("brands", failure_threshold=3, recovery_timeout=60.0)
        tool_harness.register("categories", failure_threshold=3, recovery_timeout=60.0)
        tool_harness.register("order", failure_threshold=3, recovery_timeout=60.0)
        tool_harness.register("policy", failure_threshold=3, recovery_timeout=60.0)
        tool_harness.register("human_escalation", failure_threshold=3, recovery_timeout=60.0)
        set_service_info(version="1.0.0")
        logger.info("Tool harness initialized")

        # 根据配置文件创建不同场景的LLM网关
        chat_gateway = SceneAwareGateway(
            scene_name="chat",
            scene_config=llm_config_loader.get_profile("chat")
        )

        extraction_gateway = SceneAwareGateway(
            scene_name="extraction",
            scene_config=llm_config_loader.get_profile("extraction")
        )

        intent_gateway = SceneAwareGateway(
            scene_name="intent",
            scene_config=llm_config_loader.get_profile("intent")
        )

        common_gateway = SceneAwareGateway(
            scene_name="common",
            scene_config=llm_config_loader.get_profile("common")
        )

        # Redis
        app.state.session_manager = RedisSessionManager(
            Config.REDIS_HOST, Config.REDIS_PORT, Config.REDIS_DB, Config.SESSION_TIMEOUT
        )
        logger.info("Redis initialized")

        # MySQL (使用aiomysql)
        app.state.mysql_pool = await aiomysql.create_pool(
            host=Config.MYSQL_HOST,
            port=Config.MYSQL_PORT,
            user=Config.MYSQL_USER,
            password=Config.MYSQL_PASSWORD,
            db=Config.MYSQL_DB,
            minsize=1,
            maxsize=10,
            autocommit=True,
        )
        logger.info("MySQL pool initialized")

        # ★★★ 新增：创建SQLAlchemy引擎和Session（用于Retriever） ★★★
        # 注意：这里使用同步引擎，因为PolicyRetriever是同步的
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        mysql_engine = create_engine(
            f"mysql+pymysql://{Config.MYSQL_USER}:{Config.MYSQL_PASSWORD}@"
            f"{Config.MYSQL_HOST}:{Config.MYSQL_PORT}/{Config.MYSQL_DB}?charset=utf8mb4",
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,  # ★★★ 连接健康检查 ★★★
            pool_recycle=3600,  # ★★★ 1小时回收连接 ★★★
        )
        Session = sessionmaker(bind=mysql_engine)
        logger.info("SQLAlchemy engine for retriever initialized")

        # LLM instances
        llm_chat = ChatOpenAI(
            base_url=ALIYUN_BASE_URL, api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL, temperature=0, timeout=10, max_retries=1,
        )
        llm_extraction = ChatOpenAI(
            base_url=ALIYUN_BASE_URL, api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL, temperature=0, timeout=10, max_retries=1,
        )
        llm_intent = ChatOpenAI(
            base_url=ALIYUN_BASE_URL, api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL, temperature=0, timeout=10, max_retries=1,
        )
        logger.info("LLM models initialized")

        app.state.intent_analyzer = IntentAnalyzer(llm_intent)

        # ── Embeddings ────────────────────────────────────────────────────
        embeddings = DashScopeEmbeddings(
            model="text-embedding-v3",
            dashscope_api_key=AliYunKey,
        )

        # ── ChromaDB — connect only, never build ──────────────────────────
        chroma_client = chromadb.PersistentClient(path=Config.CHROMA_PERSIST_DIR)

        existing_collections = [col.name for col in chroma_client.list_collections()]
        required = {"policy_child", "policy_parent"}
        missing = required - set(existing_collections)
        if missing:
            raise RuntimeError(
                f"Missing Chroma collections: {missing}. "
                f"Run 'python scripts/build_index.py' before starting the service."
            )

        child_store = Chroma(
            collection_name="policy_child",
            embedding_function=embeddings,
            client=chroma_client,
        )
        parent_store = Chroma(
            collection_name="policy_parent",
            embedding_function=embeddings,
            client=chroma_client,
        )

        """Print collection info after build."""

        # ── ★★★ Policy Retriever 初始化（增强版） ★★★ ──────────────────
        logger.info("Loading Policy Retriever with MySQL support...")

        # 加载BM25索引
        if os.path.exists(Config.BM25_INDEX_PATH):
            # ★★★ 使用增强版的from_persisted方法 ★★★
            app.state.policy_retriever = PolicyNewRetriever.from_persisted(
                child_store=child_store,
                parent_store=parent_store,
                bm25_path=Config.BM25_INDEX_PATH,
                mysql_engine=mysql_engine,  # ★★★ 传入MySQL引擎 ★★★
                Session=Session,  # ★★★ 传入Session类 ★★★
                k_children=20,
                k_final=3,
                use_reranker=True,  # ★★★ 启用Reranker ★★★
                enable_health_check=True,  # ★★★ 启用健康检查 ★★★
            )
            logger.info(f"✅ Policy Retriever loaded from BM25: {Config.BM25_INDEX_PATH}")
        else:
            # ★★★ 降级：从Chroma构建BM25 ★★★
            logger.warning("BM25 index not found, building from Chroma...")
            raw = child_store.get()
            corpus_docs = [
                Document(page_content=text, metadata=meta)
                for text, meta in zip(raw["documents"], raw["metadatas"])
            ]

            # 使用新的 retriever
            app.state.policy_retriever = PolicyNewRetriever(
                child_store=child_store,
                parent_store=parent_store,
                corpus_docs=corpus_docs,
                mysql_engine=mysql_engine,  # ★★★ 传入MySQL引擎 ★★★
                Session=Session,  # ★★★ 传入Session类 ★★★
                k_children=20,
                k_final=3,
                use_reranker=True,
                enable_health_check=True,
            )
            logger.info(f"✅ Policy Retriever built from Chroma: {len(corpus_docs)} child chunks")

        # ★★★ 可选：记录检索器状态 ★★★
        retriever_stats = app.state.policy_retriever.get_stats()
        logger.info(f"Retriever stats: {retriever_stats}")

        # ── Checkpointer & Store (PostgreSQL) ────────────────────────────
        async with AsyncConnectionPool(
                conninfo=Config.DB_URI,
                min_size=Config.MIN_SIZE,
                max_size=Config.MAX_SIZE,
                kwargs={"autocommit": True, "prepare_threshold": 0},
        ) as pool:
            app.state.checkpointer = AsyncPostgresSaver(pool)
            await app.state.checkpointer.setup()
            logger.info("Checkpointer initialized")

            app.state.store = AsyncPostgresStore(pool)
            await app.state.store.setup()
            logger.info("Store initialized")

            # ── Agent Graph ───────────────────────────────────────────────
            app.state.agent_graph = create_customer_service_graph(
                chat_gateway,
                intent_gateway,
                app.state.checkpointer,
                app.state.policy_retriever,  # ★★★ 现在支持MySQL的retriever ★★★
                app.state.session_manager,
            )

            app.state.agent_harness = AgentHarness(
                app.state.agent_graph,
                config={"total_timeout": Config.AGENT_TOTAL_TIMEOUT},
            )
            logger.info("Agent harness initialized")

            app.state.history_sync = HumanHistorySync(
                app.state.checkpointer,
                llm_extraction,
                app.state.agent_graph
            )
            logger.info("Service ready")

            yield

    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        raise RuntimeError(f"Service init failed: {e}")

    finally:
        # ★★★ 清理资源 ★★★
        if hasattr(app.state, 'mysql_pool'):
            app.state.mysql_pool.close()
            await app.state.mysql_pool.wait_closed()
            logger.info("MySQL pool (aiomysql) closed")

        # ★★★ 关闭SQLAlchemy引擎 ★★★
        if 'mysql_engine' in locals():
            mysql_engine.dispose()
            logger.info("SQLAlchemy engine disposed")

        if hasattr(app.state, 'session_manager'):
            await app.state.session_manager.close()
            logger.info("Session manager closed")

        if 'pool' in locals():
            await pool.close()
            logger.info("PostgreSQL pool closed")

        logger.info("Service shut down cleanly")

# ── FastAPI app ────────────────────────────────────────────────────────────
app = FastAPI(
    title="Agent智能体后端API接口服务",
    description="基于LangGraph提供AI Agent服务 — 多意图路由版",
    lifespan=lifespan,
)
app.add_middleware(TraceIdMiddleware)

# ── Helper: load conversation history from checkpointer ───────────────────
async def _load_history(thread_id: str, checkpointer) -> List[Dict[str, Any]]:
    """
    Pull the last saved state for this thread and extract messages as plain dicts.
    Returns an empty list if the thread is new.
    """
    try:
        state = await checkpointer.aget({"configurable": {"thread_id": thread_id}})
        if state and state.values and "messages" in state.values:
            msgs = state.values["messages"]
            history = []
            for m in msgs:
                if hasattr(m, "type"):
                    role = "assistant" if m.type == "ai" else m.type
                    history.append({"role": role, "content": m.content})
                elif isinstance(m, dict):
                    history.append(m)
            return history
    except Exception as e:
        logger.warning(f"Could not load history for thread {thread_id}: {e}")
    return []





# ══════════════════════════════════════════════════════════════════════════
# API Endpoints
# ══════════════════════════════════════════════════════════════════════════


@app.get("/clear/check-point/{session_id}/{username}", response_model=dict)
async def clear_check_point(session_id: str, username: str,
    background_tasks: BackgroundTasks):

    thread_id = f"{username}:{session_id}"
    background_tasks.add_task(
        app.state.history_sync._clear_checkpoint, thread_id=thread_id
    )
    return {"username": username, "session_id": session_id}

@app.get("/sync/messages/{session_id}/{username}", response_model=dict)
async def sync_messages(session_id: str, username: str,
    background_tasks: BackgroundTasks):
    trace_id = get_trace_id()

    background_tasks.add_task(
        app.state.history_sync.sync_all_from_start_id, session_id=session_id,
        username=username,
        start_id=-0,
        trace_id=trace_id
    )
    return {"username": username, "session_id": session_id}



@app.post("/session/return-to-ai")
async def return_to_ai(
    payload: HumanSessionClosedRequest,
    background_tasks: BackgroundTasks):

    """Called by Java backend when human agent finishes."""
    sm: RedisSessionManager = app.state.session_manager
    # 1. Mark session ready for AI
    username = payload.username
    session_id = payload.session_id
    start_id = payload.start_id
    last_id = payload.last_id
    message_id = payload.message_id
    event_id = payload.event_id

    thread_id = f"{username}:{session_id}"

    trace_id = get_trace_id()
    # 异步后台处理
    background_tasks.add_task(
         app.state.history_sync._extract_escalation_message_from_java_via_start_id,username,
     session_id,
     start_id,
     last_id,
     message_id,
        event_id,
     trace_id,

     )

    logger.info("return-to-ai and trace_id is : %s", trace_id)


    # result = await app.state.history_sync._extract_escalation_message_from_java_via_start_id(session_id, start_id)

    return {"status": "ok", "username": username, "session_id": session_id, "start_id": start_id, "last_id": last_id}




@app.post("/chat", response_model=AgentResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint.

    Request body:
      { "username": "u123", "session_id": "optional-uuid", "message": "I want a laptop under $1000" }

    The AgentHarness handles timeout, guardrails, fallback, and metrics.
    """
    result = await app.state.agent_harness.run(request)
    if result.success:
        return result.response
    return AgentHarness.to_error_response(request, result)





# ── Keep your original simple endpoint for backward compatibility ──────────


# API接口:获取指定用户当前会话的状态数据
@app.get("/agent/health")
async def get_health():
    results = {
        "order": await call_order_api({"order_number": "ORD-20260401-0001", "order_status": "CREATED"}),
        "brands": await call_brands_api({"category": "Electronics"}),
        "categories": await call_categories_api({}),
    }
    unhealthy = {
        name: result.error
        for name, result in results.items()
        if result.status not in (ToolStatus.SUCCESS, ToolStatus.EMPTY)
    }
    if unhealthy:
        raise HTTPException(status_code=503, detail={"status": "unhealthy", "failures": unhealthy})
    return {"status": "healthy", "services": {name: result.status for name, result in results.items()}}




def dict_to_message(d: dict):
    if d["role"] == "user":
        return HumanMessage(content=d["content"])
    elif d["role"] == "assistant":
        return AIMessage(content=d["content"])
    else:
        return SystemMessage(content=d["content"])




# Debug: Convert final_state to JSON-serializable format
def serialize_state(state):
    result = {}
    for key, value in state.items():
        if isinstance(value, list):
            # Handle list of messages or other objects
            result[key] = []
            for item in value:
                if isinstance(item, BaseMessage):
                    result[key].append({
                        "type": item.type,
                        "content": item.content
                    })
                elif isinstance(item, dict):
                    result[key].append(item)
                else:
                    result[key].append(str(item))
        elif isinstance(value, BaseMessage):
            result[key] = {"type": value.type, "content": value.content}
        else:
            result[key] = value
    return result










# ── New streaming endpoint ─────────────────────────────────────────────────
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    SSE streaming endpoint.
    Java calls this with WebClient and reads the event stream.

    Each line is:   data: {"event": "token", "data": {"delta": "Hello"}}\n\n
    Final lines:    data: {"event": "done",  "data": {"answer": "...", "session_id": "..."}}\n\n

    Runtime policy (timeout / errors) is handled by AgentHarness.
    """
    async def event_generator():
        async for sse_event in app.state.agent_harness.run_stream(request):
            payload = json.dumps(sse_event.model_dump(), ensure_ascii=False)
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disables Nginx buffering — critical
            "Connection": "keep-alive",
        },
    )





# ── Metrics endpoint for Prometheus ─────────────────────────────────────────
@app.get("/metrics")
async def metrics():
    """Expose Prometheus metrics."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )





# ── Startup ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
