import sys
import asyncio
import logging
import time
import json
from fastapi.responses import StreamingResponse
from utils.stream_runner import run_agent_streaming
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional, List
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from fastapi import BackgroundTasks
import aiomysql
import uvicorn
from fastapi import FastAPI, HTTPException
from psycopg_pool import AsyncConnectionPool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import AsyncPostgresStore
from langchain_core.messages.utils import trim_messages
from langchain_openai import ChatOpenAI
from routers.agent import create_customer_service_graph
from config.config import Config
from models.schemas import AgentResponse, ChatRequest, HumanSessionClosedRequest
from routers.agent.human_history_sync import HumanHistorySync
from routers.intent_analyzer import IntentAnalyzer
import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tools.api_tools import call_order_api
from utils.logger import configure_logging, get_trace_id
from utils.redis_utils import RedisSessionManager
from tools.api_tools import call_brands_api
from tools.api_tools import call_categories_api
from utils.logger import TraceIdMiddleware

from utils.token_tracker import TokenCostCallback

import json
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
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        # Redis
        app.state.session_manager = RedisSessionManager(
            Config.REDIS_HOST, Config.REDIS_PORT, Config.REDIS_DB, Config.SESSION_TIMEOUT
        )
        logger.info("Redis initialized")

        # MySQL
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

        # LLM
        llm_chat = ChatOpenAI(
            base_url=ALIYUN_BASE_URL,
            api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL,
            temperature=0,
            timeout=30,
            max_retries=2,
        )
        # LLM
        llm_extraction = ChatOpenAI(
            base_url=ALIYUN_BASE_URL,
            api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL,
            temperature=0,
            timeout=30,
            max_retries=2,
        )
        # LLM
        llm_common = ChatOpenAI(
            base_url=ALIYUN_BASE_URL,
            api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL,
            temperature=0,
            timeout=30,
            max_retries=2,
        )
        # A faster/cheaper model for intent analysis (can be same model)
        llm_intent = ChatOpenAI(
            base_url=ALIYUN_BASE_URL,
            api_key=AliYunKey,
            model=ALIYUN_CHAT_MODEL,
            temperature=0,
            timeout=15,
            max_retries=1,
        )
        logger.info("LLM models initialized")

        # Intent analyzer (shared singleton)
        app.state.intent_analyzer = IntentAnalyzer(llm_intent)

        # 创建嵌入模型
        embeddings = DashScopeEmbeddings(
            model="text-embedding-v1",
            dashscope_api_key=AliYunKey
        )



        chroma_client = chromadb.PersistentClient(
            path=Config.CHROMA_PERSIST_DIR)

        collection_name = "product_policy_collection"
        existing_collections = [col.name for col in chroma_client.list_collections()]

        if collection_name in existing_collections:
            db = Chroma(
                embedding_function=embeddings,
                collection_name=collection_name,
                client=chroma_client,
            )
        else:

            docs = PyPDFLoader("./policy/Product_Policy_Terms_Privacy_Refund.pdf").load()

            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,  # characters per chunk
                chunk_overlap=50,  # overlap between adjacent chunks
                separators=["\n\n", "\n", "。", "；", "，", " ", ""],
            )
            doc_splits = text_splitter.split_documents(docs)
            db = Chroma.from_documents(
                embedding=embeddings,
                collection_name=collection_name,
                client=chroma_client,
                documents=doc_splits
            )

        app.state.policy_retriever = db.as_retriever()

        async with AsyncConnectionPool(
            conninfo=Config.DB_URI,
            min_size=Config.MIN_SIZE,
            max_size=Config.MAX_SIZE,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        ) as pool:
            # Short-term memory
            app.state.checkpointer = AsyncPostgresSaver(pool)
            await app.state.checkpointer.setup()
            logger.info("Checkpointer initialized")

            # Long-term memory
            app.state.store = AsyncPostgresStore(pool)
            await app.state.store.setup()
            logger.info("Store initialized")

            # build graph
            app.state.agent_graph = create_customer_service_graph(llm_chat, llm_intent, app.state.checkpointer,
                                                                  app.state.policy_retriever, app.state.session_manager)


            app.state.history_sync = HumanHistorySync(app.state.checkpointer,llm_extraction, app.state.agent_graph)
            logger.info("Routing orchestrator initialized — service ready")

            yield


    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        raise RuntimeError(f"Service init failed: {e}")

    finally:
        app.state.mysql_pool.close()
        await app.state.mysql_pool.wait_closed()
        logger.info("MySQL pool closed")
        await app.state.session_manager.close()
        if 'pool' in locals():
            await pool.close()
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

    Flow:
      1. Resolve / create session
      2. Load conversation history
      3. Analyze intent + emotion
      4. Route to the right Java API tool (or escalate)
      5. Agent composes final response
      6. Persist session state
    """
    sm: RedisSessionManager = app.state.session_manager

    # ── 1. Session resolution ──────────────────────────────────────────
    session_id = request.session_id

    # thread_id drives LangGraph's checkpointer — one thread per session
    thread_id = f"{request.username}:{session_id}"
    # Create a fresh callback for this request
    token_tracker = TokenCostCallback()



    # ── 2. Load history from PostgreSQL checkpointer ──────────────────


    try:
        # Initialize state
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "username": request.username,
            "session_id": session_id,
            "thread_id": thread_id,
            "current_agent": "supervisor",
            "tool_results": {},
            "escalate": False,
            "execute_count": 0
        }

        config = {"configurable": {"thread_id": thread_id},
                  "callbacks": [token_tracker]}

        # Run the graph
        final_state = await app.state.agent_graph.ainvoke(initial_state, config=config)
        # Log cost summary
        summary = token_tracker.get_summary()
        logger.info(
            f"Chat cost summary for user={request.username}: {summary}",
            extra={"username": request.username, "session_id": session_id, "intent": final_state["intent"]}
        )
        # Print to console
        print("=" * 80)
        print("FINAL_STATE:")
        print(json.dumps(serialize_state(final_state), indent=2, ensure_ascii=False))
        print("=" * 80)

        logger.info("Processing chat request", extra={
            "username": request.username,
            "session_id": session_id,
            "intent": final_state["intent"]
        })

        last_msg = final_state["messages"][-1]
        if isinstance(last_msg, dict):
            last_content = last_msg["content"]
        else:
            last_content = last_msg.content

        answer = final_state.get("final_answer") or last_content

        return AgentResponse(
            session_id=session_id,
            username=request.username,
            intent=final_state["intent"],
      emotion_label=final_state.get("emotion_label", "neutral"),
      emotion_score=final_state.get("emotion_score", 0.0),
      escalated=final_state.get("escalate", False),
      answer=answer,
      is_show=True,
      is_sync=True,

            # ... other fields
        )

    except Exception as e:
        logger.error(f"Chat error for user={request.username}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")





# ── Keep your original simple endpoint for backward compatibility ──────────


# API接口:获取指定用户当前会话的状态数据
@app.get("/agent/health")
async def get_health():

    result = await call_order_api({"order_number": "ORD-20260401-0001", "order_status": "CREATED"})

    result1 = await call_brands_api({"category": "Electronics"})

    result2 = await call_categories_api({})


    return {"status": "health"}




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
    """
    sm: RedisSessionManager = app.state.session_manager

    # Session check — same logic as /chat
    session_id = request.session_id

    # Session check — same logic as /chat
    user_message = request.message

    async def event_generator():
        token_tracker = TokenCostCallback()

        # Record start time
        start_time = time.perf_counter()
        try:
            async for sse_event in run_agent_streaming(
                agent_graph=app.state.agent_graph,
                username=request.username,
                session_id=session_id,
                message=request.message,
                token_tracker=token_tracker,
            ):
                # SSE wire format: "data: <json>\n\n"
                payload = json.dumps(sse_event.model_dump(), ensure_ascii=False)
                yield f"data: {payload}\n\n"

            duration = time.perf_counter() - start_time
            # Log cost summary
            summary = token_tracker.get_summary()
            duration_seconds = round(duration, 1)
            logger.info(
                f"Chat cost summary for user={request.username} | user_input={request.message} | duration_seconds={duration_seconds} | summary={summary}",
                extra={"username": request.username, "session_id": session_id}
            )

        except Exception as e:
            logger.error(f"SSE generator error: {e}", exc_info=True)
            err = json.dumps({"event": "error", "data": {"message": str(e)}})
            yield f"data: {err}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disables Nginx buffering — critical
            "Connection": "keep-alive",
        },
    )





# ── Startup ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
