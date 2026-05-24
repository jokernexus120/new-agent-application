# AI Customer Service Agent

A multi-agent customer service backend built with LangGraph, FastAPI, and LangChain. It routes user queries to specialist agents (product, policy, order) or escalates to human agents based on intent classification and emotion detection.

## Architecture

```
                    +------------------+
     User Request   |   Supervisor     |
    --------------->|   (Router)       |
                    +--------+---------+
                             |
          +------------------+------------------+
          |                  |                  |
    +-----v-----+    +-------v------+   +------v------+
    |  Product  |    |   Policy     |   |   Order     |
    |  Agent    |    |   Agent      |   |   Agent     |
    +-----+-----+    +-------+------+   +------+------+
          |                  |                  |
          +------------------+------------------+
                             |
                    +--------v---------+
                    |   Response       |
                    +------------------+
```

### Flow

1. **Intent Analysis** — Classifies user intent and detects emotion in a single LLM call
2. **Supervisor Routing** — Routes to the appropriate specialist agent
3. **Specialist Execution** — Product (search/catalog), Policy (RAG), Order (status lookup)
4. **Answer Validation** — Supervisor checks if the specialist's answer satisfies the query
5. **Human Escalation** — Automatically escalates angry users or explicit human-agent requests
6. **History Sync** — Syncs human-agent conversations back into the AI context when returning from handoff

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Framework | LangGraph / LangChain |
| API Server | FastAPI + Uvicorn |
| LLM | Qwen (via DashScope OpenAI-compatible API) |
| Embeddings | DashScope `text-embedding-v1` |
| Vector Store | Chroma |
| Session Store | Redis |
| Persistence | PostgreSQL (LangGraph checkpointer + long-term memory) |
| HTTP Client | httpx |
| Tracing | LangSmith |

## Prerequisites

- Python 3.10+
- PostgreSQL 14+
- Redis 6+
- Java backend API (for product/order/policy data — optional for local dev)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file in the project root:

```bash
# LLM (Qwen via DashScope)
ALIYUN_API_KEY=your-dashscope-key
ALIYUN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
ALIYUN_CHAT_MODEL=qwen-turbo-latest
ALIYUN_EMBEDDING_MODEL=text-embedding-v1

# Optional: Tavily web search (used by common-talk agent)
TAVILY_KEY=your-tavily-key

# LangSmith tracing (optional)
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=customer-service-agents
LANGSMITH_TRACING=true

# PostgreSQL
DB_URI=postgresql://user:pass@localhost:5432/postgres?sslmode=disable

# Redis
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
```

### 3. Prepare Policy Documents

Place PDF policy documents in the `policy/` directory. The app automatically indexes them into Chroma on first startup.

### 4. Run

```bash
python application-server.py
```

The server starts on `http://localhost:8001`.

## API Endpoints

### Main Chat

```http
POST /chat
Content-Type: application/json

{
  "username": "u123",
  "session_id": "sess-abc-123",
  "message": "Where is my order?"
}
```

**Response:**

```json
{
  "username": "u123",
  "session_id": "sess-abc-123",
  "intent": "order_query",
  "emotion_label": "neutral",
  "emotion_score": 0.2,
  "escalated": false,
  "answer": "Your order ORD-20260401-0001 has been shipped and is expected to arrive tomorrow.",
  "is_show": true,
  "is_sync": true
}
```

### Human Handoff — Return to AI

```http
POST /session/return-to-ai
Content-Type: application/json

{
  "username": "u123",
  "session_id": "sess-abc-123",
  "start_id": 100,
  "last_id": 150,
  "message_id": 200,
  "event_id": 300
}
```

Called by the Java backend when a human agent finishes the session. The system fetches the human-agent conversation, extracts key facts via structured output, and injects them as system memory for future AI turns.

### Sync Messages from Java Backend

```http
GET /sync/messages/{session_id}/{username}
```

Pulls the full conversation history from the Java backend and overwrites the local LangGraph checkpoint.

### Clear Checkpoint

```http
GET /clear/check-point/{session_id}/{username}
```

Clears the conversation checkpoint for a given session.

## Project Structure

```
.
├── application-server.py      # FastAPI app, lifespan, endpoints
├── config/
│   └── config.py              # Centralized configuration
├── models/
│   ├── schemas.py             # Pydantic models (requests, responses, intent)
│   └── AgentState.py          # LangGraph shared state TypedDict
├── routers/
│   ├── intent_analyzer.py     # Intent + emotion classification
│   └── agent/
│       ├── __init__.py        # Graph builder (nodes + edges)
│       ├── supervisor.py      # Router logic, answer sufficiency check
│       ├── product_agent.py   # Product search ReAct agent
│       ├── policy_agent.py    # Policy RAG agent
│       ├── order_agent.py     # Order lookup ReAct agent
│       ├── escalation_agent.py # Human handoff agent
│       ├── common_agent.py    # Small-talk / web search agent
│       └── human_history_sync.py # Java backend history sync
├── tools/
│   └── api_tools.py           # Java backend API tools + LangChain @tool wrappers
├── utils/
│   ├── logger.py              # JSON logging + trace ID middleware
│   ├── redis_utils.py         # Redis session manager
│   ├── token_tracker.py       # Per-request token cost tracking
│   ├── prompt_loader.py       # File-based prompt loading
│   └── message_utils.py       # Message format converters
├── prompts/                   # Plain-text prompt files
└── requirements.txt
```

## Key Features

### Intent Classification with Structured Output

The intent analyzer uses `with_structured_output(IntentResult)` to force the LLM to return a validated Pydantic object instead of free-text JSON, eliminating parse failures.

### Token Cost Tracking

Every request attaches a `TokenCostCallback` that logs per-call and per-request token usage and cost in CNY.

### Human-in-the-Loop Escalation

- Detects escalation triggers (emotion score, keywords, explicit requests)
- Generates a contextual handoff message
- Syncs human-agent conversations back into AI memory on return
- Extracts structured facts (`HumanEventExtraction`) from human-agent dialog

### Distributed Tracing

Each request gets a `trace_id` propagated via ContextVar into logs and downstream HTTP headers.

## Configuration

All configuration lives in `config/config.py` and can be overridden via environment variables. Key settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | API bind address |
| `PORT` | `8001` | API port |
| `SESSION_TIMEOUT` | `300` | Redis session TTL (seconds) |
| `DB_URI` | — | PostgreSQL connection string |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Chroma persistence path |

## License

MIT
