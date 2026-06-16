import logging
from typing import Any, Dict, Optional, List
from config.config import Config
from langchain_core.tools import tool
from utils.logger import get_trace_id
from harness import ToolResult, ToolStatus, get_tool_harness
from langchain_tavily import TavilySearch
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

TAVILY_KEY = os.getenv("TAVILY_KEY")
tavily_search = TavilySearch(max_results=2, tavily_api_key=TAVILY_KEY)

# ---------------------------------------------------------------------------
# Configurable base URL — override via env / Config
# ---------------------------------------------------------------------------
JAVA_API_BASE = Config.JAVA_API_BASE
JAVA_API_TOKEN = Config.JAVA_API_TOKEN

_DEFAULT_HEADERS = {
    "Authorization": JAVA_API_TOKEN,
    "Content-Type": "application/json"
}
_DEFAULT_TIMEOUT = 10.0  # seconds; harness will enforce shorter budgets


# ---------------------------------------------------------------------------
# Low-level async HTTP helpers (raise on failure)
# ---------------------------------------------------------------------------

async def _post(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    import httpx
    headers = {
        **_DEFAULT_HEADERS,
        "trace_id": get_trace_id(),
    }
    headers = {k: str(v) for k, v in headers.items()}
    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        resp = await client.post(
            f"{JAVA_API_BASE}{path}",
            json=body,
            headers=headers,
        )
        resp.raise_for_status()
        if not resp.content or resp.headers.get("content-type", "").startswith("text/plain"):
            return {"status": resp.text}
        return resp.json()


async def _get(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import httpx
    headers = {
        **_DEFAULT_HEADERS,
        "trace_id": get_trace_id(),
    }
    headers = {k: str(v) for k, v in headers.items()}
    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT) as client:
        resp = await client.get(
            f"{JAVA_API_BASE}{path}",
            params=params,
            headers=headers,
        )
        resp.raise_for_status()
        if not resp.content or resp.headers.get("content-type", "").startswith("text/plain"):
            return {"status": resp.text}
        return resp.json()


# ---------------------------------------------------------------------------
# Raw Java API callers (raise on HTTP failure)
# ---------------------------------------------------------------------------

async def _call_product_api_raw(params: Dict[str, Any]) -> Dict[str, Any]:
    body = {
        "category": params.get("category"),
        "budget_max": params.get("budget_max"),
        "budget_min": params.get("budget_min"),
        "brands": params.get("brands", []),
        "attributes": params.get("attributes", []),
        "sort_by": params.get("sort_by", "relevance"),
        "limit": params.get("limit", 5),
    }
    body = {k: v for k, v in body.items() if v is not None}
    return await _post("/products/search", body)


async def _call_brands_api_raw(params: Dict[str, Any]) -> Dict[str, Any]:
    category = params.get("category")
    if not category:
        raise ValueError("category is required")
    return await _get("/products/brands", params={"category": category})


async def _call_categories_api_raw(params: Dict[str, Any]) -> Dict[str, Any]:
    return await _get("/products/categories")


async def _call_order_api_raw(params: Dict[str, Any]) -> Dict[str, Any]:
    order_number = params.get("order_number")
    order_status = params.get("order_status")
    if order_number:
        if order_status:
            return await _get(f"/orders/{order_number}", params={"order_status": order_status})
        return await _get(f"/orders/{order_number}")
    return await _get("/orders/recent", params={"order_status": order_status})


async def _call_policy_api_raw(params: Dict[str, Any]) -> Dict[str, Any]:
    body = {
        "topic": params.get("policy_topic", ""),
        "keywords": params.get("keywords", []),
        "limit": 3,
    }
    return await _post("/policy/search", body)


async def _call_human_escalation_raw(body: Dict[str, Any]) -> Dict[str, Any]:
    return await _post("/agent-queue", body)


# ---------------------------------------------------------------------------
# Harness-wrapped API callers (production-grade timeout + circuit breaker)
# ---------------------------------------------------------------------------

async def call_product_api(params: Dict[str, Any]) -> ToolResult:
    """Query the Java product search API with harness protection."""
    return await get_tool_harness().call(
        "product",
        _call_product_api_raw,
        params,
        timeout=3.0,
        empty_check=lambda r: not r.get("products"),
    )


async def call_brands_api(params: Dict[str, Any]) -> ToolResult:
    """Query the Java brands-by-category API with harness protection."""
    return await get_tool_harness().call(
        "brands",
        _call_brands_api_raw,
        params,
        timeout=2.0,
        empty_check=lambda r: not r.get("brands"),
    )


async def call_categories_api(params: Dict[str, Any]) -> ToolResult:
    """Query the Java all-categories API with harness protection."""
    return await get_tool_harness().call(
        "categories",
        _call_categories_api_raw,
        params,
        timeout=2.0,
        empty_check=lambda r: not r.get("categories"),
    )


async def call_order_api(params: Dict[str, Any]) -> ToolResult:
    """Query the Java order API with harness protection."""
    return await get_tool_harness().call(
        "order",
        _call_order_api_raw,
        params,
        timeout=3.0,
        empty_check=lambda r: not r.get("data") and not r.get("orders"),
    )


async def call_policy_api(params: Dict[str, Any]) -> ToolResult:
    """Query the Java policy/knowledge-base API with harness protection."""
    return await get_tool_harness().call(
        "policy",
        _call_policy_api_raw,
        params,
        timeout=3.0,
        empty_check=lambda r: not r.get("policies"),
    )


async def call_human_escalation(
    session_id: str,
    username: str,
    history: List[Dict[str, Any]],
    emotion_label: str,
    emotion_score: float,
    escalation_reason: str,
) -> ToolResult:
    """Push conversation context to the Java agent-queue endpoint with harness protection."""
    body = {
        "session_id": session_id,
        "username": username,
        "transcript": history,
        "emotion_label": emotion_label,
        "emotion_score": emotion_score,
        "escalation_reason": escalation_reason,
        "priority": "urgent" if emotion_score >= 0.85 else "normal",
    }
    return await get_tool_harness().call(
        "human_escalation",
        _call_human_escalation_raw,
        body,
        timeout=3.0,
    )


# ---------------------------------------------------------------------------
# LangChain @tool wrappers — registered on the ReAct agent
# ---------------------------------------------------------------------------

@tool
async def get_brands_by_category(category: str) -> str:
    """Get all available brands for a given product category."""
    result = await call_brands_api({"category": category})
    if result.status == ToolStatus.SUCCESS:
        brands = result.data.get("brands", [])
        if not brands:
            return f"No brands found for category '{category}'."
        lines = [f"- {b}" for b in brands]
        return f"Available brands in '{category}':\n" + "\n".join(lines)
    if result.status == ToolStatus.EMPTY:
        return f"No brands found for category '{category}'."
    return f"品牌服务暂时不可用（{result.error}），请稍后再试或转人工客服。"


@tool
async def get_all_categories() -> str:
    """Get all available product categories."""
    result = await call_categories_api({})
    if result.status == ToolStatus.SUCCESS:
        categories = result.data.get("categories", [])
        if not categories:
            return "No product categories found."
        lines = [f"- {c}" for c in categories]
        return "Available product categories:\n" + "\n".join(lines)
    if result.status == ToolStatus.EMPTY:
        return "No product categories found."
    return f"分类服务暂时不可用（{result.error}），请稍后再试或转人工客服。"


@tool
async def search_products(
    category: str,
    budget_max: Optional[float] = None,
    budget_min: Optional[float] = None,
    brands: Optional[List[str]] = None,
    attributes: Optional[List[str]] = None,
    sort_by: str = "relevance",
) -> str:
    """Search the product catalog. Use when a user wants product recommendations or comparisons."""
    result = await call_product_api({
        "category": category,
        "budget_max": budget_max,
        "budget_min": budget_min,
        "brands": brands or [],
        "attributes": attributes or [],
        "sort_by": sort_by,
    })
    if result.status == ToolStatus.SUCCESS:
        products = result.data.get("products", [])
        if not products:
            return "No products found matching the criteria."
        lines = [f"- {p.get('name','?')} | Price: {p.get('price','?')} | {p.get('description','')}" for p in products]
        return "Found products:\n" + "\n".join(lines)
    if result.status == ToolStatus.EMPTY:
        return "No products found matching the criteria."
    return f"商品服务暂时不可用（{result.error}），请稍后再试或转人工客服。"


@tool
async def query_order(
    order_number: Optional[str] = None,
    order_status: Optional[str] = None,
) -> str:
    """Query order information. Use when a user asks about order status, tracking, returns, or refunds."""
    result = await call_order_api({"order_number": order_number, "order_status": order_status})
    if result.status != ToolStatus.SERVICE_ERROR:
        data = result.data.get("data") or result.data
        if not data:
            return "No order information found."
        return f"Order info: {data}"
    if result.status == ToolStatus.EMPTY:
        return "No order information found."
    return f"订单服务暂时不可用（{result.error}），请稍后再试或转人工客服。"


@tool
async def search_policy(
    policy_topic: str,
    keywords: Optional[List[str]] = None,
) -> str:
    """Search company policy documents. Use when a user asks about return policy, warranty, shipping rules, etc."""
    result = await call_policy_api({"policy_topic": policy_topic, "keywords": keywords or []})
    if result.status == ToolStatus.SUCCESS:
        policies = result.data.get("policies", [])
        if not policies:
            return "No policy information found for that topic."
        lines = [f"- {p.get('title','?')}: {p.get('content','')}" for p in policies]
        return "Policy information:\n" + "\n".join(lines)
    if result.status == ToolStatus.EMPTY:
        return "No policy information found for that topic."
    return f"政策服务暂时不可用（{result.error}），请稍后再试或转人工客服。"


# The list to pass into create_react_agent
TOOL_LIST = [search_products, query_order, search_policy]
