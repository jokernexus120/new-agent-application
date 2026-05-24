import logging
from typing import Any, Dict, Optional, List
from config.config import Config
from langchain_core.tools import tool
from utils.logger import get_trace_id
logger = logging.getLogger(__name__)
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import httpx
from langchain_tavily import TavilySearch
import os
from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Configurable base URL — override via env / Config
# ---------------------------------------------------------------------------
JAVA_API_BASE = Config.JAVA_API_BASE
JAVA_API_TOKEN = Config.JAVA_API_TOKEN
TAVILY_KEY = os.getenv("TAVILY_KEY")

_DEFAULT_HEADERS = {
    "Authorization": JAVA_API_TOKEN,
    "Content-Type": "application/json"
}
_TIMEOUT = 10.0  # seconds


# ---------------------------------------------------------------------------
# Low-level async HTTP helpers
# ---------------------------------------------------------------------------

async def _post(path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    headers = {
        **_DEFAULT_HEADERS,
        "trace_id": get_trace_id(),  # ✅ per-request value from ContextVar
    }
    # Force all header values to str
    headers = {k: str(v) for k, v in headers.items()}
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            f"{JAVA_API_BASE}{path}",
            json=body,
            headers=headers,
        )
        resp.raise_for_status()
        # Handle empty or non-JSON responses
        if not resp.content or resp.headers.get("content-type", "").startswith("text/plain"):
            return {"status": resp.text}
        return resp.json()


async def _get(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    headers = {
        **_DEFAULT_HEADERS,
        "trace_id": get_trace_id(),  # ✅ per-request value from ContextVar
    }
    # Force all header values to str
    headers = {k: str(v) for k, v in headers.items()}
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(
            f"{JAVA_API_BASE}{path}",
            params=params,
            headers=headers,
        )
        resp.raise_for_status()
        # Handle empty or non-JSON responses
        if not resp.content or resp.headers.get("content-type", "").startswith("text/plain"):
            return {"status": resp.text}
        return resp.json()


# ---------------------------------------------------------------------------
# Tool functions (called by the routing layer AND registered as LangChain tools)
# ---------------------------------------------------------------------------

async def call_product_api(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Query the Java product search API.
    params keys: category, budget_max, budget_min, brand, attributes, sort_by, limit
    """
    body = {
        "category":   params.get("category"),
        "budget_max": params.get("budget_max"),
        "budget_min": params.get("budget_min"),
        "brands":     params.get("brands", []),
        "attributes": params.get("attributes", []),
        "sort_by":    params.get("sort_by", "relevance"),
        "limit":      params.get("limit", 5),
    }
    # Remove None values so Java doesn't get confused
    body = {k: v for k, v in body.items() if v is not None}

    try:
        result = await _post("/products/search", body)
        logger.info(f"Product API returned {len(result.get('products', []))} items")
        return {"type": "product_recommendation", "data": result}
    except httpx.HTTPStatusError as e:
        logger.error(f"Product API HTTP error: {e.response.status_code}")
        return {"type": "product_recommendation", "error": str(e), "data": {"products": []}}
    except Exception as e:
        logger.error(f"Product API error: {e}")
        return {"type": "product_recommendation", "error": str(e), "data": {"products": []}}


async def call_brands_api(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Query the Java brands-by-category API.
    params keys: category
    """
    category = params.get("category")
    if not category:
        return {"type": "brand_list", "error": "category is required", "data":
            {"brands": []}}
    try:
        result = await _get("/products/brands", params={"category": category})
        logger.info(f"Brands API returned {len(result.get('brands', []))} brands for category={category}")
        return {"type": "brand_list", "data": result}
    except httpx.HTTPStatusError as e:
        logger.error(f"Brands API HTTP error: {e.response.status_code}")
        return {"type": "brand_list", "error": str(e), "data": {"brands": []}}
    except Exception as e:
        logger.error(f"Brands API error: {e}")
        return {"type": "brand_list", "error": str(e), "data": {"brands": []}}


async def call_categories_api(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Query the Java all-categories API.
    """
    try:
        result = await _get("/products/categories")
        logger.info(f"Categories API returned {len(result.get('categories',[]))} categories")
        return {"type": "category_list", "data": result}
    except httpx.HTTPStatusError as e:
        logger.error(f"Categories API HTTP error: {e.response.status_code}")
        return {"type": "category_list", "error": str(e), "data":{"categories": []}}
    except Exception as e:
        logger.error(f"Categories API error: {e}")
        return {"type": "category_list", "error": str(e), "data":{"categories": []}}


async def call_order_api(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Query the Java order API.
    params keys: order_number, order_status (status|detail|return|refund)
    """
    order_number   = params.get("order_number")
    order_status = params.get("order_status")

    try:
        # Now circuit breaker wraps the already-retried function
        result = await _call_order_api_internal(order_number, order_status)
        logger.info(f"Order API returned for order_number={order_number} order_status={order_status}")
        return {"type": "order_query", "data": result}
    except httpx.HTTPStatusError as e:
        logger.error(f"Order API HTTP error: {e.response.status_code}")
        return {"type": "order_query", "error": str(e), "data": {}}
    except Exception as e:
        logger.error(f"Order API error: {e}")
        return {"type": "order_query", "error": str(e), "data": {}}



@tool
async def get_brands_by_category(category: str,) -> str:
    """Get all available brands for a given product category. Use when a user
      asks 'what brands do you have in X?' or wants to filter by brand."""
    result = await call_brands_api({"category": category})
    brands = result.get("data", {}).get("brands", [])
    if not brands:
        return f"No brands found for category '{category}'."
    lines = [f"- {b}" for b in brands]
    return f"Available brands in '{category}':\n" + "\n".join(lines)

@tool
async def get_all_categories() -> str:
    """Get all available product categories. Use when a user asks 'what
      categories do you sell?' or 'what do you have?'."""
    result = await call_categories_api({})
    categories = result.get("data", {}).get("categories", [])
    if not categories:
        return "No product categories found."
    lines = [f"- {c}" for c in categories]
    return "Available product categories:\n" + "\n".join(lines)





# Apply retry decorator directly to the internal function
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.ConnectError)),
    reraise=True
)
async def _call_order_api_internal(order_number: Optional[str], order_status: str) -> Dict[str, Any]:


    try:
        """Internal function that does the actual HTTP call."""
        if order_number:
            if order_status:
              result = await _get(f"/orders/{order_number}", params={"order_status": order_status})
            else:
                result = await _get(f"/orders/{order_number}")
        else:
            result = await _get("/orders/recent", params={"order_status": order_status})
        logger.info(f"Order API returned for order_number={order_number} type={order_status}")
        return {"type": "order_query", "data": result}
    except httpx.HTTPStatusError as e:
        logger.error(f"Order API HTTP error: {e.response.status_code}")
        return {"type": "order_query", "error": str(e), "data": {}}







async def call_policy_api(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Query the Java policy/knowledge-base API.
    params keys: policy_topic, keywords
    """
    body = {
        "topic":    params.get("policy_topic", ""),
        "keywords": params.get("keywords", []),
        "limit":    3,
    }
    try:
        result = await _post("/policy/search", body)
        logger.info(f"Policy API returned {len(result.get('policies', []))} entries")
        return {"type": "policy_consult", "data": result}
    except httpx.HTTPStatusError as e:
        logger.error(f"Policy API HTTP error: {e.response.status_code}")
        return {"type": "policy_consult", "error": str(e), "data": {"policies": []}}
    except Exception as e:
        logger.error(f"Policy API error: {e}")
        return {"type": "policy_consult", "error": str(e), "data": {"policies": []}}


async def call_human_escalation(
    session_id: str,
    username: str,
    history: List[Dict[str, Any]],
    emotion_label: str,
    emotion_score: float,
    escalation_reason: str,
    java_api_base: str = JAVA_API_BASE,
) -> Dict[str, Any]:
    """
    Push conversation context to the Java agent-queue endpoint.
    """
    body = {
        "session_id":        session_id,
        "username":           username,
        "transcript":        history,
        "emotion_label":     emotion_label,
        "emotion_score":     emotion_score,
        "escalation_reason": escalation_reason,
        "priority":          "urgent" if emotion_score >= 0.85 else "normal",
    }
    try:
        result = await _post("/agent-queue", body)
        logger.info(f"Escalation queued for user={user_id} session={session_id}")
        return {"type": "human_escalate", "success": True, "data": result}
    except Exception as e:
        logger.error(f"Escalation API error: {e}")
        return {"type": "human_escalate", "success": False, "error": str(e)}


# ---------------------------------------------------------------------------
# LangChain @tool wrappers — registered on the ReAct agent so it can also
# call these tools autonomously during multi-turn reasoning.
# ---------------------------------------------------------------------------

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
    products = result.get("data", {}).get("products", [])
    if not products:
        return "No products found matching the criteria."
    lines = [f"- {p.get('name','?')} | Price: {p.get('price','?')} | {p.get('description','')}" for p in products]
    return "Found products:\n" + "\n".join(lines)


@tool
async def query_order(
    order_number: Optional[str] = None,
    order_status: Optional[str] = None,
) -> str:
    """Query order information. Use when a user asks about order status, tracking, returns, or refunds."""
    result = await call_order_api({"order_number": order_number, "order_status": order_status})
    data = result.get("data", {})
    if not data:
        return "No order information found."
    return f"Order info: {data}"


@tool
async def search_policy(
    policy_topic: str,
    keywords: Optional[List[str]] = None,
) -> str:
    """Search company policy documents. Use when a user asks about return policy, warranty, shipping rules, etc."""
    result = await call_policy_api({"policy_topic": policy_topic, "keywords": keywords or []})
    policies = result.get("data", {}).get("policies", [])
    if not policies:
        return "No policy information found for that topic."
    lines = [f"- {p.get('title','?')}: {p.get('content','')}" for p in policies]
    return "Policy information:\n" + "\n".join(lines)

tavily_search = TavilySearch(max_results=2,
                             tavily_api_key=TAVILY_KEY)

# The list to pass into create_react_agent
TOOL_LIST = [search_products, query_order, search_policy]
