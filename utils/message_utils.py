from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.messages.utils import trim_messages
from utils.token_counter import TokenCounterFactory
from typing import List, Any, Optional  # Added Optional to the import
import os
from dotenv import load_dotenv
load_dotenv()

ALIYUN_CHAT_MODEL    = os.getenv("ALIYUN_CHAT_MODEL")



def get_recent_context(messages: List[Any],max_tokens: int = 200,model_name: Optional[str] = None,
) -> List[Any]:
    """
    Get recent messages truncated to token budget.
    Automatically selects the best token counter for the model.

    Args:
        messages: Raw message list (dicts or LangChain message objects)
        max_tokens: Token budget for context (includes format overhead)
        model_name: LLM model name (e.g., "qwen-plus", "gpt-4")
                    If None, uses zero-dependency approximation.

    Returns:
        Truncated message list, ensuring first and last are HumanMessage.
    """
    if not messages:
        return []

        # Create model-aware token counter
    counter = TokenCounterFactory.create(model_name)

    # Convert to LangChain message format
    llm_messages = _to_llm_messages(messages)
    langchain_messages = _to_langchain_messages(llm_messages)

    # If under budget, return all
    if counter.count_messages(langchain_messages) <= max_tokens:
        return langchain_messages

        # Otherwise truncate from the end
    return trim_messages(
        messages=langchain_messages,
        max_tokens=max_tokens,
        strategy="last",
        token_counter=counter,
        start_on="human",
        end_on="human",
        allow_partial=False,
    )






def _to_llm_messages(messages: list) -> list:
    """Convert various message formats to unified dict format."""
    role_map = {
        "human": "user",
        "ai": "assistant",
        "system": "system"
    }
    result = []
    for msg in messages:
        if isinstance(msg, dict):
            role = msg["role"]
            content = msg["content"]
        else:
            role = msg.type
            content = msg.content
        result.append({
            "role": role_map.get(role, role),
            "content": content
        })
    return result

def _to_langchain_messages(messages: list):
    """Convert unified dicts to LangChain message objects."""
    result = []
    for msg in messages:
        if isinstance(msg, (HumanMessage, AIMessage, SystemMessage)):
            result.append(msg)
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            result.append(HumanMessage(content=content))
        elif role == "assistant":
            result.append(AIMessage(content=content))
        elif role == "system":
            result.append(SystemMessage(content=content))
    return result