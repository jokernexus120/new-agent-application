from typing import List, Any
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


def get_recent_context(messages: List[Any], max_messages: int = 4) -> List[Any]:
    """
    Return the last N messages for LLM context.
    Default is 6: current user message + up to 5 previous messages.
    """
    if not messages:
        return []
    llm_messages = _to_llm_messages(messages)
    langchain_messages = _to_langchain_messages(llm_messages)
    return langchain_messages[-max_messages:]

def _to_llm_messages(messages: list) -> list:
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