# utils/stream_runner.py
import logging
from typing import AsyncIterator
from langchain_core.messages import HumanMessage
from models.schemas import (
    SSEEvent, token_event, metadata_event,
    escalate_event, done_event, error_event
)

logger = logging.getLogger(__name__)

# These are the nodes whose LLM tokens are the FINAL answer for the user.
# Supervisor only streams during synthesis (multi-intent merge).
# Single-intent queries: the specialist itself produces the final answer.
# STREAMABLE_NODES = {"product", "policy", "order", "common", "supervisor"}
STREAMABLE_NODES = {"supervisor"}

# These supervisor internal calls must be suppressed even though they run
# inside the "supervisor" node. We detect them by run_name.
SUPPRESSED_RUN_NAMES = {
    "IntentAnalyzer",          # supervisor's intent analysis call
    "answer_sufficient",       # supervisor's quality judge call
    "_answer_implies_human_wait",  # escalation check
}


async def run_agent_streaming(
    agent_graph,
    username: str,
    session_id: str,
    message: str,
    token_tracker,
) -> AsyncIterator[SSEEvent]:

    thread_id = f"{username}:{session_id}"

    initial_state = {
        "messages": [HumanMessage(content=message)],
        "username": username,
        "session_id": session_id,
        "thread_id": thread_id,
        "current_agent": "supervisor",
        "tool_results": {},
        "escalate": False,
        "execute_count": 0,
    }

    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [token_tracker],
    }

    final_state = None
    collected_tokens = []

    try:
        async for event in agent_graph.astream_events(
            initial_state, config=config, version="v2"
        ):
            kind = event["event"]

            # ── Token events ────────────────────────────────────────────
            if kind == "on_chat_model_stream":
                node = event.get("metadata", {}).get("langgraph_node", "")
                run_name = event.get("name", "")

                # Skip internal supervisor LLM calls
                if run_name in SUPPRESSED_RUN_NAMES:
                    continue

                # Only stream tokens from the designated answer nodes
                if node not in STREAMABLE_NODES:
                    continue

                chunk = event["data"].get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    delta = chunk.content
                    collected_tokens.append(delta)
                    yield token_event(delta)

            # ── Capture final supervisor state after synthesis ───────────
            elif kind == "on_chain_end":
                output = event.get("data", {}).get("output")
                node = event.get("metadata", {}).get("langgraph_node", "")

                # We want the supervisor's final output (has intent, escalate, etc.)
                if node == "supervisor" and isinstance(output, dict):
                    if "intent" in output or "final_answer" in output:
                        final_state = output

        # ── After stream finishes ────────────────────────────────────────
        if final_state:
            yield metadata_event(
                intent=final_state.get("intent", "unknown"),
                emotion_label=final_state.get("emotion_label", "neutral"),
                emotion_score=final_state.get("emotion_score", 0.0),
            )

            if final_state.get("escalate"):
                yield escalate_event(
                    reason=final_state.get("escalation_reason", ""),
                    answer=final_state.get("final_answer", ""),
                )

            full_answer = final_state.get("final_answer") or "".join(collected_tokens)

            yield done_event(
                answer=full_answer,
                session_id=session_id,
                username=username,
                intent=final_state.get("intent", "unknown"),
                emotion_label=final_state.get("emotion_label", "neutral"),
                emotion_score=final_state.get("emotion_score", 0.0),
                escalated=final_state.get("escalate", False),
                is_show=True,
                is_sync=True,
            )
        else:

            yield done_event(
                answer="".join(collected_tokens),
                session_id=session_id,
                username=username,
                intent="unknown",
                emotion_label="neutral",
                emotion_score=0.0,
                escalated=False,
                is_show=True,
                is_sync=True,
            )

    except Exception as e:
        logger.error(f"Streaming error user={username}: {e}", exc_info=True)
        yield error_event(str(e))