# routers/human_history_sync.py

# routers/human_history_sync.py

import logging
from typing import Dict, Any, List, Optional
import uuid
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langchain_openai import ChatOpenAI
from langchain_core.messages import RemoveMessage
from tools.api_tools import _post
from tools.api_tools import _get
from utils.logger import trace_id_var
from config.config import Config

from models.schemas import HumanEventExtraction
from utils.prompt_loader import load_prompt
import json
logger = logging.getLogger(__name__)

JAVA_API_BASE = Config.JAVA_API_BASE
JAVA_API_TOKEN = Config.JAVA_API_TOKEN


ESCALATION_SYSTEM_PROMPT = load_prompt("escalation_extraction")

class HumanHistorySync:
    """
    Syncs human agent conversation into Python checkpoint from Java API.
    - Clears checkpoint first
    - Stores messages as 'user' or 'human_agent'
    - Runtime conversion (human_agent → system) is done elsewhere
    """

    def __init__(self, checkpointer: AsyncPostgresSaver,llm: ChatOpenAI,
        graph=None, max_messages: int = 100, confidence_threshold: float=0.8):
        self.checkpointer = checkpointer
        self.llm = llm
        self.graph = graph
        self.max_messages = max_messages  # limit for LLM context
        self.extractor = llm.with_structured_output(HumanEventExtraction)
        self.confidence_threshold = confidence_threshold

    async def sync_all_from_start_id(self, session_id: str, username: str,start_id: int,  trace_id: Optional[str] = None) -> None:
        """
        Clears checkpoint and loads messages from Java API.
        """
        trace_id = trace_id_var.set(trace_id or str(uuid.uuid4()))
        thread_id = f"{username}:{session_id}"
        logger.info(f"Syncing messages for session {session_id} into checkpoint")

        try:
            # 1️⃣ Fetch all messages from Java API
            data = await _get(f"/messages/{session_id}", None)
            if not data:
                logger.warning(f"No messages returned from Java for session {session_id}")
                # Clear checkpoint anyway
                await self._clear_checkpoint(thread_id)
                return

            all_messages = data.get("messages", [])
            # 2️⃣ Optional: keep only last N messages for LLM context
            limited_messages = all_messages[-self.max_messages :]

            # 3️⃣ Format messages for checkpoint
            formatted = self._format_messages(limited_messages)

            # 4️⃣ Clear existing checkpoint
            await self._clear_checkpoint(thread_id)

            # 5️⃣ Write new messages to checkpoint
            await self._write_to_checkpoint(thread_id, formatted)

            logger.info(f"Synced {len(formatted)} messages into checkpoint for session {session_id}")

        except Exception as e:
            logger.error(f"Failed to sync messages from Java: {e}")
        finally:
            trace_id_var.reset(trace_id)



    async def _fetch_from_java_via_start_id(self, session_id: str, start_id: int) -> List[Dict[str, Any]]:
        """
        Fetch all messages for a session from Java API.
        """

        data = await _get(f"/conversations/messages/{session_id}/{start_id}", None)
        return data.get("messages", [])


    async def _extract_escalation_message_from_java_via_start_id(
            self, username: str, session_id: str, start_id: int, last_id: int, message_id : int,event_id :int, trace_id: Optional[str] = None
    ) -> dict:
        """
        Fetch conversation from Java, extract escalation event via LLM,
        then post the result back to Java.
        """
        token = trace_id_var.set(trace_id or str(uuid.uuid4()))
        try:

            data = await _get(f"/extract/messages/{session_id}/{start_id}/{last_id}", None)

            conversations = data.get("conversation", [])
            if not conversations:
                return {"status": "skipped", "event": None}
            start_id = data.get("start_id", 0)
            last_id = data.get("last_id", 0)

            messages = [
                {"role": "system", "content": ESCALATION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"conversation": conversations},
                        ensure_ascii=False
                    )
                }
            ]

            event = await self.extractor.ainvoke(messages)

            status = "confirmed"
            if event.confidence < self.confidence_threshold:
                status = "pending_review"

            system_message = self.build_system_message(event)
            system_content = system_message["content"]
            messages = [system_message]

            body = {
                "session_id": session_id,
                "username": username,
                "event_type": "HUMAN_SESSION_SUMMARY",
                "start_id": start_id,
                "last_id": last_id,
                "facts": event.facts,
                "state_changes": event.state_changes,
                "constraints": event.constraints,
                "confidence": float(event.confidence),
                "source": "system",
                "system_content": system_content,
                "message_id": message_id,
                "event_id": event_id
            }
            body = {k: v for k, v in body.items() if v is not None}

            result = await _post("/receiveSessionSystemEvent", body)
            logger.info(f"Posted escalation event to Java, result: {result}, session: {session_id}, user: {username}")

            thread_id = f"{username}:{session_id}"

            await self._add_to_checkpoint(thread_id, messages)

            return {
                "status": status,
                "event": event
            }

        except Exception as e:
            logger.error(f"Failed to extract escalation message from Java: {e}")
        finally:
            trace_id_var.reset(token)


    def build_system_message(self,event: HumanEventExtraction) -> dict:
        lines = [
            "SYSTEM_EVENT: Human agent intervention completed and is authoritative."
        ]

        if event.facts:
            lines.append(f"FACTS_CONFIRMED: {', '.join(event.facts)}.")

        if event.state_changes:
            lines.append(f"STATE_CHANGE: {', '.join(event.state_changes)}.")

        if event.constraints:
            lines.append(f"CONSTRAINTS_ENFORCED: {', '.join(event.constraints)}.")

        return {
            "role": "system",
            "content": "".join(lines)
        }



    def _format_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Format raw messages into checkpoint-safe structure.
        Roles: 'user' or 'human_agent'
        """
        formatted: List[Dict[str, Any]] = []

        for msg in messages:

            role = msg["role"]

            formatted.append(
                {
                    "role": role,
                    "content": msg["content"],
                    "timestamp": msg.get("timestamp", "unknown"),
                    "agent_name": msg.get("sender_name") if msg["role"] == "human_agent" else None,
                }
            )
        return formatted

    async def _clear_checkpoint(self, thread_id: str) -> None:
        """
        Clear all messages in the checkpoint for the thread.
        """
        """Clear all messages in the checkpoint for the thread."""
        if self.graph is None:
            return

        config = {"configurable": {"thread_id": thread_id}}
        state = await self.graph.aget_state(config)
        if state:
            existing = state.values.get("messages", [])
            if existing:
                remove_ops = [RemoveMessage(id=m.id) for m in existing if hasattr(m, "id")]
                await self.graph.aupdate_state(config, {"messages": remove_ops}, as_node="__start__")
        logger.info(f"Cleared checkpoint for thread {thread_id}")


    async def _write_to_checkpoint(self, thread_id: str, messages: List[Dict[str, Any]]) -> None:
        """Overwrite checkpoint — clear existing messages then write new ones."""
        if not messages or self.graph is None:
            return

        config = {"configurable": {"thread_id": thread_id}}

        # Step 1 — fetch existing messages to get their IDs
        state = await self.graph.aget_state(config)
        if state:
            existing = state.values.get("messages", [])
            # Step 2 — delete each existing message by ID using RemoveMessage
            if existing:
                remove_ops = [RemoveMessage(id=m.id) for m in existing if hasattr(m, "id")]
                await self.graph.aupdate_state(config, {"messages": remove_ops}, as_node="__start__")

        # Step 3 — write new messages
        await self.graph.aupdate_state(config, {"messages": messages}, as_node="__start__")
        logger.info(f"_write_to_checkpoint done, thread_id={thread_id}, wrote {len(messages)} messages")





    async def _add_to_checkpoint(self, thread_id: str, messages: List[Dict[str, Any]]) -> None:
        """
        Append new messages to existing checkpoint messages without overwriting.
        """
        """Append new messages to existing checkpoint without overwriting."""
        if not messages or self.graph is None:
            return

        config = {"configurable": {"thread_id": thread_id}}

        # aupdate_state handles all internal versioning automatically
        await self.graph.aupdate_state(config, {"messages": messages}, as_node="__start__")
        logger.info(f"_add_to_checkpoint done, thread_id={thread_id}, added {len(messages)} messages")


