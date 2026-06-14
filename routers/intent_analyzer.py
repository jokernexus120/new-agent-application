import logging
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from models.schemas import IntentResult
from utils.prompt_loader import load_prompt

logger = logging.getLogger(__name__)
INTENT_SYSTEM_PROMPT = load_prompt("intent")


class IntentAnalyzer:
    def __init__(self, llm: ChatOpenAI):
        self._structured_llm = llm.with_structured_output(
            IntentResult,
            method="function_calling",  # stronger structural guidance than json_mode
        )



    async def analyze(self, user_input: str, history: List[Dict[str, Any]]) -> IntentResult:

        # Keep only the last 2 user messages as context
        recent_user_messages = [
            msg for msg in history
            if isinstance(msg, dict) and msg.get("role") == "user"
        ][-2:]

        # Build messages with LangChain objects to avoid unhashable-dict issues
        messages: List[Any] = [SystemMessage(content=INTENT_SYSTEM_PROMPT)]
        for msg in recent_user_messages:
            messages.append(HumanMessage(content=msg.get("content", "")))
        messages.append(HumanMessage(content=user_input))

        try:
            result: IntentResult = await self._structured_llm.ainvoke(
                messages,
                config={"run_name": "IntentAnalyzer"}
            )

            logger.info(
                f"Intent={result.intent} sub_intents={result.sub_intents} "
                f"emotion={result.emotion_label}({result.emotion_score:.2f}) "
                f"escalate={result.escalate}"
            )
            return result
        except Exception as e:
            logger.error(f"Intent analysis error: {e}", exc_info=True)
            return IntentResult(
                intent="common_talk",
                sub_intents=["common_talk"],
                intent_descriptions=[user_input],
            )