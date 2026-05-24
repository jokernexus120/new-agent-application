import logging
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from models.schemas import IntentResult
from utils.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

INTENT_SYSTEM_PROMPT = load_prompt("intent")


class IntentAnalyzer:
    def __init__(self, llm: ChatOpenAI):
        # Bind structured output so the LLM returns IntentResult directly
        self._structured_llm = llm.with_structured_output(
            IntentResult,
            method="json_mode",   # or "function_calling" depending on model support
        )

    async def analyze(self, user_input: str, history: List[Dict[str, Any]]) -> IntentResult:
        """
        Run intent classification + emotion detection in one LLM call.
        history: list of {"role": "user"|"assistant", "content": str}
        """
        messages = [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            *history[-10:],
            {"role": "user", "content": user_input},
        ]

        try:
            result: IntentResult = await self._structured_llm.ainvoke(messages)
            logger.info(
                f"Intent={result.intent} emotion={result.emotion_label}"
                f"({result.emotion_score:.2f}) escalate={result.escalate}"
            )
            return result

        except Exception as e:
            logger.error(f"Intent analysis error: {e}")
            return IntentResult(intent="common_talk")
