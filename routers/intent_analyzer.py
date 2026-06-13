import logging
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from models.schemas import IntentResult
from utils.prompt_loader import load_prompt

logger = logging.getLogger(__name__)
INTENT_SYSTEM_PROMPT = load_prompt("intent")


class IntentAnalyzer:
    def __init__(self, llm: ChatOpenAI):
        self._structured_llm = llm.with_structured_output(
            IntentResult,
            method="json_mode",
        )

    async def analyze(self, user_input: str, history: List[Dict[str, Any]]) -> IntentResult:

        # 获取最近2个用户消息（只保留user角色，保持顺序）
        recent_user_messages = [
            msg for msg in history
            if msg.get("role") == "user"
        ][-2:]  # 最后2个用户消息

        # 构建消息列表
        messages = [
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            *recent_user_messages,  # 展开用户消息
            {"role": "user", "content": user_input},
        ]

        try:
            result: IntentResult = await self._structured_llm.ainvoke(
                messages,
                config={"run_name": "IntentAnalyzer"}  # ← only change
            )
            # Normalise: if sub_intents is empty, seed it from primary intent
            if not result.sub_intents:
                result.sub_intents = [result.intent]
                result.intent_descriptions = [user_input]

            logger.info(
                f"Intent={result.intent} sub_intents={result.sub_intents} "
                f"emotion={result.emotion_label}({result.emotion_score:.2f}) "
                f"escalate={result.escalate}"
            )
            return result
        except Exception as e:
            logger.error(f"Intent analysis error: {e}")
            return IntentResult(
                intent="common_talk",
                sub_intents=["common_talk"],
                intent_descriptions=[user_input],
            )