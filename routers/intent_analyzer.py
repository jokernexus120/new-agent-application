import logging
import asyncio
import time

from typing import Optional, Dict, Any, List, Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from models.schemas import IntentResult
from utils.prompt_loader import load_prompt
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
    RetryError
)
import logging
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

    # ==================== 重试逻辑 ====================

    @retry(
        stop=stop_after_attempt(3),  # 最多重试3次（总共4次调用）
        wait=wait_exponential(multiplier=0.5, min=0.5, max=2.0),  # 0.5s, 1s, 2s
        retry=retry_if_exception_type((
                asyncio.TimeoutError,
                ConnectionError,
                TimeoutError,
                # 可根据实际LLM SDK调整
                # openai.RateLimitError,
                # openai.APIConnectionError,
        )),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True  # 所有重试失败后抛出RetryError
    )
    async def _analyze_with_retry(self, user_input: str, history: List[Dict[str, Any]]) -> IntentResult:
        """
        带重试的LLM调用
        仅对可恢复的错误进行重试
        """
        # 构建消息（同原逻辑）
        recent_user_messages = [
            msg for msg in history
            if isinstance(msg, dict) and msg.get("role") == "user"
        ][-2:]

        messages = [SystemMessage(content=INTENT_SYSTEM_PROMPT)]
        for msg in recent_user_messages:
            messages.append(HumanMessage(content=msg.get("content", "")))
        messages.append(HumanMessage(content=user_input))

        # 单次调用超时（比总超时短）
        call_timeout = 2.5
        try:
            result = await asyncio.wait_for(
                self._structured_llm.ainvoke(
                    messages,
                    config={"run_name": "IntentAnalyzer"}
                ),
                timeout=call_timeout
            )

            # 类型检查和基本验证
            if not isinstance(result, IntentResult):
                # 如果返回的是dict，尝试转换
                if isinstance(result, dict):
                    result = IntentResult(**result)
                else:
                    raise ValueError(f"Unexpected result type: {type(result)}")

            return result

        except asyncio.TimeoutError:
            logger.warning(f"LLM call timeout after {call_timeout}s, will retry if eligible")
            raise  # 重试装饰器会捕获

        except Exception as e:
            # 记录错误但保留给重试装饰器处理
            logger.warning(f"LLM call failed: {e}")
            raise

    # ==================== 熔断器 ====================

    def _is_circuit_open(self) -> bool:
        """检查熔断器是否打开"""
        state = self._circuit_breaker["state"]

        if state == "closed":
            return False

        if state == "open":
            # 检查是否到了恢复时间
            if time.time() - self._circuit_breaker["last_failure_time"] >= self._circuit_breaker["timeout"]:
                logger.info("Circuit breaker transitioning from OPEN to HALF-OPEN")
                self._circuit_breaker["state"] = "half-open"
                self._circuit_breaker["successes"] = 0
                return False
            return True

        # half-open状态允许尝试
        return False

    def _record_failure(self):
        """记录失败（用于熔断器）"""
        cb = self._circuit_breaker
        cb["failures"] += 1
        cb["last_failure_time"] = time.time()

        if cb["state"] == "closed" and cb["failures"] >= cb["threshold"]:
            logger.warning(f"Circuit breaker opening after {cb['failures']} failures")
            cb["state"] = "open"
        elif cb["state"] == "half-open":
            # half-open状态下失败，立即重新打开
            logger.warning("Circuit breaker re-opening after half-open failure")
            cb["state"] = "open"
            cb["last_failure_time"] = time.time()

    def _record_success(self):
        """记录成功（用于熔断器恢复）"""
        cb = self._circuit_breaker
        cb["failures"] = 0  # 重置失败计数

        if cb["state"] == "half-open":
            cb["successes"] += 1
            if cb["successes"] >= cb["half_open_threshold"]:
                logger.info("Circuit breaker closing after successful calls")
                cb["state"] = "closed"
                cb["successes"] = 0

    # ==================== 降级链 ====================

    async def _fallback_chain(self, user_input: str, reason: str) -> IntentResult:
        """
        多级降级策略：
        1. 缓存命中（如果有）
        2. 规则匹配
        3. 默认值
        """
        logger.info(f"Executing fallback chain due to: {reason}")

        # Level 1: 尝试从缓存获取（如果有实现）
        cached = await self._get_cached_result(user_input)
        if cached:
            logger.info("Fallback: cache hit")
            return cached

        # Level 2: 规则匹配
        rule_result = self._rule_based_analyze(user_input)
        if rule_result:
            logger.info("Fallback: rule match")
            return rule_result

        # Level 3: 默认值
        logger.info("Fallback: using default")
        return IntentResult(
            intent="common_talk",
            sub_intents=["common_talk"],
            intent_descriptions=[user_input],
            emotion_label="neutral",
            emotion_score=0.0,
            escalate=False,
            escalation_reason=f"fallback_{reason}"
        )

    async def _get_cached_result(self, user_input: str) -> Optional[IntentResult]:
        """缓存查询（示例，可根据实际缓存实现）"""
        # 如果有Redis/内存缓存，在这里实现
        # 这里只是一个占位
        return None

    def _rule_based_analyze(self, user_input: str) -> Optional[IntentResult]:
        """
        基于规则的快速匹配（作为降级方案）
        """
        user_input_lower = user_input.lower()

        # 简单关键词匹配
        keywords = {
            "product_recommendation": ["推荐", "建议", "什么产品", "哪个"],
            "order_query": ["订单", "购买", "下单"],
            "policy_consult": ["政策", "规则", "制度"],
            "human_escalate": ["人工", "客服", "投诉"],
        }

        for intent, words in keywords.items():
            if any(word in user_input_lower for word in words):
                return IntentResult(
                    intent=intent,  # type: ignore
                    sub_intents=[intent],  # type: ignore
                    intent_descriptions=[user_input],
                    emotion_label="neutral",
                    emotion_score=0.0,
                    escalate=(intent == "human_escalate")
                )

        return None

    # ==================== 结果验证与修复 ====================

    def _is_result_valid(self, result: IntentResult) -> bool:
        """
        验证结果是否语义有效
        """
        if not result:
            return False

        # 情绪分数与标签匹配检查
        if result.emotion_label in ["angry", "frustrated", "urgent"] and result.emotion_score < 0.5:
            logger.warning(f"Emotion mismatch: {result.emotion_label} with score {result.emotion_score}")
            return False

        # escalate必须有理由
        if result.escalate and not result.escalation_reason:
            logger.warning("Escalate is True but no reason provided")
            return False

        # sub_intents 和 descriptions 长度一致
        if len(result.sub_intents) != len(result.intent_descriptions):
            logger.warning(
                f"Length mismatch: sub_intents={len(result.sub_intents)}, descriptions={len(result.intent_descriptions)}")
            return False

        # 检查必需字段
        if not result.intent:
            return False

        return True

    def _repair_result(self, result: IntentResult, user_input: str) -> Optional[IntentResult]:
        """
        尝试修复无效结果
        """
        try:
            # 修复长度问题（原model_validator会处理）
            # 但这里再补一层保险
            if len(result.sub_intents) != len(result.intent_descriptions):
                n = len(result.sub_intents)
                if n == 0:
                    result.sub_intents = ["common_talk"]
                    result.intent_descriptions = [user_input]
                else:
                    if len(result.intent_descriptions) < n:
                        result.intent_descriptions.extend([user_input] * (n - len(result.intent_descriptions)))
                    else:
                        result.intent_descriptions = result.intent_descriptions[:n]

            # 修复空intent
            if not result.intent:
                result.intent = result.sub_intents[0] if result.sub_intents else "common_talk"

            return result

        except Exception as e:
            logger.error(f"Result repair failed: {e}")
            return None

    # ==================== 监控指标 ====================

    def get_metrics(self) -> Dict[str, Any]:
        """获取当前指标（用于监控）"""
        cb = self._circuit_breaker
        return {
            "circuit_breaker_state": cb["state"],
            "circuit_breaker_failures": cb["failures"],
            "circuit_breaker_successes": cb["successes"],
            "last_failure_time": cb["last_failure_time"],
        }