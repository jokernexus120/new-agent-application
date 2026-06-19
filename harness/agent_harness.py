"""Agent harness: production-grade runtime wrapper around the LangGraph agent."""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional
import traceback
from langchain_core.messages import BaseMessage, HumanMessage

from models.schemas import AgentResponse, ChatRequest, SSEEvent, error_event
from utils.stream_runner import run_agent_streaming
from utils.token_tracker import TokenCostCallback
from harness.metrics import (
    agent_request_total,
    agent_request_duration_seconds,
    agent_token_total,
    agent_cost_cny_total,
    agent_escalation_total,
)

logger = logging.getLogger(__name__)


@dataclass
class AgentHarnessResult:
    """Result of a single agent run, including fallback metadata."""

    success: bool
    response: Optional[AgentResponse] = None
    error_message: str = ""
    latency_ms: int = 0
    token_summary: Optional[Dict[str, Any]] = None


class InputGuardrail:
    """Lightweight pre-run checks on the user message."""

    def __init__(self, max_length: int = 4000):
        self.max_length = max_length

    def check(self, message: str) -> tuple[bool, str]:
        if not message or not message.strip():
            return False, "消息不能为空，请重新输入。"
        if len(message) > self.max_length:
            return False, f"消息过长（超过 {self.max_length} 字符），请缩短后重试。"
        return True, ""


class OutputGuardrail:
    """Lightweight post-run checks on the generated answer."""

    def __init__(self, max_length: int = 8000):
        self.max_length = max_length

    def check(self, answer: str) -> tuple[bool, str]:
        if not answer or not answer.strip():
            return False, "抱歉，没有生成有效回答，请重试。"
        if len(answer) > self.max_length:
            truncated = answer[: self.max_length] + "\n\n[回答过长，已截断]"
            return True, truncated
        return True, answer


class AgentHarness:
    """Wraps the LangGraph agent with timeout, guardrails, and fallback handling."""

    def __init__(
        self,
        agent_graph: Any,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.agent_graph = agent_graph
        self.config = config or {}
        self.total_timeout = float(self.config.get("total_timeout", 1000.0))
        self.input_guardrail = InputGuardrail(
            max_length=int(self.config.get("max_input_length", 4000))
        )
        self.output_guardrail = OutputGuardrail(
            max_length=int(self.config.get("max_output_length", 8000))
        )

    async def run(self, request: ChatRequest) -> AgentHarnessResult:
        """Run the agent synchronously and return a response or fallback."""
        start = time.perf_counter()
        token_tracker = TokenCostCallback()

        # ── Input guardrail ───────────────────────────────────────────────
        ok, msg = self.input_guardrail.check(request.message)
        if not ok:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.warning(f"Input guardrail blocked request: {msg}")
            self._record_metrics(
                intent="unknown",
                status="guardrail",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=False,
            )
            return AgentHarnessResult(
                success=False,
                error_message=msg,
                latency_ms=latency_ms,
            )

        session_id = request.session_id or "default"
        thread_id = f"{request.username}:{session_id}"
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "username": request.username,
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

        try:
            # ── Run graph with total timeout ──────────────────────────────
            async with asyncio.timeout(self.total_timeout):
                final_state = await self.agent_graph.ainvoke(
                    initial_state, config=config
                )

            answer = self._extract_answer(final_state)

            # ── Output guardrail ──────────────────────────────────────────
            ok, answer = self.output_guardrail.check(answer)
            if not ok:
                latency_ms = int((time.perf_counter() - start) * 1000)
                logger.warning(f"Output guardrail blocked answer: {answer}")
                self._record_metrics(
                    intent=final_state.get("intent", "unknown"),
                    status="guardrail",
                    latency_ms=latency_ms,
                    token_tracker=token_tracker,
                    escalated=False,
                )
                return AgentHarnessResult(
                    success=False,
                    error_message=answer,
                    latency_ms=latency_ms,
                    token_summary=token_tracker.get_summary(),
                )

            latency_ms = int((time.perf_counter() - start) * 1000)
            sources = final_state.get("tool_results", {}).get("policy_sources")
            response = AgentResponse(
                session_id=session_id,
                username=request.username,
                intent=final_state.get("intent", "unknown"),
                emotion_label=final_state.get("emotion_label", "neutral"),
                emotion_score=final_state.get("emotion_score", 0.0),
                escalated=final_state.get("escalate", False),
                answer=answer,
                sources=sources,
                is_show=True,
                is_sync=True,
            )

            self._record_metrics(
                intent=response.intent,
                status="success",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=response.escalated,
            )
            self._log_success(request, response, latency_ms, token_tracker)

            return AgentHarnessResult(
                success=True,
                response=response,
                latency_ms=latency_ms,
                token_summary=token_tracker.get_summary(),
            )

        except asyncio.TimeoutError:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.warning(
                f"Agent run timeout for user={request.username} "
                f"session={session_id} latency={latency_ms}ms"
            )
            self._record_metrics(
                intent="unknown",
                status="timeout",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=False,
            )
            return AgentHarnessResult(
                success=False,
                error_message="请求处理超时，请重试或联系人工客服。",
                latency_ms=latency_ms,
                token_summary=token_tracker.get_summary(),
            )

        except Exception as e:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.error(
                f"Agent run failed for user={request.username} "
                f"session={session_id}: {e}",
                exc_info=True,
            )
            self._record_metrics(
                intent="unknown",
                status="error",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=False,
            )
            return AgentHarnessResult(
                success=False,
                error_message="服务暂时异常，请重试。",
                latency_ms=latency_ms,
                token_summary=token_tracker.get_summary(),
            )

    async def run_stream(
        self, request: ChatRequest
    ) -> AsyncIterator[SSEEvent]:
        """Run the agent in streaming mode with timeout and error handling."""
        start = time.perf_counter()
        token_tracker = TokenCostCallback()

        # ── Input guardrail ───────────────────────────────────────────────
        ok, msg = self.input_guardrail.check(request.message)
        if not ok:
            logger.warning(f"Input guardrail blocked streaming request: {msg}")
            self._record_metrics(
                intent="streaming",
                status="guardrail",
                latency_ms=0,
                token_tracker=token_tracker,
                escalated=False,
            )
            yield error_event(msg)
            return

        session_id = request.session_id or "default"

        try:
            # ── Stream with total timeout ─────────────────────────────────
            async with asyncio.timeout(self.total_timeout):
                async for event in run_agent_streaming(
                    agent_graph=self.agent_graph,
                    username=request.username,
                    session_id=session_id,
                    message=request.message,
                    token_tracker=token_tracker,
                ):
                    yield event

            latency_ms = int((time.perf_counter() - start) * 1000)
            summary = token_tracker.get_summary()
            self._record_metrics(
                intent="streaming",
                status="success",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=False,
            )
            duration = time.perf_counter() - start

            # Log cost summary
            duration_seconds = round(duration, 1)
            logger.info(
                f"Chat cost summary for user={request.username} | user_input={request.message} | duration_seconds={duration_seconds} | summary={summary}",
                extra={"username": request.username, "session_id": session_id}
            )

            logger.info(
                f"Agent stream complete for user={request.username} "
                f"session={session_id} latency={latency_ms}ms "
                f"tokens={summary.get('total_tokens', 0)}",
                extra={
                    "username": request.username,
                    "session_id": session_id,
                    "latency_ms": latency_ms,
                },
            )

        except asyncio.TimeoutError:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.warning(
                f"Agent stream timeout for user={request.username} "
                f"session={session_id} latency={latency_ms}ms"
            )
            self._record_metrics(
                intent="streaming",
                status="timeout",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=False,
            )
            yield error_event("响应超时，请重试或联系人工客服。")

        except Exception as e:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.error(
                f"Agent stream failed for user={request.username} "
                f"session={session_id}: {e}",
                exc_info=True,
            )
            logger.error(
                f"Agent stream failed for user={request.username} "
                f"session={session_id}: {e}\n{traceback.format_exc()}",  # 添加完整堆栈
                exc_info=True,
            )
            self._record_metrics(
                intent="streaming",
                status="error",
                latency_ms=latency_ms,
                token_tracker=token_tracker,
                escalated=False,
            )
            yield error_event("服务暂时异常，请重试。")

    @staticmethod
    def _extract_answer(final_state: Dict[str, Any]) -> str:
        """Extract the final answer from graph state."""
        last_msg = final_state.get("messages", [None])[-1]
        if isinstance(last_msg, dict):
            content = last_msg.get("content", "")
        elif isinstance(last_msg, BaseMessage):
            content = last_msg.content or ""
        else:
            content = str(last_msg) if last_msg is not None else ""
        return final_state.get("final_answer") or content

    @staticmethod
    def _record_metrics(
        intent: str,
        status: str,
        latency_ms: int,
        token_tracker: TokenCostCallback,
        escalated: bool,
    ) -> None:
        """Record Prometheus metrics for a completed or failed request."""
        intent = intent or "unknown"
        status = status or "unknown"
        latency_s = latency_ms / 1000.0
        summary = token_tracker.get_summary()

        agent_request_total.labels(intent=intent, status=status).inc()
        agent_request_duration_seconds.labels(
            intent=intent, status=status
        ).observe(latency_s)

        total_tokens = summary.get("total_tokens", 0) or 0
        total_cost = summary.get("total_cost_cny", 0.0) or 0.0
        agent_token_total.labels(intent=intent).inc(total_tokens)
        agent_cost_cny_total.labels(intent=intent).inc(total_cost)

        if escalated:
            agent_escalation_total.labels(intent=intent).inc()

    @staticmethod
    def _log_success(
        request: ChatRequest,
        response: AgentResponse,
        latency_ms: int,
        token_tracker: TokenCostCallback,
    ) -> None:
        summary = token_tracker.get_summary()
        logger.info(
            f"AgentHarness success user={request.username} "
            f"intent={response.intent} escalated={response.escalated} "
            f"latency={latency_ms}ms tokens={summary.get('total_tokens', 0)}",
            extra={
                "username": request.username,
                "session_id": request.session_id,
                "intent": response.intent,
                "emotion_label": response.emotion_label,
                "emotion_score": response.emotion_score,
                "escalated": response.escalated,
                "latency_ms": latency_ms,
                "total_tokens": summary.get("total_tokens", 0),
                "total_cost_cny": summary.get("total_cost_cny", 0.0),
            },
        )

    @staticmethod
    def to_error_response(
        request: ChatRequest, result: AgentHarnessResult
    ) -> AgentResponse:
        """Convert a failed harness result into a user-facing response."""
        return AgentResponse(
            session_id=request.session_id or "default",
            username=request.username,
            intent="error",
            emotion_label="neutral",
            emotion_score=0.0,
            escalated=True,
            answer=result.error_message,
            is_show=True,
            is_sync=True,
        )
