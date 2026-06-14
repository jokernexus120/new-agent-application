"""Production-grade tool harness with timeout and circuit breaker."""

import asyncio
import logging
import time
from enum import Enum
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel

from harness.metrics import (
    tool_request_total,
    tool_request_duration_seconds,
    tool_circuit_breaker_state,
)

logger = logging.getLogger(__name__)


class ToolStatus(str, Enum):
    """Outcome of a tool invocation."""

    SUCCESS = "success"
    EMPTY = "empty"
    TIMEOUT = "timeout"
    SERVICE_ERROR = "service_error"
    CIRCUIT_OPEN = "circuit_open"


class ToolResult(BaseModel):
    """Structured result returned by every tool call."""

    status: ToolStatus
    data: Any = None
    error: str = ""
    latency_ms: int = 0


class CircuitBreaker:
    """Simple in-memory circuit breaker for async tool calls."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures = 0
        self.last_failure_time: Optional[float] = None
        self.state = "closed"  # closed / open / half_open

    def record_success(self) -> None:
        self.failures = 0
        if self.state != "closed":
            logger.info(f"Circuit breaker {self.name} closed")
        self.state = "closed"
        tool_circuit_breaker_state.labels(tool=self.name).set(0)

    def record_failure(self) -> None:
        self.failures += 1
        self.last_failure_time = time.time()
        if self.failures >= self.failure_threshold and self.state != "open":
            self.state = "open"
            tool_circuit_breaker_state.labels(tool=self.name).set(1)
            logger.warning(
                f"Circuit breaker opened for {self.name} "
                f"after {self.failures} failures"
            )

    @property
    def is_open(self) -> bool:
        if self.state != "open":
            return False
        if time.time() - self.last_failure_time > self.recovery_timeout:
            logger.info(f"Circuit breaker {self.name} entering half-open state")
            self.state = "half_open"
            tool_circuit_breaker_state.labels(tool=self.name).set(0.5)
            return False
        return True


class ToolHarness:
    """Wraps async tool calls with timeout, circuit breaker and structured errors."""

    def __init__(self, default_timeout: float = 3.0):
        self.default_timeout = default_timeout
        self.breakers: Dict[str, CircuitBreaker] = {}

    def register(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> "ToolHarness":
        self.breakers[name] = CircuitBreaker(
            name, failure_threshold, recovery_timeout
        )
        return self

    async def call(
        self,
        name: str,
        fn: Callable[..., Any],
        *args,
        timeout: Optional[float] = None,
        empty_check: Optional[Callable[[Any], bool]] = None,
        **kwargs,
    ) -> ToolResult:
        timeout = timeout or self.default_timeout
        breaker = self.breakers.get(name)

        if breaker and breaker.is_open:
            tool_request_total.labels(tool=name, status=ToolStatus.CIRCUIT_OPEN.value).inc()
            return ToolResult(
                status=ToolStatus.CIRCUIT_OPEN,
                error=f"{name} service temporarily unavailable",
            )

        start = time.perf_counter()
        try:
            async with asyncio.timeout(timeout):
                data = await fn(*args, **kwargs)
            latency_ms = int((time.perf_counter() - start) * 1000)

            if empty_check and empty_check(data):
                tool_request_total.labels(tool=name, status=ToolStatus.EMPTY.value).inc()
                tool_request_duration_seconds.labels(
                    tool=name, status=ToolStatus.EMPTY.value
                ).observe(latency_ms / 1000.0)
                return ToolResult(
                    status=ToolStatus.EMPTY, data=data, latency_ms=latency_ms
                )

            if breaker:
                breaker.record_success()

            tool_request_total.labels(tool=name, status=ToolStatus.SUCCESS.value).inc()
            tool_request_duration_seconds.labels(
                tool=name, status=ToolStatus.SUCCESS.value
            ).observe(latency_ms / 1000.0)
            return ToolResult(
                status=ToolStatus.SUCCESS, data=data, latency_ms=latency_ms
            )

        except asyncio.TimeoutError:
            if breaker:
                breaker.record_failure()
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.warning(
                f"Tool {name} timeout after {timeout}s (latency={latency_ms}ms)"
            )
            tool_request_total.labels(tool=name, status=ToolStatus.TIMEOUT.value).inc()
            tool_request_duration_seconds.labels(
                tool=name, status=ToolStatus.TIMEOUT.value
            ).observe(latency_ms / 1000.0)
            return ToolResult(
                status=ToolStatus.TIMEOUT,
                error=f"{name} timeout after {timeout}s",
                latency_ms=latency_ms,
            )

        except Exception as e:
            if breaker:
                breaker.record_failure()
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.error(
                f"Tool {name} error: {e} (latency={latency_ms}ms)", exc_info=True
            )
            tool_request_total.labels(tool=name, status=ToolStatus.SERVICE_ERROR.value).inc()
            tool_request_duration_seconds.labels(
                tool=name, status=ToolStatus.SERVICE_ERROR.value
            ).observe(latency_ms / 1000.0)
            return ToolResult(
                status=ToolStatus.SERVICE_ERROR,
                error=str(e),
                latency_ms=latency_ms,
            )


_tool_harness: Optional[ToolHarness] = None


def init_tool_harness(default_timeout: float = 3.0) -> ToolHarness:
    """Initialize the global tool harness. Must be called before any request."""
    global _tool_harness
    _tool_harness = ToolHarness(default_timeout)
    return _tool_harness


def get_tool_harness() -> ToolHarness:
    """Return the initialized global tool harness."""
    if _tool_harness is None:
        raise RuntimeError(
            "ToolHarness not initialized. Call init_tool_harness() first."
        )
    return _tool_harness
