"""Prometheus metrics for the agent harness."""

from prometheus_client import Counter, Histogram, Gauge, Info

# ── Agent-level metrics ────────────────────────────────────────────────────

agent_request_total = Counter(
    "agent_request_total",
    "Total number of agent requests",
    ["intent", "status"],
)

agent_request_duration_seconds = Histogram(
    "agent_request_duration_seconds",
    "Agent request latency in seconds",
    ["intent", "status"],
    buckets=[0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 60.0],
)

agent_token_total = Counter(
    "agent_token_total",
    "Total LLM tokens consumed by agent requests",
    ["intent"],
)

agent_cost_cny_total = Counter(
    "agent_cost_cny_total",
    "Total LLM cost in CNY",
    ["intent"],
)

agent_escalation_total = Counter(
    "agent_escalation_total",
    "Total number of escalations to human agents",
    ["intent"],
)

# ── Tool-level metrics ─────────────────────────────────────────────────────

tool_request_total = Counter(
    "tool_request_total",
    "Total number of tool invocations",
    ["tool", "status"],
)

tool_request_duration_seconds = Histogram(
    "tool_request_duration_seconds",
    "Tool invocation latency in seconds",
    ["tool", "status"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
)

tool_circuit_breaker_state = Gauge(
    "tool_circuit_breaker_state",
    "Circuit breaker state: 0=closed, 1=open, 0.5=half_open",
    ["tool"],
)

# ── Service info ───────────────────────────────────────────────────────────

service_info = Info(
    "agent_service_info",
    "Agent service build information",
)


def set_service_info(version: str = "unknown") -> None:
    """Record static service metadata."""
    service_info.info({"version": version})
