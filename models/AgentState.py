from typing import Annotated, List, Dict, Any, Literal, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from models.schemas import ExecutionPlan   # NEW


class AgentState(TypedDict):
    """Shared state passed between all agents in the graph."""
    messages: Annotated[List[Dict], add_messages]  # Conversation history
    username: str
    session_id: str
    thread_id: str

    # Routing decisions
    current_agent: Literal["supervisor", "product", "policy", "order", "escalation", "common", "FINISHED"]

    intent: str
    emotion_label: str
    emotion_score: float

    # Tool results (populated by specialist agents)
    tool_results: Dict[str, Any]

    # Response generation
    final_answer: str

    # Escalation tracking
    escalate: bool
    escalation_reason: str
    execute_count: int
    execution_plan: Optional[dict]