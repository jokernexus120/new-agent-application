from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal
from typing import List

class ChatRequest(BaseModel):
    username: str
    session_id: Optional[str]
    message: str

class AgentResponse(BaseModel):
    username: str
    session_id: str
    intent:str
    emotion_label: str
    emotion_score: float
    escalated: bool
    answer: str
    tool_data: Optional[Dict[str, Any]] = None
    is_show: bool
    is_sync: bool

class IntentResult(BaseModel):
    intent: Literal[
        "product_recommendation",
        "policy_consult",
        "order_query",
        "human_escalate",
        "common_talk"
    ]
    emotion_label: Literal["neutral", "happy", "confused", "frustrated", "angry", "urgent"] = "neutral"
    emotion_score: float = Field(ge=0.0, le=1.0, default=0.0)
    escalate: bool = False
    escalation_reason: str = ""
    extracted_params: Dict[str, Any] = Field(default_factory=dict)


class HumanEventExtraction(BaseModel):
    facts: List[str] = Field(description="Confirmed outcomes decided by the human agent")
    state_changes: List[str] = Field(description="System state changes triggered")
    constraints: List[str] = Field(description="Constraints AI must respect in future")
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence that extracted facts are explicitly confirmed"
    )



class HumanSessionClosedRequest(BaseModel):
    username: str
    session_id: str
    start_id: int
    last_id: int
    message_id: int
    event_id: int
    closed_by: Optional[str] = None
    closed_at: Optional[int] = None