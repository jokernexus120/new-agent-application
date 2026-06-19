
from typing import Optional, Dict, Any, List, Literal
from pydantic import BaseModel, Field, model_validator, field_validator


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
    sources: Optional[List[Dict[str, Any]]] = None
    is_show: bool
    is_sync: bool

from pydantic import model_validator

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
    sub_intents: List[Literal[
        "product_recommendation",
        "policy_consult",
        "order_query",
        "human_escalate",
        "common_talk",
    ]] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    intent_descriptions: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def fix_descriptions_length(self) -> "IntentResult":
        n = len(self.sub_intents)
        if len(self.intent_descriptions) < n:
            self.intent_descriptions += [""] * (n - len(self.intent_descriptions))
        else:
            self.intent_descriptions = self.intent_descriptions[:n]
        return self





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



# ... existing models unchanged ...

class SubTask(BaseModel):
    """A single unit of work derived from one detected intent."""
    intent: Literal[
        "product_recommendation",
        "policy_consult",
        "order_query",
        "human_escalate",
        "common_talk",
    ]
    agent: Literal["product", "policy", "order", "escalation", "common"]
    description: str = ""          # what the user wants from this subtask
    reason: str = ""          # what the reason for this  intent
    result: Optional[str] = None   # filled in after the agent runs
    execute_count: int = 0


class ExecutionPlan(BaseModel):
    """Ordered list of subtasks produced by the intent analyzer."""
    sub_tasks: List[SubTask] = Field(default_factory=list)
    current_index: int = 0         # which subtask is running now
    collected_results: List[str] = Field(default_factory=list)

    @property
    def is_done(self) -> bool:
        return self.current_index >= len(self.sub_tasks)

    @property
    def current_task(self) -> Optional[SubTask]:
        if self.is_done:
            return None
        return self.sub_tasks[self.current_index]


    def advance(self, result: str) -> None:
        if self.is_done:
            return

        task = self.current_task  # use current safely

        # save result
        task.result = result
        task.execute_count += 1

        # collect result safely
        if len(self.collected_results) <= self.current_index:
            self.collected_results.append(result)
        else:
            self.collected_results[self.current_index] = result

        # move forward ONCE
        self.current_index += 1













# ── Add to bottom of models/schemas.py ────────────────────────────────────
from typing import Literal

class SSEEvent(BaseModel):
    event: Literal["token", "metadata", "escalate", "error", "done"]
    data: dict

def token_event(delta: str) -> SSEEvent:
    return SSEEvent(event="token", data={"delta": delta})

def metadata_event(intent: str, emotion_label: str, emotion_score: float) -> SSEEvent:
    return SSEEvent(event="metadata", data={
        "intent": intent,
        "emotion_label": emotion_label,
        "emotion_score": emotion_score,
    })

def escalate_event(reason: str, answer: str) -> SSEEvent:
    return SSEEvent(event="escalate", data={
        "escalated": True,
        "reason": reason,
        "answer": answer,
    })

def done_event(
    answer: str,
    session_id: str,
    username: str,
    intent: str,
    emotion_label: str,
    emotion_score: float,
    escalated: bool,
    is_show: bool = True,
    is_sync: bool = True,
    sources: Optional[List[Dict[str, Any]]] = None,
) -> SSEEvent:
    return SSEEvent(event="done", data={
        "answer": answer,
        "session_id": session_id,
        "username": username,
        "intent": intent,
        "emotion_label": emotion_label,
        "emotion_score": emotion_score,
        "escalated": escalated,
        "is_show": is_show,
        "is_sync": is_sync,
        "sources": sources,
    })

def error_event(message: str) -> SSEEvent:
    return SSEEvent(event="error", data={"message": message})