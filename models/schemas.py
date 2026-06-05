from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal
from typing import List
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List, Literal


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
    # NEW: all detected intents in execution order
    sub_intents: List[Literal[
        "product_recommendation",
        "policy_consult",
        "order_query",
        "human_escalate",
        "common_talk",
    ]] = Field(default_factory=list)
    # NEW: per-intent descriptions for the planner
    intent_descriptions: List[str] = Field(default_factory=list)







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