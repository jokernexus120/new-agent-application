import logging
from langchain_openai import ChatOpenAI
from models.AgentState import AgentState
logger = logging.getLogger(__name__)
from langchain_core.messages import HumanMessage, AIMessage
from utils.prompt_loader import load_prompt
from models.schemas import ExecutionPlan

ESCALATION_SYSTEM_PROMPT = load_prompt("escalation")


class EscalationAgent:
    def __init__(self, llm: ChatOpenAI, session_manager):
        self.llm = llm
        self.session_manager = session_manager



    async def __call__(self, state:AgentState) -> AgentState:

        # Increment execute_count on the current subtask before returning
        plan_data = state.get("execution_plan")
        plan = None
        current_task = None
        if plan_data:
            plan = ExecutionPlan(**plan_data) if isinstance(plan_data, dict) else plan_data
            if not plan.is_done and plan.current_task:
                plan.current_task.execute_count += 1  # ← count the failed attempt
                current_task = plan.current_task
            state = {**state, "execution_plan": plan.model_dump()}


        username = state["username"]
        session_id = state["session_id"]

        logger.info(f"Escalation queued: user={username}, session={session_id}")


        # 2. Generate handoff message
        handoff = await self._generate_handoff_message(state)

        # ── Update current_task.result with agent response ────────────
        if current_task:
            current_task.result = handoff

        # ── Update execution_plan in state ────────────────────────────
        if plan:
            state = {**state, "execution_plan": plan.model_dump()}

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=handoff)],
            "current_agent": "supervisor",
            "final_answer": handoff,
            "escalate": True,
            "current_agent": "FINISHED",

        }

    def _extract_history(self, messages):
        recent = messages[-10:] if len(messages) > 10 else messages
        result = []
        for m in recent:
            if isinstance(m, dict):
                result.append({"role": m["role"], "content": m["content"]})
            elif isinstance(m, HumanMessage):
                result.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage):
                result.append({"role": "assistant", "content": m.content})
        return result




    async def _generate_handoff_message(self,state: AgentState) -> str:
        # Build context for LLM
        messages = state.get("messages")
        unit = messages[-1]
        content = unit.content
        context = f"""Customer emotion: {state["emotion_label"]} ({state["emotion_score"]:.2f})                                                                                                               
          Reason for escalation: {state.get("escalation_reason", "Customer request")}                                                                                                                                   
          Last customer message: {state.get("messages")[-1].content}"""

        messages = [{"role":"system","content":ESCALATION_SYSTEM_PROMPT},
                    {"role":"user","content":context}]

        response = await self.llm.ainvoke(messages)
        return response.content
