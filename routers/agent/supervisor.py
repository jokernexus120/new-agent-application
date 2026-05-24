from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from models.AgentState import AgentState
from routers.agent.human_history_sync import HumanHistorySync
from routers.intent_analyzer import IntentAnalyzer
from utils.prompt_loader import load_prompt
import logging
logger = logging.getLogger(__name__)
SUPERVISOR_PROMPT = load_prompt("supervisor")
ANSWER_SUFFICIENT_PROMPT = load_prompt("answer_sufficient")
COMMON_TALK_PROMPT = load_prompt("common_talk")

class SupervisorAgent:
    def __init__(self, llm: ChatOpenAI, checkPoint: AsyncPostgresSaver, session_manager):
        self.llm = llm
        self.intent_analyzer = IntentAnalyzer(llm)
        # self.human_his_sync = HumanHistorySync(checkPoint)
        self.session_manager = session_manager

    async def __call__(self, state: AgentState) -> AgentState:
        # STEP 1: Sync human history if needed
        username = state["username"]
        session_id = state["session_id"]

        # STEP 1: Check if returning from human agent


        # STEP 2: Normal flow
        # ── Convert BaseMessage objects → plain dicts for analyze() ──
        def to_dict(msg) -> dict:
            if isinstance(msg, dict):
                return msg
            if isinstance(msg, HumanMessage):
                return {"role": "user", "content": msg.content}
            if isinstance(msg, AIMessage):
                return {"role": "assistant", "content": msg.content}
            return {"role": "system", "content": msg.content}

        history = [to_dict(m) for m in state["messages"]]

        # ── Find the original user query (last user message) ────────────
        user_input = None
        for msg in reversed(history):
            if msg["role"] == "user":
                user_input = msg["content"]
                break
        if user_input is None:
            user_input = history[-1]["content"]

        # ── Pass everything except the last message as history ────────
        intent_result = await self.intent_analyzer.analyze(
            user_input=user_input,
            history=history[:-1],
        )

        intent_map = {
            "product_recommendation": "product",
            "policy_consult": "policy",
            "order_query": "order",
            "human_escalate": "escalation",
            "common_talk": "common",
        }
        next_agent = intent_map.get(intent_result.intent, "FINISHED")

        # Override with escalation regardless of intent
        if intent_result.escalate:
            next_agent = "escalation"

        # ── Reset loop counter on new user turn ─────────────────────────
        last_msg = state["messages"][-1] if state["messages"] else None
        is_new_turn = (
            isinstance(last_msg, HumanMessage)
            or (isinstance(last_msg, dict) and last_msg.get("role") == "user")
        )
        if is_new_turn:
            execute_count = 0
        else:
            execute_count = state.get("execute_count", 0) + 1

        # ── If a specialist already ran, check if its answer is sufficient ─
        if execute_count > 0 and next_agent not in ("FINISHED", "escalation"):
            last_msg = state["messages"][-1] if state["messages"] else None
            if last_msg:
                last_answer = (
                    last_msg["content"] if isinstance(last_msg, dict) else last_msg.content
                )
                if await self._answer_is_sufficient(user_input, last_answer):
                    next_agent = "FINISHED"

        # ── Write everything back into state ──────────────────────────────
        new_state = {**state}
        new_state["current_agent"] = next_agent
        new_state["intent"] = intent_result.intent
        new_state["emotion_label"] = intent_result.emotion_label
        new_state["emotion_score"] = intent_result.emotion_score
        new_state["escalate"] = intent_result.escalate
        new_state["escalation_reason"] = intent_result.escalation_reason
        new_state["tool_results"] = {"extracted_params": intent_result.extracted_params}
        new_state["execute_count"] = execute_count

        if execute_count > 2:
            next_agent = "FINISHED"
            new_state["current_agent"] = next_agent

        if next_agent == "FINISHED":

            if intent_result.intent == "common_talk":
                response = await self.llm.ainvoke([
                    {"role": "system", "content": COMMON_TALK_PROMPT},* state["messages"]]
                )
                new_state["messages"] = state["messages"] + [AIMessage(content=response.content)]
                new_state["final_answer"] = response.content

            else:
                last_msg = state["messages"][-1]
                final_answer = last_msg["content"] if isinstance(last_msg, dict) else last_msg.content
                new_state["final_answer"] = final_answer

            resolved_answer = new_state.get("final_answer") or ""
            if resolved_answer and await self._answer_implies_human_wait(resolved_answer):
                new_state["escalate"] = True

        else:
            new_state["final_answer"] = None

        return new_state

    def router(self, state: AgentState) -> Literal["product", "policy", "order", "escalation", "FINISHED", "CLARIFY", "common"]:
        """Return which node to go to next."""
        return state.get("current_agent", "FINISHED")

    async def _answer_is_sufficient(self, query: str, answer: str) -> bool:
        """Ask LLM to judge if the specialist's answer satisfies the user query."""
        prompt = ANSWER_SUFFICIENT_PROMPT.format(query=query, answer=answer)
        try:
            resp = await self.llm.ainvoke([
                {"role": "user", "content": prompt}
            ])
            return "YES" in resp.content.upper()
        except Exception:
            return False



    async def _answer_implies_human_wait(self, answer: str) -> bool:
        """Detect if the answer is telling the user to wait for a real human agent."""
        prompt = """Analyze the following customer service response. 
    Determine if it is telling the user to wait for, or will be connected to, a real human agent/representative.

    Examples that should return YES:
    - "Please wait while we connect you to a representative."
    - "A human agent will be with you shortly."
    - "Our support team will reach out to you soon."
    - "You have been added to the queue, someone will assist you."

    Examples that should return NO:
    - "Here is the information about your order."
    - "Our return policy allows 30 days."
    - "I recommend this product for you."

    Response: "{answer}"

    Reply with only YES or NO."""
        try:
            resp = await self.llm.ainvoke([
                {"role": "user", "content": prompt.format(answer=answer)}
            ])
            return "YES" in resp.content.strip().upper()
        except Exception:
            return False



