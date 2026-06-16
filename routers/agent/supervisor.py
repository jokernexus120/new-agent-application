from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import json
from models.AgentState import AgentState
from models.schemas import ExecutionPlan, SubTask
from routers.intent_analyzer import IntentAnalyzer
from utils.prompt_loader import load_prompt
import logging

logger = logging.getLogger(__name__)

SUPERVISOR_PROMPT    = load_prompt("supervisor")
ANSWER_SUFFICIENT_PROMPT = load_prompt("answer_sufficient")
COMMON_TALK_PROMPT   = load_prompt("common_talk")
SYNTHESIS_PROMPT     = load_prompt("synthesis")   # NEW – see below

# Maps intent string → graph node name
INTENT_TO_AGENT = {
    "product_recommendation": "product",
    "policy_consult":         "policy",
    "order_query":            "order",
    "human_escalate":         "escalation",
    "common_talk":            "common",
}

WORKFLOW_KEYS = {
    "execution_plan",
    "current_agent",
    "execute_count",
    "final_answer",
    "tool_results",
    "escalate",
    "escalation_reason",
}


class SupervisorAgent:
    def __init__(self, llm: ChatOpenAI, checkPoint: AsyncPostgresSaver, session_manager):
        self.llm = llm
        self.intent_analyzer = IntentAnalyzer(llm)
        self.session_manager = session_manager

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _to_dict(msg) -> dict:
        if isinstance(msg, dict):
            return msg
        if isinstance(msg, HumanMessage):
            return {"role": "user", "content": msg.content}
        if isinstance(msg, AIMessage):
            return {"role": "assistant", "content": msg.content}
        return {"role": "system", "content": msg.content}

    @staticmethod
    def _last_content(state: AgentState) -> str:
        last = state["messages"][-1]
        return last["content"] if isinstance(last, dict) else last.content

    # ------------------------------------------------------------------ #
    #  Main entry                                                          #
    # ------------------------------------------------------------------ #

    async def __call__(self, state: AgentState) -> AgentState:

        new_state = dict(state)

        # 🔥 RESET WORKFLOW STATE (history is preserved)
        if self.is_new_user_turn(state):
            for key in WORKFLOW_KEYS:
                new_state.pop(key, None)

            new_state.update({
                "current_agent": "supervisor",
                "execution_plan": None,
                "execute_count": 0,
                "final_answer": None,
                "tool_results": {},
                "escalate": False,
            })

        current_agent = new_state["current_agent"]
        if current_agent == "FINISHED":
            return new_state

        # ── A) Returning from a specialist agent ──────────────────────────
        plan_data = new_state.get("execution_plan")

        if isinstance(plan_data, ExecutionPlan):
            plan = plan_data
        elif isinstance(plan_data, dict):
            plan = ExecutionPlan(**plan_data)
        else:
            plan = None
        if plan and not plan.is_done:

            current_task = plan.current_task  # capture before advance()

            specialist_result = current_task.result

            # ── Guard: skip if execute_count already hit the limit ────────
            MAX_EXECUTE = 2
            if current_task.execute_count >= MAX_EXECUTE:
                # Force-advance with a fallback message instead of re-running
                logger.warning(
                    "SubTask '%s' reached max execute_count (%d), skipping.",
                    current_task.intent, MAX_EXECUTE,
                )
                plan.advance(
                    specialist_result or "Unable to complete this step after maximum retries."
                )
            else:
                # ── Check quality before committing the result ────────────
                user_input = next(
                    (
                        (m.content if isinstance(m, HumanMessage) else m["content"])
                        for m in reversed(state["messages"])
                        if (isinstance(m, HumanMessage) or
                            (isinstance(m, dict) and m.get("role") == "user"))
                    ),
                    "",
                )
                is_sufficient = await self._answer_is_sufficient(
                    intent=current_task.intent,
                    query=f"{current_task.description or user_input}",
                    answer=specialist_result,
                )

                if not is_sufficient:
                    # ── Retry: increment count, stay on the same subtask ──
                    logger.info(
                        "SubTask '%s' answer insufficient, retrying (execute_count=%d).",
                        current_task.intent, current_task.execute_count,
                    )
                    new_state["current_agent"] = current_task.agent
                    new_state["execution_plan"] = plan.model_dump()
                    new_state["final_answer"] = None
                    return new_state

                plan.advance(specialist_result)

            if not plan.is_done:
                # More subtasks to run → route to the next one
                next_task = plan.current_task
                new_state["current_agent"] = next_task.agent
                new_state["execution_plan"] = plan.model_dump()
                new_state["final_answer"] = None
                return new_state

            # All subtasks done → synthesise
            return await self._synthesise(state, new_state, plan)

        # ── B) Fresh user turn ────────────────────────────────────────────
        history = [self._to_dict(m) for m in state["messages"]]
        user_input = next(
            (m["content"] for m in reversed(history) if m["role"] == "user"),
            history[-1]["content"],
        )

        intent_result = await self.intent_analyzer.analyze(
            user_input=user_input,
            history=history[:-1],
        )

        # Escalation short-circuit
        if intent_result.escalate:
            new_state.update({
                "current_agent":    "escalation",
                "intent":           intent_result.intent,
                "emotion_label":    intent_result.emotion_label,
                "emotion_score":    intent_result.emotion_score,
                "escalate":         True,
                "escalation_reason": intent_result.escalation_reason,
                "tool_results":     {"extracted_params": intent_result.extracted_params},
                "execute_count":    0,
                "execution_plan":   None,
                "final_answer":     None,
            })
            return new_state

        # Build execution plan from all detected sub-intents
        descriptions = intent_result.intent_descriptions or [""] * len(intent_result.sub_intents)
        reasons = intent_result.reasons or [""] * len(intent_result.reasons)
        subtasks = [
            SubTask(
                intent=intent,
                agent=INTENT_TO_AGENT.get(intent, "common"),
                description=desc,
                reason = reason,
            )
            for intent, desc, reason in zip(intent_result.sub_intents, descriptions, reasons)
        ]
        plan = ExecutionPlan(sub_tasks=subtasks)

        new_state.update({
            "intent":           intent_result.intent,
            "emotion_label":    intent_result.emotion_label,
            "emotion_score":    intent_result.emotion_score,
            "escalate":         False,
            "escalation_reason": intent_result.escalation_reason,
            "tool_results":     {"extracted_params": intent_result.extracted_params},
            "execute_count":    0,
            "execution_plan":   plan,
            "final_answer":     None,
        })

        if plan.is_done:
            # Edge case: no subtasks (shouldn't happen after normalisation)
            new_state["current_agent"] = "FINISHED"
            return new_state

        # Route to first subtask
        new_state["current_agent"] = plan.current_task.agent
        return new_state

    # ------------------------------------------------------------------ #
    #  Synthesis                                                           #
    # ------------------------------------------------------------------ #

    async def _synthesise(self, state: AgentState, new_state: dict, plan: ExecutionPlan) -> dict:
        """Merge all subtask results into one coherent final answer."""

        # ── Guard: ensure every subtask has a result ──────────────────
        completed = [
            task for task in plan.sub_tasks
            if task.result is not None
        ]

        if not completed:
            logger.error("_synthesise called but no subtask has a result.")
            final = "Sorry, I was unable to complete your request. Please try again."
        elif len(completed) == 1:
            final = completed[0].result
        else:
            parts = "\n\n".join(
                f"[{task.intent}]\n{task.result}"
                for task in completed  # ← read from task.result, not collected_results
            )
            user_input = next(
                (
                    (m.content if isinstance(m, HumanMessage) else m["content"])
                    for m in reversed(state["messages"])
                    if (isinstance(m, HumanMessage) or
                        (isinstance(m, dict) and m.get("role") == "user"))
                ),
                "",
            )
            prompt = SYNTHESIS_PROMPT.format(
                user_input=user_input,
                results=parts,
            )
            # resp = await self.llm.ainvoke([{"role": "user", "content": prompt}])
            final = parts

        new_state["messages"] = state["messages"] + [AIMessage(content=final)]
        new_state["final_answer"] = final
        new_state["current_agent"] = "FINISHED"
        new_state["execution_plan"] = plan.model_dump()

        #if await self._answer_implies_human_wait(final):
        #    new_state["escalate"] = True

        return new_state

    @staticmethod
    def is_new_user_turn(state) -> bool:
        last = state["messages"][-1]
        return (
                isinstance(last, HumanMessage)
                or (isinstance(last, dict) and last.get("role") == "user")
        )

    # ------------------------------------------------------------------ #
    #  Router                                                              #
    # ------------------------------------------------------------------ #

    def router(self, state: AgentState) -> Literal[
        "product", "policy", "order", "escalation", "FINISHED", "common"
    ]:
        return state.get("current_agent", "FINISHED")

    # ------------------------------------------------------------------ #
    #  LLM judges                                                          #
    # ------------------------------------------------------------------ #

    async def _answer_is_sufficient(self, intent: str, query: str, answer: str) -> bool:
        prompt = ANSWER_SUFFICIENT_PROMPT.format(query=query, intent=intent, answer=answer)
        try:
            resp = await self.llm.ainvoke(
                [{"role": "user", "content": prompt}],
                config={"run_name": "answer_sufficient"}
            )
            content = resp.content.strip()
            # Handle markdown code blocks
            if content.startswith("```"):
                content = content.strip("`").strip()
                if content.lower().startswith("json"):
                    content = content[4:].strip()
            data = json.loads(content)
            logger.info(f"Answer sufficiency for '{intent}': {data.get('answer')} - {data.get('reason')}")
            return data.get("answer", "").upper() == "YES"
        except Exception as e:
            logger.warning(f"Answer sufficiency check failed: {e}")
            # Fail open to avoid infinite retry loops; log for observability.
            return True

    async def _answer_implies_human_wait(self, answer: str) -> bool:
        prompt = """Analyse the customer service response below.
Does it tell the user to wait for or be connected to a real human agent?

Examples → YES: "A representative will assist you shortly."
Examples → NO:  "Here is your order status."

Response: "{answer}"

Reply with only YES or NO."""
        try:
            # ▼▼▼ CHANGED: added config={"run_name": "_answer_implies_human_wait"} ▼▼▼
            resp = await self.llm.ainvoke(
                [{"role": "user", "content": prompt.format(answer=answer)}],
                config={"run_name": "_answer_implies_human_wait"}
            )
            # ▲▲▲ END CHANGE ▲▲▲
            return "YES" in resp.content.strip().upper()
        except Exception:
            return False


