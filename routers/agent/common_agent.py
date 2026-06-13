from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage
from models.AgentState import AgentState
from tools.api_tools import tavily_search
from utils.prompt_loader import load_prompt
from langchain_openai import ChatOpenAI
from utils.message_utils import get_recent_context
from models.schemas import ExecutionPlan
import os
from dotenv import load_dotenv
load_dotenv()

ALIYUN_CHAT_MODEL    = os.getenv("ALIYUN_CHAT_MODEL")
COMMON_TALK_PROMPT = load_prompt("common_talk")


class CommonAgent:

    def __init__(self, llm: ChatOpenAI):
        self.agent = create_react_agent(
            model=llm,
            tools=[tavily_search],
            prompt=COMMON_TALK_PROMPT
        )

    async def __call__(self, state: AgentState) -> AgentState:

        # ── Increment execute_count on the current subtask ────────────
        plan_data = state.get("execution_plan")
        current_task = None
        if plan_data:
            plan = ExecutionPlan(**plan_data) if isinstance(plan_data, dict) else plan_data
            if not plan.is_done and plan.current_task:
                current_task = plan.current_task
                current_task.execute_count += 1
            state = {**state, "execution_plan": plan.model_dump()}

        recent_messages = get_recent_context(state["messages"], max_tokens=200, model_name= ALIYUN_CHAT_MODEL)

        # ── Replace last HumanMessage with subtask description ────────
        injected_messages = []
        last_human_replaced = False
        for msg in reversed(recent_messages):
            if not last_human_replaced and isinstance(msg, HumanMessage):
                task_input = (
                    current_task.description
                    if current_task and current_task.description
                    else msg.content
                )
                injected_messages.insert(0, HumanMessage(content=task_input))
                last_human_replaced = True
            else:
                injected_messages.insert(0, msg)

        result = await self.agent.ainvoke({
            "messages": injected_messages
        })

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=result["messages"][-1].content)],
            "current_agent": "supervisor"
        }