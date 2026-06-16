from langgraph.prebuilt import create_react_agent
from models.AgentState import AgentState
from models.schemas import ExecutionPlan
from tools.api_tools import get_brands_by_category
from tools.api_tools import get_all_categories
from tools.api_tools import search_products
from utils.prompt_loader import load_prompt
from langchain_openai import ChatOpenAI
from utils.message_utils import get_recent_context
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
load_dotenv()

ALIYUN_CHAT_MODEL    = os.getenv("ALIYUN_CHAT_MODEL")

PRODUCT_PROMPT = load_prompt("product")
TOOL_GROUNDING_SUFFIX = load_prompt("tool_grounding_suffix")

class ProductAgent:

    def __init__(self,llm : ChatOpenAI):
        # Create focused agent with just product tools
        self.agent = create_react_agent(
            model=llm,
            tools=[search_products, get_brands_by_category, get_all_categories],
            prompt=PRODUCT_PROMPT
        )

    async def __call__(self, state: AgentState) -> AgentState:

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



        recent_messages = get_recent_context(state["messages"], max_tokens=200, model_name= ALIYUN_CHAT_MODEL)

        # ── Replace last HumanMessage with subtask description ────────
        injected_messages = []
        last_human_replaced = False
        for msg in reversed(recent_messages):
            if not last_human_replaced and isinstance(msg, HumanMessage):
                # Use subtask description if available, else fall back to original
                task_input = (
                    current_task.description
                    if current_task and current_task.description
                    else msg.content
                )
                injected_messages.insert(0, HumanMessage(content=task_input + TOOL_GROUNDING_SUFFIX))
                last_human_replaced = True
            else:
                injected_messages.insert(0, msg)


        # Extract tool results and response
        result = await self.agent.ainvoke({"messages": injected_messages})

        # Extract tool results and response
        agent_response = result["messages"][-1].content


        # Extract tool results and response
        agent_response = None
        # ✅ 安全处理多种返回类型
        if isinstance(result, dict):
            agent_response = result["messages"][-1].content if "messages" in result else result.get("content", "")
        elif hasattr(result, 'content'):
            agent_response = result.content
        else:
            agent_response = str(result)

        # ── Update current_task.result with agent response ────────────
        if current_task:
            current_task.result = agent_response

        # ── Update execution_plan in state ────────────────────────────
        if plan:
            state = {**state, "execution_plan": plan.model_dump()}



        messages = result.get("messages", [])

        # Verify that at least one tool was actually called
        tool_calls_made = any(
            hasattr(m, "tool_calls") and m.tool_calls
            for m in messages
        )

        if not tool_calls_made:
            content = "I need to look that up for you. Let me search our product category."
        if current_task:
            current_task.result = content

            # Agent responded without calling any tool — reject it
            return {
                **state,
                "messages": state["messages"] + [
                    AIMessage(content=content)
                ],
                "current_agent": "supervisor"
            }

        return {
            **state,
            "tool_results": {"products": result.get("tool_outputs", [])},
            "messages": state["messages"] + [AIMessage(content=messages[-1].content)],
            "current_agent": "supervisor"
        }