from langgraph.prebuilt import create_react_agent
from models.AgentState import AgentState
from tools.api_tools import get_brands_by_category
from tools.api_tools import get_all_categories
from tools.api_tools import search_products
from utils.prompt_loader import load_prompt
from langchain_openai import ChatOpenAI
from utils.message_utils import get_recent_context
from langchain_core.messages import HumanMessage, AIMessage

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
        recent_messages = get_recent_context(state["messages"], max_messages=10)

        # Inject suffix into the last HumanMessage
        injected_messages = []
        for i, msg in enumerate(recent_messages):
            if i == len(recent_messages) - 1 and isinstance(msg, HumanMessage):
                injected_messages.append(
                    HumanMessage(content=msg.content + TOOL_GROUNDING_SUFFIX)
                )
            else:
                injected_messages.append(msg)

        result = await self.agent.ainvoke({"messages": injected_messages})

        messages = result.get("messages", [])

        # Verify that at least one tool was actually called
        tool_calls_made = any(
            hasattr(m, "tool_calls") and m.tool_calls
            for m in messages
        )

        if not tool_calls_made:
            # Agent responded without calling any tool — reject it
            return {
                **state,
                "messages": state["messages"] + [
                    AIMessage(content="I need to look that up for you. Let me search our product category.")
                ],
                "current_agent": "supervisor"
            }

        return {
            **state,
            "tool_results": {"products": result.get("tool_outputs", [])},
            "messages": state["messages"] + [AIMessage(content=messages[-1].content)],
            "current_agent": "supervisor"
        }