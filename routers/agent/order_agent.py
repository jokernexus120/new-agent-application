from models.AgentState import AgentState
from tools.api_tools import query_order
from langgraph.prebuilt import create_react_agent
from utils.prompt_loader import load_prompt
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from utils.message_utils import get_recent_context
ORDER_PROMPT = load_prompt("order")


class OrderAgent:

    def __init__(self, llm: ChatOpenAI):
        # Create focused agent with just product tools
        self.agent = create_react_agent(
            model=llm,
            tools=[query_order],
            prompt=ORDER_PROMPT
        )

    async def __call__(self, state:AgentState) -> AgentState:

        recent_messages = get_recent_context(state["messages"], max_messages=10)
        # Run agent with conversation context
        result = await self.agent.ainvoke({
            "messages": recent_messages
        })

        # Extract tool results and response
        return {
            **state,
            "tool_results": {"orders": result.get("tool_outputs", [])},
            "messages": state["messages"] + [AIMessage(content=result["messages"][-1].content)],
            "current_agent": "supervisor"  # Return to supervisor
        }
