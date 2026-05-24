from langgraph.prebuilt import create_react_agent
from langchain_core.messages import AIMessage, ToolMessage
from models.AgentState import AgentState
from tools.api_tools import tavily_search
from utils.prompt_loader import load_prompt
from langchain_openai import ChatOpenAI
from utils.message_utils import get_recent_context

COMMON_TALK_PROMPT = load_prompt("common_talk")


class CommonAgent:

    def __init__(self, llm: ChatOpenAI):
        self.agent = create_react_agent(
            model=llm,
            tools=[tavily_search],
            prompt=COMMON_TALK_PROMPT
        )

    async def __call__(self, state: AgentState) -> AgentState:
        recent_messages = get_recent_context(state["messages"], max_messages=10)

        result = await self.agent.ainvoke({
            "messages": recent_messages
        })

        return {
            **state,
            "messages": state["messages"] + [AIMessage(content=result["messages"][-1].content)],
            "current_agent": "supervisor"
        }