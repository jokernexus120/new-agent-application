from models.AgentState import AgentState
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from utils.message_utils import get_recent_context
class PolicyAgent:
    def __init__(self, llm: ChatOpenAI,retriever):
        self.llm = llm
        self.retriever = retriever


    async def __call__(self,state :AgentState) -> AgentState:

        messages = state["messages"]
        query = ""
        # Extract the last message as the query string
        last_msg = messages[-1]
        if isinstance(last_msg, dict):
            query = last_msg["content"]
        else:
            query = last_msg.content

        # Pass the string query to the retriever
        docs = self.retriever.invoke(query)

        context = "\n\n".join([doc.page_content for doc in docs])

        response = await self.llm.ainvoke([
            {"role": "system", "content": f"Answer based on this policy:\n{context}"},
            {"role": "user", "content": query}
        ])

        new_state = {**state,
              "messages": state["messages"] + [AIMessage(content=response.content)],
              "tool_results": {"policies": [d.page_content for d in docs]},
               "current_agent": "supervisor"
                     }

        return new_state
