from models.AgentState import AgentState
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from models.schemas import ExecutionPlan
class PolicyAgent:
    def __init__(self, llm: ChatOpenAI,retriever):
        self.llm = llm
        self.retriever = retriever


    async def __call__(self,state :AgentState) -> AgentState:

        # ── Increment execute_count on the current subtask ────────────
        plan_data = state.get("execution_plan")
        current_task = None
        if plan_data:
            plan = ExecutionPlan(**plan_data) if isinstance(plan_data, dict) else plan_data
            if not plan.is_done and plan.current_task:
                current_task = plan.current_task
                current_task.execute_count += 1
            state = {**state, "execution_plan": plan.model_dump()}

        # ── Use subtask description as query, fall back to last message ──
        if current_task and current_task.description:
            query = current_task.description
        else:
            last_msg = state["messages"][-1]
            query = last_msg["content"] if isinstance(last_msg, dict) else last_msg.content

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
