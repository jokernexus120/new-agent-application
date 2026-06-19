from models.AgentState import AgentState
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from models.schemas import ExecutionPlan


class PolicyAgent:
    def __init__(self, llm: ChatOpenAI, retriever):
        self.llm = llm
        self.retriever = retriever

    async def __call__(self, state: AgentState) -> AgentState:
        # ── Increment execute_count on the current subtask ────────────
        plan_data = state.get("execution_plan")
        current_task = None
        plan = None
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

        # Pass the string query to the retriever (async)
        result = await self.retriever.ainvoke(query)
        docs = result.documents

        # Build context with citation markers
        context_parts = []
        for i, doc in enumerate(docs, start=1):
            context_parts.append(f"[{i}] {doc.page_content}")
        context = "\n\n".join(context_parts)

        system_prompt = (
            "Answer based on the following policy documents. "
            "Cite the relevant source numbers [1], [2], etc. in your answer.\n\n"
            f"{context}"
        )

        response = await self.llm.ainvoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ])

        # Extract tool results and response
        agent_response = None
        if isinstance(response, dict):
            agent_response = response["messages"][-1].content if "messages" in response else response.get("content", "")
        elif hasattr(response, 'content'):
            agent_response = response.content
        else:
            agent_response = str(response)

        # ── Update current_task.result with agent response ────────────
        if current_task:
            current_task.result = agent_response

        # ── Update execution_plan in state ────────────────────────────
        if plan:
            state = {**state, "execution_plan": plan.model_dump()}

        new_state = {
            **state,
            "messages": state["messages"] + [AIMessage(content=agent_response)],
            "tool_results": {
                "policies": [d.page_content for d in docs],
                "policy_sources": result.sources,
            },
            "current_agent": "supervisor"
        }

        return new_state
