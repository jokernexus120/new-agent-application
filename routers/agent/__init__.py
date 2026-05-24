from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import StateGraph, END

from models.AgentState import AgentState
from .common_agent import CommonAgent
from .product_agent import ProductAgent
from .supervisor import SupervisorAgent
from .policy_agent import PolicyAgent
from .order_agent import OrderAgent
from .escalation_agent import EscalationAgent

def create_customer_service_graph(llm,llm_intent ,checkPoint: AsyncPostgresSaver, retriever, session_manager):
      """Create the multi-agent workflow."""

      # Initialize agents
      supervisor = SupervisorAgent(llm_intent,checkPoint,session_manager)
      product = ProductAgent(llm)
      common = CommonAgent(llm)
      policy = PolicyAgent(llm, retriever)
      order = OrderAgent(llm)
      escalation = EscalationAgent(llm, session_manager)

      # Build graph
      workflow = StateGraph(AgentState)

      # Add nodes
      workflow.add_node("supervisor", supervisor)
      workflow.add_node("product", product)
      workflow.add_node("policy", policy)
      workflow.add_node("order", order)
      workflow.add_node("escalation", escalation)
      workflow.add_node("common", common)

      # Set entry point
      workflow.set_entry_point("supervisor")

      # Add edges from supervisor
      workflow.add_conditional_edges(
          "supervisor",
          supervisor.router,
          {
              "product": "product",
              "policy": "policy",
              "order": "order",
              "escalation": "escalation",
              "common": "common",
              "FINISHED": END,
              "CLARIFY": "supervisor"  # Loop back for clarification
          }
      )

      # All specialists return to supervisor
      for agent in ["product", "policy", "order", "escalation"]:
          workflow.add_edge(agent, "supervisor")

      return workflow.compile(checkpointer=checkPoint)