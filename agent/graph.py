"""
agent/graph.py
──────────────
LangGraph customer support agent graph.

Flow:
  fetch_history → retrieve_context → process_query → [human_handoff | END]
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from agent.state import AgentState
from agent.nodes import (
    fetch_user_history,
    retrieve_context,
    process_query,
    escalate_to_human,
)


def route_query(state: AgentState) -> str:
    """Router: escalate or end."""
    return "human_handoff" if state.get("escalate") else END


def create_graph():
    """Build and compile the LangGraph support agent."""
    memory  = MemorySaver()
    builder = StateGraph(AgentState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    builder.add_node("fetch_history",    fetch_user_history)
    builder.add_node("retrieve_context", retrieve_context)
    builder.add_node("process_query",    process_query)
    builder.add_node("human_handoff",    escalate_to_human)

    # ── Edges ─────────────────────────────────────────────────────────────────
    builder.set_entry_point("fetch_history")
    builder.add_edge("fetch_history",    "retrieve_context")
    builder.add_edge("retrieve_context", "process_query")
    builder.add_conditional_edges(
        "process_query",
        route_query,
        {"human_handoff": "human_handoff", END: END},
    )
    builder.add_edge("human_handoff", END)

    return builder.compile(checkpointer=memory)
