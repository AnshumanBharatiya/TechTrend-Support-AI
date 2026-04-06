"""
agent/state.py
──────────────
AgentState schema for the LangGraph customer support agent.
"""

from typing import Annotated, List, Optional
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Main state schema.

    Short-term memory : messages (current session turn)
    Long-term memory  : user_history + resolutions (persisted in SQLite)
    User info         : user_id, thread_id, email, plan
    HITL fields       : escalate, resolution
    RAG context       : retrieved_context, source_chunks
    """
    # Short-term memory (LangGraph manages append)
    messages: Annotated[List[BaseMessage], add_messages]

    # Identity
    user_id:   str
    thread_id: str
    email:     Optional[str]
    plan:      Optional[str]

    # Long-term memory
    user_history: List[str]
    resolutions:  List[str]

    # HITL
    escalate:   bool
    resolution: Optional[str]

    # RAG
    retrieved_context: Optional[str]
    source_chunks:     Optional[List[dict]]


def validate_state(state: dict) -> dict:
    """Validate and fill defaults before graph execution."""
    errors = []

    if not isinstance(state.get("user_id", ""), str) or not state.get("user_id"):
        errors.append("user_id must be a non-empty string")
    if not isinstance(state.get("thread_id", ""), str) or not state.get("thread_id"):
        errors.append("thread_id must be a non-empty string")
    if not isinstance(state.get("messages", []), list):
        errors.append("messages must be a list")
    if not isinstance(state.get("user_history", []), list):
        errors.append("user_history must be a list")
    if not isinstance(state.get("resolutions", []), list):
        errors.append("resolutions must be a list")
    if not isinstance(state.get("escalate", False), bool):
        errors.append("escalate must be a boolean")

    if errors:
        raise ValueError(f"AgentState validation failed: {'; '.join(errors)}")

    state.setdefault("email", None)
    state.setdefault("plan", "free")
    state.setdefault("resolutions", [])
    state.setdefault("resolution", None)
    state.setdefault("retrieved_context", None)
    state.setdefault("source_chunks", None)

    return state
