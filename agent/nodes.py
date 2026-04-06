"""
agent/nodes.py

LangGraph node functions:

  fetch_user_history  -> loads long-term memory from SQLite
  retrieve_context    -> RAG: query ChromaDB for relevant chunks
  process_query       -> LLM answer using RAG context + JSON defaults fallback
  escalate_to_human   -> HITL: save resolution to SQLite
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agent.state import AgentState
from utils.rag import is_kb_ready, retrieve_and_format

_CFG_PATH = Path(__file__).parent.parent / "config" / "defaults.json"
with open(_CFG_PATH, encoding="utf-8") as f:
    _DEFAULTS = json.load(f)

_APP_CFG = _DEFAULTS["app"]
_STATIC_FAQ = _DEFAULTS["static_faq"]
_FALLBACK = _DEFAULTS["fallback_responses"]
_ESCALATION_KW = _DEFAULTS["escalation_keywords"]
_SYSTEM_PROMPT_T = _DEFAULTS["system_prompt"]

COMPANY = _APP_CFG["name"]
MODEL = _APP_CFG["model"]
TEMP = _APP_CFG["temperature"]
MAX_TOK = _APP_CFG["max_tokens"]

DB_PATH = Path(__file__).parent.parent / "data" / "memory.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _init_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_memory (
            user_id     TEXT PRIMARY KEY,
            email       TEXT,
            plan        TEXT DEFAULT 'free',
            history     TEXT DEFAULT '[]',
            resolutions TEXT DEFAULT '[]',
            updated_at  TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def _load_memory(user_id: str) -> dict:
    _init_db()
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.execute(
        "SELECT history, resolutions, email, plan FROM user_memory WHERE user_id=?",
        (user_id,),
    )
    row = cur.fetchone()
    conn.close()
    if row:
        return {
            "user_history": json.loads(row[0]),
            "resolutions": json.loads(row[1]),
            "email": row[2],
            "plan": row[3],
        }
    return {"user_history": [], "resolutions": [], "email": None, "plan": "free"}


def _save_memory(user_id: str, history: list, resolutions: list, email: str = None, plan: str = "free"):
    _init_db()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        """
        INSERT INTO user_memory (user_id, email, plan, history, resolutions, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            history=excluded.history, resolutions=excluded.resolutions,
            email=excluded.email, plan=excluded.plan, updated_at=excluded.updated_at
        """,
        (
            user_id,
            email,
            plan,
            json.dumps(history),
            json.dumps(resolutions),
            datetime.now().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def fetch_user_history(state: AgentState) -> dict:
    mem = _load_memory(state["user_id"])
    updates = {
        "user_history": mem["user_history"],
        "resolutions": mem["resolutions"],
        "email": mem["email"],
        "plan": mem["plan"],
    }
    if mem["user_history"]:
        summary = (
            f"[Memory] User {state['user_id']} previously asked: "
            + " | ".join(mem["user_history"][-3:])
        )
        if mem["resolutions"]:
            summary += f". Last resolution: {mem['resolutions'][-1]}"
        updates["messages"] = [SystemMessage(content=summary)]
    return updates


def retrieve_context(state: AgentState) -> dict:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return {"retrieved_context": None, "source_chunks": []}

    query = ""
    for message in reversed(state["messages"]):
        if hasattr(message, "type") and message.type == "human":
            query = message.content
            break

    if not query or not is_kb_ready():
        return {"retrieved_context": None, "source_chunks": []}

    try:
        context, chunks = retrieve_and_format(query, api_key)
        return {
            "retrieved_context": context if context else None,
            "source_chunks": chunks,
        }
    except Exception as exc:
        print(f"[RAG Node] WARN {exc}")
        return {"retrieved_context": None, "source_chunks": []}


def process_query(state: AgentState) -> dict:
    messages = state["messages"]
    user_history = state.get("user_history", [])
    resolutions = state.get("resolutions", [])
    user_id = state["user_id"]
    plan = state.get("plan", "free")
    email = state.get("email")
    rag_context = state.get("retrieved_context")
    api_key = os.getenv("OPENAI_API_KEY", "")

    last_human = ""
    for message in reversed(messages):
        if hasattr(message, "type") and message.type == "human":
            last_human = message.content
            break

    last_lower = last_human.lower()

    updated_history = user_history + [last_human[:120]]
    _save_memory(user_id, updated_history, resolutions, email, plan)

    for keyword in _ESCALATION_KW:
        if keyword in last_lower:
            resolution = (
                f"Customer ({user_id}, plan={plan}) needs help with: "
                f"'{last_human[:200]}'. Action: Review and process manually."
            )
            return {
                "escalate": True,
                "resolution": resolution,
                "messages": [AIMessage(content=_FALLBACK["escalation_confirm"])],
            }

    for key, answer in _STATIC_FAQ.items():
        if key in last_lower:
            history_note = ""
            if user_history:
                history_note = f"\n\n_Previously you asked: {user_history[-1]}_"
            return {
                "escalate": False,
                "messages": [AIMessage(content=answer + history_note)],
            }

    if not api_key:
        return {
            "escalate": False,
            "messages": [AIMessage(content=_FALLBACK["error"])],
        }

    llm = ChatOpenAI(model=MODEL, temperature=TEMP, max_tokens=MAX_TOK, api_key=api_key)

    hist_ctx = ""
    if user_history:
        hist_ctx = f"\nPast queries (last 3): {' | '.join(user_history[-3:])}"
    if resolutions:
        hist_ctx += f"\nLast resolution: {resolutions[-1]}"

    system_content = _SYSTEM_PROMPT_T.format(company=COMPANY, plan=plan) + hist_ctx

    if rag_context:
        system_content += (
            "\n\nRelevant documentation retrieved from the knowledge base:\n\n"
            f"{rag_context}\n\n"
            "Use the above documentation to answer accurately. "
            "Cite the source page when helpful."
        )
    else:
        system_content += (
            "\n\nNote: No specific documentation was found for this query. "
            "Answer from general knowledge or ask the user for more details."
        )

    full_messages = [SystemMessage(content=system_content)] + messages[-6:]

    try:
        response = llm.invoke(full_messages)
        return {"escalate": False, "messages": [response]}
    except Exception as exc:
        print(f"[LLM] WARN {exc}")
        return {
            "escalate": False,
            "messages": [AIMessage(content=_FALLBACK["error"])],
        }


def escalate_to_human(state: AgentState) -> dict:
    user_id = state["user_id"]
    resolution = state.get("resolution", "Please review this customer query manually.")
    history = state.get("user_history", [])
    resolutions = state.get("resolutions", [])
    email = state.get("email")
    plan = state.get("plan", "free")

    updated_resolutions = resolutions + [resolution]
    _save_memory(user_id, history, updated_resolutions, email, plan)

    return {
        "escalate": True,
        "resolution": resolution,
        "resolutions": updated_resolutions,
    }
